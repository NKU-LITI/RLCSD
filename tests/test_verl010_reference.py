"""Direct numerical parity checks against the user's verl 0.1 source tree.

Set VERL010_REFERENCE_ROOT when the reference checkout lives elsewhere.
"""
import ast
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from src.hybrid_algos import hybrid_policy_loss
from src.verl010_batching import prepare_reference_microbatches, prepare_reference_minibatches
from verl.protocol import DataProto


@pytest.fixture(scope='module')
def reference():
    root = Path(os.environ.get('VERL010_REFERENCE_ROOT',
        str(Path(__file__).resolve().parents[2] / 'Unify-Post-Training')))
    root = root / 'hpt/verl/verl'
    modules = []
    for name, path in [('core', 'trainer/ppo/core_algos.py'), ('mix', 'mix_src/mix_core_alg.py'),
                       ('batching', 'utils/seqlen_balancing.py')]:
        if not (root/path).is_file():
            pytest.skip('Reference checkout unavailable; set VERL010_REFERENCE_ROOT')
        spec = importlib.util.spec_from_file_location('verl010_reference_' + name, root/path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    # The source modules import verl_F by package name. Bind their original
    # masked reducers too, so modern verl's added epsilon cannot hide a mismatch.
    tree = ast.parse((root/'utils/torch_functional.py').read_text())
    reducers = ast.Module(body=[node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in ('masked_mean','masked_sum')], type_ignores=[])
    namespace = {}
    exec(compile(reducers, str(root/'utils/torch_functional.py'), 'exec'), namespace)
    for module in modules[:2]:
        module.verl_F = SimpleNamespace(**namespace)
    return SimpleNamespace(core=modules[0], mix=modules[1], batching=modules[2])


def cfg(method, clip=False):
    return OmegaConf.create(dict(
        policy_loss=dict(loss_mode=method, hybrid_loss_normalization='reference',
                         hybrid_remove_clip=not clip, hpt_sft_coef=1.7, luffy_mu=.1),
        clip_ratio=.2, clip_ratio_low=.2, clip_ratio_high=.2, global_batch_info={},
        use_kl_loss=False, ppo_mini_batch_size=4, ppo_micro_batch_size_per_gpu=2,
        ppo_max_token_len_per_gpu=10, use_dynamic_bsz=True, ppo_epochs=1,
        entropy_coeff=.001, calculate_entropy=True, loss_agg_mode='token-mean',
        use_rollout_log_probs=False))


def original_loss(reference, method, old, lp, adv, mask, expert, clip=False):
    if method == 'hpt':
        result = lp.sum() * 0.
        if (~expert).any():
            result = result + reference.core.compute_policy_loss(
                old[~expert], lp[~expert], adv[~expert], mask[~expert], .2,
                loss_remove_token_mean=True, loss_remove_clip=not clip)[0]
        if expert.any() and mask[expert].any():
            result = result + 1.7 * reference.mix.compute_sft_pure_loss(lp[expert], mask[expert])
        return result
    # GRPO-LUFFY changes group construction only. Its RL normalization uses
    # the same token objective as LUFFY on the resulting group.
    return reference.mix.compute_token_on_off_policy_loss(
        old, lp, adv, mask, .2, 1.2, expert[:, None].expand_as(mask), .2,
        off_policy_reshape='p_div_p_0.1', loss_remove_token_mean=True,
        loss_remove_clip=not clip)['pg_loss']


@pytest.mark.parametrize('method', ['hpt', 'luffy', 'grpo_luffy'])
@pytest.mark.parametrize('branch', ['online', 'expert', 'mixed'])
@pytest.mark.parametrize('clip', [False, True])
def test_reference_loss_and_gradients(reference, method, branch, clip):
    lp = torch.tensor([[-2., -3., -1., -4.], [-1., -4., -2., -3.],
                       [-5., -1., -3., -2.]], dtype=torch.float64, requires_grad=True)
    old = torch.full_like(lp, -2.5)
    adv = torch.tensor([[.5]*4, [-.7]*4, [.3]*4], dtype=torch.float64)
    mask = torch.tensor([[1., 1., 1., 0.], [1., 0., 0., 0.], [1., 1., 0., 0.]], dtype=torch.float64)
    expert = torch.tensor([False, True, False])
    if branch != 'mixed':
        expert.fill_(branch == 'expert')
    actual, metrics = hybrid_policy_loss(old, lp, adv, mask, expert, method, cfg(method, clip))
    expected = original_loss(reference, method, old, lp, adv, mask, expert, clip)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(torch.autograd.grad(actual, lp, retain_graph=True)[0],
                               torch.autograd.grad(expected, lp)[0], rtol=1e-12, atol=1e-12)
    assert sum(metrics[k] for k in ('actor/grpo_loss','actor/sft_loss','actor/luffy_loss')) == pytest.approx(expected.item())


def data_batch():
    mask = torch.tensor([[1.,1.,1.,0.], [1.,0.,0.,0.], [1.,1.,0.,0.], [0.,0.,0.,0.]])
    attention = torch.tensor([[1,1,1,1,1,0], [0,1,1,1,0,0], [0,1,1,1,1,0], [0,1,1,0,0,0]])
    return DataProto.from_dict(tensors=dict(
        responses=torch.tensor([[1,2,3,1],[2,1,1,1],[3,1,2,1],[1,1,1,1]]),
        input_ids=torch.ones(4,6,dtype=torch.long), attention_mask=attention,
        position_ids=(attention.cumsum(-1)-1).clamp_min(0), response_mask=mask,
        old_log_probs=torch.full((4,4), -2.), advantages=torch.tensor([[.5]*4,[.7]*4,[-.3]*4,[0.]*4]),
        expert_mask=torch.tensor([False,True,False,True]), hybrid_padding_mask=torch.tensor([False]*4)),
        meta_info={'temperature':1.})


def test_microbatch_partitions_match_original(reference):
    data = data_batch()
    _, original = reference.batching.rearrange_micro_batches(data.batch, 10)
    from src.verl010_batching import get_seqlen_balanced_partitions
    assert get_seqlen_balanced_partitions(data.batch['attention_mask'].sum(-1).tolist(), 2, False) == original
    # Remove dispatch padding, rather than creating a complete mini-batch update.
    data.batch['hybrid_padding_mask'][-1] = True
    batches = prepare_reference_minibatches(data, 2)
    assert [len(batch) for batch in batches] == [2,1]


@pytest.mark.parametrize('method', ['hpt','luffy','grpo_luffy'])
def test_reference_actor_adamw_step(reference, monkeypatch, method):
    """Real actor accumulation vs the reference loop on the same weights/data."""
    from verl.workers.actor import dp_actor
    from verl.utils.profiler import performance
    monkeypatch.setattr(dp_actor, 'get_device_id', lambda:'cpu')
    monkeypatch.setattr(performance, '_get_current_mem_info', lambda:('0','0','0','0'))
    torch.manual_seed(17)
    actual = torch.nn.Linear(1,4).double()
    expected = torch.nn.Linear(1,4).double()
    expected.load_state_dict(actual.state_dict())
    actual_optim = torch.optim.AdamW(actual.parameters(), lr=5e-6, weight_decay=.01)
    expected_optim = torch.optim.AdamW(expected.parameters(), lr=5e-6, weight_decay=.01)
    data = data_batch()

    def forward(module, tensors):
        logits = module(tensors['responses'].double().unsqueeze(-1))
        logp = logits.log_softmax(-1)
        return logp[...,1], -(logp.exp()*logp).sum(-1)

    for piece in prepare_reference_microbatches(data, 10):
        tensors = piece.batch
        lp, entropy = forward(expected, tensors)
        objective = original_loss(reference, method, tensors['old_log_probs'], lp,
            tensors['advantages'], tensors['response_mask'], tensors['expert_mask'])
        entropy_loss = (entropy*tensors['response_mask']).sum()/tensors['response_mask'].sum().clamp_min(1)
        ((objective - .001*entropy_loss)/2).backward()  # nominal mini=4, micro=2
    torch.nn.utils.clip_grad_norm_(expected.parameters(),1.)
    expected_optim.step()

    def actor_forward(inputs, **kwargs):
        lp, entropy = forward(actual, inputs)
        return {'log_probs':lp, 'entropys':entropy}

    def step():
        norm = torch.nn.utils.clip_grad_norm_(actual.parameters(),1.)
        actual_optim.step()
        return norm

    actor = SimpleNamespace(config=cfg(method), actor_module=actual,
        actor_optimizer=actual_optim, use_prefix_grouper=False, scaler=None,
        ulysses_sequence_parallel_size=1, _forward_micro_batch=actor_forward,
        _optimizer_step=step, _update_teacher_shadow=lambda **kwargs:None)
    metrics = dp_actor.DataParallelPPOActor.update_policy(actor, data)
    for new, old in zip(actual.parameters(), expected.parameters(), strict=True):
        torch.testing.assert_close(new,old,rtol=1e-12,atol=1e-12)
    assert sum(metrics[k] for k in ('actor/grpo_loss','actor/sft_loss','actor/luffy_loss')) == pytest.approx(metrics['actor/pg_loss'])


def test_original_gradient_skip_threshold():
    from verl.workers.actor import dp_actor
    module = torch.nn.Linear(1,1,bias=False)
    optimizer = torch.optim.AdamW(module.parameters(),lr=5e-6)
    configuration = cfg('hpt')
    configuration.grad_clip = 1.
    configuration.policy_loss.hybrid_max_grad_norm = 80.
    actor = SimpleNamespace(config=configuration, actor_module=module, actor_optimizer=optimizer, scaler=None)
    before = module.weight.detach().clone()
    module.weight.grad = torch.full_like(module.weight,100.)
    norm = dp_actor.DataParallelPPOActor._optimizer_step(actor)
    assert norm.item() == pytest.approx(100.)
    torch.testing.assert_close(module.weight,before)
    assert not optimizer.state  # no step/moment update either


def test_shared_kim_reference_recipe():
    root = Path(__file__).resolve().parents[1]
    recipes = [OmegaConf.load(root/'configs/run_kim'/f'{name}.yaml') for name in ('hpt','luffy','grpo_luffy')]
    expected = dict(learning_rate=5e-6, total_training_steps=500, per_device_batch_size=32,
        group_size=8, ppo_mini_batch_size=64, ppo_micro_batch_size=64, entropy_coeff=.001,
        max_grad_norm=1., hybrid_max_grad_norm=80., norm_adv_by_std_in_grpo=False,
        hybrid_remove_clip=True, hybrid_loss_normalization='reference', kl_loss_coef=0.)
    for recipe in recipes:
        for key,value in expected.items():
            actual = recipe[key]
            if key == 'learning_rate':
                actual = float(actual)
            assert actual == value, (recipe.method,key)
