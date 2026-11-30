from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir

from src.hybrid_algos import hybrid_policy_loss, joint_luffy_advantages
from src.hybrid_main import _expert_tokens, _prepare_actor_update_batch
from verl.protocol import DataProto
from verl.trainer.ppo.core_algos import get_policy_loss_fn
from verl.utils.config import omega_conf_to_dataclass, validate_config
from verl.workers.config import FSDPActorConfig, PolicyLossConfig


def actor_config(method):
    return OmegaConf.create(dict(policy_loss=dict(loss_mode=method, hybrid_loss_normalization="framework"), clip_ratio=0.2, clip_ratio_low=0.2, clip_ratio_high=0.2,
                                 global_batch_info={}, use_kl_loss=False,
                                 kl_loss_coef=0, ppo_mini_batch_size=1))


@pytest.mark.parametrize('method', ['luffy', 'hpt', 'grpo_luffy'])
@pytest.mark.parametrize('expert', [False, True])
def test_objective_and_gradient(method, expert):
    cfg = actor_config(method)
    lp = torch.tensor([[-2.0, -3.0]], requires_grad=True)
    old = lp.detach().clone()
    adv = torch.tensor([[0.75, -0.25]])
    loss, _ = get_policy_loss_fn(method)(old_log_prob=old, log_prob=lp,
        advantages=adv, response_mask=torch.ones_like(lp), expert_mask=torch.tensor([expert]), config=cfg)
    if expert and method == 'hpt':
        expected = -lp.mean()
    elif expert:
        p = lp.exp()
        expected = (-adv * p / (p + 0.1)).mean()
    else:
        expected = (-adv * (lp-old).exp()).mean()
    torch.testing.assert_close(loss, expected)
    actual_grad, = torch.autograd.grad(loss, lp, retain_graph=True)
    expected_grad, = torch.autograd.grad(expected, lp)
    torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize('method', ['luffy', 'hpt', 'grpo_luffy'])
def test_padding_only_microbatch(method):
    lp = torch.tensor([[-1000., -2.]], requires_grad=True)
    loss, _ = hybrid_policy_loss(lp.detach(), lp, torch.zeros_like(lp),
        torch.zeros_like(lp), torch.tensor([True]), method, actor_config(method))
    loss.backward()
    assert loss.item() == 0
    assert torch.isfinite(lp.grad).all()
    assert not lp.grad.any()


def test_joint_advantages():
    scores = torch.tensor([0., 0., 1., 1., 0., 1.])
    mask = torch.ones(6, 2)
    adv = joint_luffy_advantages(scores, mask, ['a', 'a', 'a', 'b', 'b', 'b'])
    torch.testing.assert_close(adv[:, 0], torch.tensor([-1/3, -1/3, 2/3, 1/3, -2/3, 1/3]))


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 0  # attention must preserve EOS even when EOS == PAD

    def encode(self, text, add_special_tokens=False):
        return [7, 8] if text else []


def make_batch():
    responses = torch.tensor([[3, 0, 0, 0]] * 4)
    prompts = torch.tensor([[0, 5, 6]] * 4)
    mask = torch.tensor([[0, 1, 1, 1, 1, 0, 0]] * 4)
    return DataProto.from_dict(tensors=dict(prompts=prompts, responses=responses,
        input_ids=torch.cat([prompts, responses], -1), attention_mask=mask,
        position_ids=(mask.cumsum(-1)-1).clamp_min(0), response_mask=mask[:, -4:].clone(),
        old_log_probs=torch.full((4, 4), -1.), advantages=torch.tensor([[0.]*4,[0.]*4,[.5]*4,[-.5]*4]),
        token_level_scores=torch.tensor([[0.]*4,[0.]*4,[1.,0.,0.,0.],[0.]*4])),
        non_tensors=dict(uid=np.array(['failed','failed','solved','solved'], dtype=object),
            extra_info=np.array([{'solution':'proof', 'problem':'question'}]*4, dtype=object)))


@pytest.mark.parametrize('method', ['hpt', 'luffy'])
def test_mixed_actor_batch(method):
    batch = make_batch()
    original = batch.batch.clone()
    trainer = SimpleNamespace(config=OmegaConf.create(dict(
        algorithm=dict(adv_estimator='grpo', use_kl_in_reward=False, norm_adv_by_std_in_grpo=False),
        actor_rollout_ref=dict(actor=OmegaConf.to_container(actor_config(method)), rollout=dict(n=2)))),
        tokenizer=Tokenizer())
    result = _prepare_actor_update_batch(trainer, batch)
    active = result.batch['response_mask'].sum(-1) > 0
    experts = result.batch['expert_mask'] & active
    assert experts.sum().item() == (1 if method == 'hpt' else 2)
    assert active.sum().item() == (3 if method == 'hpt' else 6)
    assert len(result) % 2 == 0
    assert result.batch['response_mask'][experts, 2].all()  # EOS == PAD remains active
    assert result.batch['attention_mask'][experts, -2].all()
    if method == 'hpt':
        assert set(result.non_tensor_batch['uid'][active & ~experts]) == {'solved'}
    else:
        failed = np.flatnonzero(result.non_tensor_batch['uid'] == 'failed')
        torch.testing.assert_close(result.batch['advantages'][failed, 0], torch.tensor([-1/3,-1/3,2/3]))
    for key in original.keys():
        torch.testing.assert_close(batch.batch[key], original[key])


@pytest.mark.parametrize('scores', [[0.,0.,0.,0.], [1.,0.,1.,0.]])
def test_hpt_single_branch_batches(scores):
    batch = make_batch()
    batch.batch['token_level_scores'].zero_()
    batch.batch['token_level_scores'][:, 0] = torch.tensor(scores)
    trainer = SimpleNamespace(config=OmegaConf.create(dict(
        algorithm=dict(adv_estimator='grpo', use_kl_in_reward=False),
        actor_rollout_ref=dict(actor=OmegaConf.to_container(actor_config('hpt')), rollout=dict(n=2)))),
        tokenizer=Tokenizer())
    result = _prepare_actor_update_batch(trainer, batch)
    active = result.batch['response_mask'].sum(-1) > 0
    assert result.batch['expert_mask'][active].all() if not any(scores) else not result.batch['expert_mask'][active].any()


def test_invalid_expert_is_rejected():
    with pytest.raises(ValueError, match='require'):
        _expert_tokens(Tokenizer(), '', 4)
    with pytest.raises(ValueError, match='exceeding'):
        _expert_tokens(Tokenizer(), 'proof', 2)


@pytest.mark.parametrize('method', ['luffy', 'hpt', 'grpo_luffy'])
def test_reference_normalization(method):
    cfg = actor_config(method)
    cfg.policy_loss.hybrid_loss_normalization = 'reference'
    lp = torch.full((3, 4), -2., requires_grad=True)
    mask = torch.ones_like(lp)
    loss, _ = hybrid_policy_loss(lp.detach(), lp, mask, mask,
        torch.ones(3, dtype=torch.bool), method, cfg)
    expected = -lp.mean() if method == 'hpt' else -(lp.exp()/(lp.exp()+0.1)).sum()/4
    torch.testing.assert_close(loss, expected)


_REPO_ROOT = Path(__file__).resolve().parents[1]
_HYBRID_CONFIGS = sorted(
    path for path in (_REPO_ROOT / 'configs').glob('*/*.yaml')
    if path.stem.endswith(('_luffy', '_hpt')) or
    (path.parent.name == 'run_kim' and path.stem in ('luffy', 'hpt'))
)


@pytest.mark.parametrize('config_path', _HYBRID_CONFIGS,
                         ids=lambda path: str(path.relative_to(_REPO_ROOT)))
def test_training_config_instantiation(config_path):
    """Exercise the conversion/validation that --cfg job does not execute."""
    recipe = OmegaConf.load(config_path)
    hybrid_params = {key: value for key, value in recipe.items()
                     if key.startswith(('hybrid_', 'luffy_', 'hpt_'))}
    overrides = [
        'actor_rollout_ref.actor.strategy=fsdp2',
        'actor_rollout_ref.actor.use_dynamic_bsz=True',
        'actor_rollout_ref.actor.use_kl_loss=False',
        'actor_rollout_ref.actor.kl_loss_coef=0.0',
        f'actor_rollout_ref.actor.policy_loss.loss_mode={recipe.method}',
        f'actor_rollout_ref.actor.ppo_mini_batch_size={recipe.ppo_mini_batch_size}',
        f'actor_rollout_ref.rollout.n={recipe.group_size}',
        f'data.train_batch_size={recipe.per_device_batch_size * (8 // recipe.vllm_tensor_parallel_size)}',
        'algorithm.adv_estimator=grpo',
        f'algorithm.norm_adv_by_std_in_grpo={recipe.get("norm_adv_by_std_in_grpo", False)}',
        'algorithm.use_kl_in_reward=False',
    ]
    overrides.extend(f'+actor_rollout_ref.actor.policy_loss.{key}={value}'
                     for key, value in hybrid_params.items())
    with initialize_config_dir(
            config_dir=str(_REPO_ROOT / 'third_party/verl/verl/trainer/config'), version_base=None):
        config = compose(config_name='ppo_trainer', overrides=overrides)
    actor = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
    assert isinstance(actor, FSDPActorConfig)
    assert isinstance(actor.policy_loss, PolicyLossConfig)
    for key, value in hybrid_params.items():
        assert actor.policy_loss[key] == value
    validate_config(config, use_reference_policy=False, use_critic=False)


def grpo_luffy_trainer(use_std=False):
    return SimpleNamespace(config=OmegaConf.create(dict(
        algorithm=dict(adv_estimator='grpo', use_kl_in_reward=False,
                       norm_adv_by_std_in_grpo=use_std),
        actor_rollout_ref=dict(actor=OmegaConf.to_container(actor_config('grpo_luffy')),
                              rollout=dict(n=2)))), tokenizer=Tokenizer())


@pytest.mark.parametrize('use_std', [False, True])
@pytest.mark.parametrize('interleaved', [False, True])
def test_grpo_luffy_replaces_one_failed_row(use_std, interleaved):
    batch = make_batch()
    if interleaved:
        batch = batch.select_idxs([0, 2, 1, 3])
    original = batch.batch.clone()
    trainer = grpo_luffy_trainer(use_std)
    # GRPO-LUFFY must use all-wrong gating regardless of the HPT gate.
    trainer.config.actor_rollout_ref.actor.policy_loss.hpt_switch_gate = 8
    result = _prepare_actor_update_batch(trainer, batch)
    assert len(result) == len(batch)
    failed = torch.tensor(result.non_tensor_batch['uid'] == 'failed')
    solved = ~failed
    expert = result.batch['expert_mask']
    assert failed.sum() == 2  # G-1 online + one expert, not G+1
    assert expert.sum() == 1
    assert not expert[solved].any()
    expected = .5 / (torch.tensor([0., 1.]).std() + 1e-6) if use_std else .5
    torch.testing.assert_close(result.batch['advantages'][expert, 0], torch.tensor([expected]))
    torch.testing.assert_close(result.batch['advantages'][failed & ~expert, 0], torch.tensor([-expected]))
    original_solved = torch.tensor(batch.non_tensor_batch['uid'] == 'solved')
    torch.testing.assert_close(result.batch['advantages'][solved], batch.batch['advantages'][original_solved])
    for key in original.keys():
        torch.testing.assert_close(batch.batch[key], original[key])


@pytest.mark.parametrize('all_wrong', [False, True])
def test_grpo_luffy_single_branch_batches(all_wrong):
    batch = make_batch()
    if all_wrong:
        batch.batch['token_level_scores'].zero_()
    else:
        # Neither group needs an expert. Missing traces must be allowed here.
        batch.batch['token_level_scores'][0, 0] = 1
        batch.non_tensor_batch.pop('extra_info')
    result = _prepare_actor_update_batch(grpo_luffy_trainer(), batch)
    assert len(result) == len(batch)
    assert result.batch['expert_mask'].sum() == (2 if all_wrong else 0)
    if not all_wrong:
        for key in ('responses', 'old_log_probs', 'advantages'):
            torch.testing.assert_close(result.batch[key], batch.batch[key])


def test_grpo_luffy_group_of_eight():
    batch = make_batch().repeat(repeat_times=4, interleave=False)
    result = _prepare_actor_update_batch(grpo_luffy_trainer(), batch)
    failed = torch.tensor(result.non_tensor_batch['uid'] == 'failed')
    expert = result.batch['expert_mask']
    assert len(result) == 16
    assert (failed & ~expert).sum() == 7
    torch.testing.assert_close(result.batch['advantages'][expert, 0], torch.tensor([7/8]))
    torch.testing.assert_close(result.batch['advantages'][failed & ~expert, 0], torch.full((7,), -1/8))


def test_grpo_luffy_online_loss_matches_vanilla_grpo():
    config = actor_config('grpo_luffy')
    config.clip_ratio_low, config.clip_ratio_high = .1, .3
    config.clip_ratio_c = 3.
    lp = torch.tensor([[-1., -3., -4.], [-2., -1., -6.]], requires_grad=True)
    old = torch.tensor([[-2., -2., -2.], [-1., -2., -3.]])
    adv = torch.tensor([[1., -1., .5], [-1., 1., -.5]])
    mask = torch.tensor([[1., 1., 0.], [1., 1., 1.]])
    kwargs = dict(old_log_prob=old, log_prob=lp, advantages=adv, response_mask=mask,
                  config=config, rollout_is_weights=torch.full_like(lp, .7))
    actual, _ = get_policy_loss_fn('grpo_luffy')(**kwargs, expert_mask=torch.zeros(2, dtype=torch.bool))
    expected, _ = get_policy_loss_fn('vanilla')(**kwargs)
    torch.testing.assert_close(actual, expected)
    actual_grad, = torch.autograd.grad(actual, lp, retain_graph=True)
    expected_grad, = torch.autograd.grad(expected, lp)
    torch.testing.assert_close(actual_grad, expected_grad)
