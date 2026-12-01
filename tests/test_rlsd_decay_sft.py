import asyncio
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from src import rlsd_decay_sft as decay

from verl.protocol import DataProto
from verl.trainer.ppo import core_algos


def config():
    return OmegaConf.create(dict(
        policy_loss=dict(loss_mode='rlsd_decay_sft', epsilon=.2, epsilon_w=.2, lam=.65),
        clip_ratio=.2, clip_ratio_low=.1, clip_ratio_high=.3,
        global_batch_info={}, use_kl_loss=False, ppo_mini_batch_size=4,
        ppo_epochs=1, use_dynamic_bsz=True, entropy_coeff=0.,
        ppo_micro_batch_size_per_gpu=4, ppo_max_token_len_per_gpu=32,
        calculate_entropy=False, loss_agg_mode='token-mean', use_rollout_log_probs=True))


def state(rho, lam=.65, sft=None, rl=None):
    return dict(expert_prefix_ratio=rho, rlsd_guidance_lambda=lam,
                sft_coef=rho if sft is None else sft, rl_coef=1-rho if rl is None else rl)


def inputs():
    lp = torch.tensor([[-2., -1.7, -2.4, -1.2], [-1.5, -2.2, -1.9, -3.]],
                      dtype=torch.float64, requires_grad=True)
    old = torch.tensor([[-2.1, -2., -2., -1.], [-1.4, -2.1, -2., -3.]], dtype=lp.dtype)
    adv = torch.tensor([[.7, -.4, .8, -.5], [-.6, .3, -.2, .4]], dtype=lp.dtype)
    mask = torch.tensor([[1., 1., 1., 0.], [1., 1., 0., 0.]], dtype=lp.dtype)
    teacher = torch.tensor([[-1., -3., -2.2, -2.], [-2.8, -1.1, -3., -1.]],
                           dtype=lp.dtype, requires_grad=True)
    return lp, old, adv, mask, teacher


def loss(lp, old, adv, mask, prefix, current, teacher=None, cfg=None):
    return core_algos.compute_policy_loss_rlsd_decay_sft(
        old_log_prob=old, log_prob=lp, advantages=adv, response_mask=mask,
        expert_prefix_mask=prefix, student_rollout_mask=mask-prefix,
        teacher_log_probs=teacher, decay_state=current, config=cfg or config(),
        loss_agg_mode='token-mean')


def assert_parity(actual, expected, lp, reference):
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    actual_grad, = torch.autograd.grad(actual, lp)
    expected_grad, = torch.autograd.grad(expected, reference)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize('boundary', ['sft', 'rlsd', 'vanilla'])
def test_boundary_loss_and_gradient_parity(boundary):
    lp, old, adv, mask, teacher = inputs()
    reference = lp.detach().clone().requires_grad_()
    cfg = config()
    if boundary == 'sft':
        actual, _ = loss(lp, old, adv, mask, mask, state(1), teacher)
        expected = (-reference * mask).sum() / mask.sum()
    else:
        lam = .65 if boundary == 'rlsd' else 0.
        actual, _ = loss(lp, old, adv, mask, torch.zeros_like(mask), state(0, lam), teacher)
        kwargs = dict(old_log_prob=old, log_prob=reference, advantages=adv,
                      response_mask=mask, config=cfg, loss_agg_mode='token-mean')
        if boundary == 'rlsd':
            expected, _ = core_algos.compute_policy_loss_rlsd(**kwargs, teacher_log_probs=teacher)
        else:
            expected, _ = core_algos.compute_policy_loss_vanilla(**kwargs)
    assert_parity(actual, expected, lp, reference)


@pytest.mark.parametrize('sft,rl', [(1., 0.), (0., 1.), (.3, .7)])
def test_disjoint_branch_gradients_and_detached_teacher(sft, rl):
    lp, old, adv, mask, teacher = inputs()
    old.requires_grad_()
    adv.requires_grad_()
    prefix = torch.tensor([[1., 0., 0., 0.], [1., 1., 0., 0.]], dtype=lp.dtype)
    actual, metrics = loss(lp, old, adv, mask, prefix, state(.5, sft=sft, rl=rl), teacher)
    actual.backward()
    expected_prefix = -sft * prefix / prefix.sum()
    torch.testing.assert_close(lp.grad[prefix.bool()], expected_prefix[prefix.bool()])
    assert not lp.grad[~mask.bool()].any()
    if rl == 0:
        assert not lp.grad[(mask-prefix).bool()].any()
    assert teacher.grad is None
    assert old.grad is None
    assert adv.grad is None
    assert metrics['actor/total_loss'] == pytest.approx(actual.item())
    assert actual.item() == pytest.approx(sft * metrics['actor/sft_loss'] + rl * metrics['actor/rlsd_loss'])


@pytest.mark.parametrize('advantage', [0., 1.])
def test_homogeneous_group_zero_advantage_keeps_sft(advantage):
    rewards = torch.full((4, 3), advantage)
    mask = torch.tensor([[1., 1., 1.]]).expand(4, 3)
    advantages, _ = core_algos.compute_grpo_outcome_advantage(
        token_level_rewards=rewards, response_mask=mask, index=np.array(['same'] * 4))
    assert not advantages.any()
    lp = torch.full((4, 3), -2., requires_grad=True)
    prefix = torch.tensor([[1., 1., 0.]]).expand_as(lp)
    actual, metrics = loss(lp, lp.detach(), advantages, mask, prefix, state(.5), lp.detach())
    actual.backward()
    assert actual.item() == pytest.approx(1.)
    assert metrics['actor/rlsd_loss'] == 0.
    assert lp.grad[:, :2].abs().sum() > 0
    assert not lp.grad[:, 2].any()


@pytest.mark.parametrize('lam', [0., .5, 1.])
def test_guidance_never_flips_advantage_direction(lam):
    lp = torch.full((1, 5), -2., requires_grad=True)
    adv = torch.tensor([[1., -1., 0., 2., -2.]])
    teacher = torch.tensor([[100., 100., -100., -100., -100.]], requires_grad=True)
    actual, _ = loss(lp, lp.detach(), adv, torch.ones_like(lp), torch.zeros_like(lp), state(0, lam), teacher)
    actual.backward()
    assert torch.isfinite(actual)
    torch.testing.assert_close(lp.grad.sign(), -adv.sign())
    assert teacher.grad is None


@pytest.mark.parametrize('branch', ['empty', 'prefix', 'suffix'])
@pytest.mark.parametrize('lam', [0., .65])
def test_empty_masks_are_finite_and_padding_has_zero_gradient(branch, lam):
    lp, old, adv, mask, teacher = inputs()
    if branch == 'empty':
        mask = torch.zeros_like(mask)
    prefix = mask if branch == 'prefix' else torch.zeros_like(mask)
    actual, metrics = loss(lp, old, adv, mask, prefix, state(.5, lam), teacher)
    actual.backward()
    assert torch.isfinite(actual)
    assert all(np.isfinite(value) for value in metrics.values())
    assert torch.isfinite(lp.grad).all()
    assert not lp.grad[~mask.bool()].any()
    if branch == 'empty':
        assert actual.item() == 0.


def test_group_repetition_does_not_multiply_sft_weight():
    lp, old, adv, mask, teacher = inputs()
    prefix = mask.clone()
    original, _ = loss(lp, old, adv, mask, prefix, state(1))
    repeated_lp = lp.detach().repeat_interleave(4, 0).requires_grad_()
    repeated, _ = loss(repeated_lp, old.repeat_interleave(4, 0), adv.repeat_interleave(4, 0),
                       mask.repeat_interleave(4, 0), prefix.repeat_interleave(4, 0), state(1))
    torch.testing.assert_close(original, repeated)
    original_grad, = torch.autograd.grad(original, lp)
    repeated_grad, = torch.autograd.grad(repeated, repeated_lp)
    torch.testing.assert_close(original_grad, repeated_grad.reshape(2, 4, 4).sum(1))


@pytest.mark.parametrize('kind', ['linear', 'cosine', 'constant'])
def test_schedule_endpoints_independence_and_checkpoint_resume(kind):
    cfg = dict(expert_prefix_decay_type=kind, expert_prefix_decay_end_ratio=.4,
               rlsd_guidance_decay_start_ratio=.6, rlsd_guidance_decay_end_ratio=.8)
    first = decay.decay_state(cfg, 1, 101)
    assert first == state(1., .5)
    middle = decay.decay_state(cfg, 21, 101)
    assert middle['expert_prefix_ratio'] == pytest.approx(1. if kind == 'constant' else .5)
    assert middle['rlsd_guidance_lambda'] == .5
    last = decay.decay_state(cfg, 101, 101)
    assert last == state(1. if kind == 'constant' else 0., 0.)
    uninterrupted = [decay.decay_state(cfg, step, 101) for step in range(1, 102)]
    resumed_cfg = OmegaConf.create(OmegaConf.to_container(OmegaConf.create(cfg)))
    resumed = [decay.decay_state(resumed_cfg, step, 101) for step in range(64, 102)]
    assert resumed == uninterrupted[63:]
    assert resumed[0] != first


def test_schedule_constant_coefficients_and_invalid_configuration():
    cfg = dict(sft_coef_schedule='constant', sft_coef=2., rl_coef_schedule='constant', rl_coef=.3)
    assert decay.decay_state(cfg, 1, 1) == state(1., .5, sft=2., rl=.3)
    for bad in [dict(expert_prefix_start_ratio=1.1), dict(rlsd_guidance_end=float('nan')),
                dict(expert_prefix_decay_type='unknown'), dict(sft_coef_schedule='constant', sft_coef=-1)]:
        with pytest.raises(ValueError):
            decay.decay_state(bad, 10, 100)
    with pytest.raises(ValueError):
        decay.decay_state({}, 1, 0)


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return {'solution': [31, 32, 33], 'terminated': [31, 0, 99],
                'teacher': [61, 62], 'long': list(range(10, 30))}[text].copy()

    def apply_chat_template(self, messages, **kwargs):
        return [11, 12]


def trainer():
    return SimpleNamespace(
        tokenizer=Tokenizer(), global_steps=21, total_training_steps=101,
        config=OmegaConf.create(dict(
            data=dict(max_prompt_length=4, max_response_length=6),
            algorithm=dict(adv_estimator='grpo', use_kl_in_reward=False),
            actor_rollout_ref=dict(actor=OmegaConf.to_container(config()),
                                   rollout=dict(max_model_len=16)))),
        async_rollout_manager=SimpleNamespace(generate_sequences=Mock(side_effect=AssertionError('rollout called'))))


def object_array(values):
    result = np.empty(len(values), dtype=object)
    result[:] = values
    return result


def rollout_batch(current, prefixes=None):
    prefixes = [[31, 32, 33, 0], [31, 32, 33, 0]] if prefixes is None else prefixes
    return DataProto.from_dict(tensors=dict(seed=torch.zeros(len(prefixes), 1)), non_tensors=dict(
        raw_prompt=object_array([[dict(role='user', content='question')] for _ in prefixes]),
        uid=object_array(['same'] * len(prefixes)), rlsd_expert_prefix_ids=object_array(prefixes)),
        meta_info=dict(rlsd_decay_state=current))


def actor_batch(current):
    return DataProto.from_dict(tensors=dict(
        responses=torch.tensor([[31, 0, 0, 0], [32, 33, 0, 0]]),
        response_mask=torch.tensor([[1., 1., 0., 0.], [1., 1., 1., 0.]]),
        token_level_scores=torch.zeros(2, 4)), non_tensors=dict(
            rlsd_expert_prefix_length=np.array([1, 2]), uid=object_array(['same', 'same'])),
        meta_info=dict(rlsd_decay_state=current))


def test_expert_tokens_use_token_count_keep_first_eos_and_reject_truncation():
    tokenizer = Tokenizer()
    assert decay.expert_tokens(tokenizer, 'solution', 4) == [31, 32, 33, 0]
    assert decay.expert_tokens(tokenizer, 'terminated', 2) == [31, 0]
    for solution, width in [('solution', 3), ('long', 6), (' ', 6)]:
        with pytest.raises(ValueError):
            decay.expert_tokens(tokenizer, solution, width)


def test_prepare_rollout_shares_exact_token_prefix_with_group(monkeypatch):
    from src import self_distill_main as sd

    owner = trainer()
    monkeypatch.setattr(sd, '_extract_problems_answers_solutions',
                        lambda self, batch: (['q'] * len(batch), ['a'] * len(batch), ['solution'] * len(batch)))
    batch = rollout_batch(state(.5))
    decay.prepare_rollout(owner, batch)
    assert batch.meta_info['rlsd_decay_state'] == state(.5, .5)
    assert batch.non_tensor_batch['rlsd_expert_prefix_ids'].tolist() == [[31, 32], [31, 32]]
    repeated = batch.repeat(repeat_times=3, interleave=True)
    assert repeated.non_tensor_batch['rlsd_expert_prefix_ids'].tolist() == [[31, 32]] * 6
    owner.global_steps = 101
    decay.prepare_rollout(owner, batch)
    assert batch.non_tensor_batch['rlsd_expert_prefix_ids'].tolist() == [[], []]


def test_baseline_prepare_and_generate_are_unchanged(monkeypatch):
    from src import self_distill_main as sd

    owner = trainer()
    owner.config.actor_rollout_ref.actor.policy_loss.loss_mode = 'vanilla'
    extract = Mock(side_effect=AssertionError('baseline extracted GT'))
    monkeypatch.setattr(sd, '_extract_problems_answers_solutions', extract)
    batch = rollout_batch(state(.5))
    batch.meta_info.clear()
    batch.non_tensor_batch.pop('rlsd_expert_prefix_ids')
    before = deepcopy(batch.non_tensor_batch)
    decay.prepare_rollout(owner, batch)
    output = DataProto.from_dict(tensors=dict(responses=torch.tensor([[1], [2]])))
    owner.async_rollout_manager.generate_sequences = Mock(return_value=output)
    assert decay.generate_rollout(owner, batch) is output
    owner.async_rollout_manager.generate_sequences.assert_called_once_with(batch)
    assert batch.meta_info == {}
    assert set(batch.non_tensor_batch) == set(before)
    extract.assert_not_called()


def test_pure_sft_generate_never_rolls_out_or_builds_teacher_and_rewards_full_response(monkeypatch):
    from src import self_distill_main as sd

    owner = trainer()
    teacher = Mock(side_effect=AssertionError('teacher called'))
    monkeypatch.setattr(sd, '_build_teacher_batch_from_prompts', teacher)
    batch = rollout_batch(state(1))
    seen = []

    def reward(full_batch):
        seen.append(full_batch)
        torch.testing.assert_close(full_batch.batch['responses'], torch.tensor([[31, 32, 33, 0, 0, 0]] * 2))
        torch.testing.assert_close(full_batch.batch['response_mask'], torch.tensor([[1, 1, 1, 1, 0, 0]] * 2))
        assert full_batch.non_tensor_batch['uid'].tolist() == ['same', 'same']
        return DataProto.from_dict(tensors=dict(token_level_scores=torch.zeros(2, 6)))

    owner._compute_reward_colocate = Mock(side_effect=reward)
    output = decay.generate_rollout(owner, batch)
    output.non_tensor_batch['uid'] = batch.non_tensor_batch['uid']
    assert decay.prepare_actor_batch(owner, output) is None
    assert len(seen) == 1
    owner.async_rollout_manager.generate_sequences.assert_not_called()
    teacher.assert_not_called()
    torch.testing.assert_close(output.batch['expert_prefix_mask'], output.batch['response_mask'])
    assert not output.batch['student_rollout_mask'].any()
    assert output.batch['attention_mask'][:, 4:8].all()
    assert not output.batch['attention_mask'][:, 8:].any()
    assert owner._decay_step_metrics['train/all_wrong_group_ratio'] == 1.


@pytest.mark.parametrize('current', [state(1), state(.5, 0), state(.5, .65, rl=0)])
def test_prepare_actor_skips_teacher_and_partitions_masks(monkeypatch, current):
    from src import self_distill_main as sd

    teacher = Mock(side_effect=AssertionError('teacher called'))
    monkeypatch.setattr(sd, '_build_teacher_context_payloads', teacher)
    owner = trainer()
    batch = actor_batch(current)
    assert decay.prepare_actor_batch(owner, batch) is None
    teacher.assert_not_called()
    prefix = batch.batch['expert_prefix_mask']
    suffix = batch.batch['student_rollout_mask']
    torch.testing.assert_close(prefix + suffix, batch.batch['response_mask'])
    assert not (prefix * suffix).any()
    assert suffix[0, 1] == 1
    assert suffix[1, 2] == 1


def test_prepare_actor_teacher_receives_full_response_mask(monkeypatch):
    from src import self_distill_main as sd

    owner = trainer()
    batch = actor_batch(state(.5))
    monkeypatch.setattr(
        sd, '_extract_problems_answers_solutions', lambda *args: (['q'] * 2, ['a'] * 2, ['solution'] * 2))
    monkeypatch.setattr(sd, '_build_teacher_context_payloads', lambda *args: dict(teacher_prompts=['teacher'] * 2))
    helper = Mock(return_value='teacher batch')
    monkeypatch.setattr(sd, '_build_teacher_batch_from_prompts', helper)
    assert decay.prepare_actor_batch(owner, batch) == 'teacher batch'
    assert helper.call_args.kwargs['response_mask'] is batch.batch['response_mask']
    assert helper.call_args.kwargs['preserve_prompt'] is True
    assert helper.call_args.args[2] is batch.batch['responses']


def test_teacher_helper_response_mask_preserves_eos_when_pad_equals_eos(monkeypatch):
    from src import self_distill_main as sd

    owner = trainer()
    monkeypatch.setattr(sd, '_teacher_total_token_budget', lambda self: 12)
    responses = torch.tensor([[31, 0, 0, 0], [32, 33, 0, 0]])
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]])
    output = sd._build_teacher_batch_from_prompts(owner, ['teacher'] * 2, responses,
                                                 response_mask=mask, preserve_prompt=True)
    torch.testing.assert_close(output.batch['teacher_input_ids'][:, -4:], responses)
    torch.testing.assert_close(output.batch['teacher_attention_mask'][:, -4:], mask)
    assert output.batch['teacher_position_ids'][0, 3] == 3
    monkeypatch.setattr(sd, '_teacher_total_token_budget', lambda self: 3)
    with pytest.raises(ValueError):
        sd._build_teacher_batch_from_prompts(owner, ['teacher'] * 2, responses,
                                             response_mask=mask, preserve_prompt=True)


@pytest.mark.parametrize('budget', ['prompt', 'context'])
def test_pure_sft_rejects_length_overflow(budget):
    owner = trainer()
    owner._compute_reward_colocate = Mock(side_effect=AssertionError('reward called'))
    if budget == 'prompt':
        owner.config.data.max_prompt_length = 1
    else:
        owner.config.actor_rollout_ref.rollout.max_model_len = 5
    with pytest.raises(ValueError):
        decay.generate_rollout(owner, rollout_batch(state(1)))
    owner.async_rollout_manager.generate_sequences.assert_not_called()
    owner._compute_reward_colocate.assert_not_called()


def agent():
    server = SimpleNamespace(generate=AsyncMock(return_value=SimpleNamespace(
        token_ids=[41, 0, 99], log_probs=[-.1, -.2, -.3], num_preempted=0,
        routed_experts=None, extra_fields={})))
    owner = SimpleNamespace(processor=None, prompt_length=4, response_length=6,
        rollout_config=OmegaConf.create(dict(max_model_len=16)), server_manager=server,
        process_vision_info=AsyncMock(return_value={}), apply_chat_template=AsyncMock(return_value=[11, 12]))
    return owner


def run_agent(owner, params, **kwargs):
    from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop

    return asyncio.run(SingleTurnAgentLoop.run(owner, params, **kwargs))


def test_evaluation_raw_prompt_without_prefix_matches_baseline_server_contract():
    raw = [dict(role='user', content='question')]
    params = dict(temperature=.7, max_new_tokens=2)
    evaluation = agent()
    baseline = agent()
    actual = run_agent(evaluation, params, raw_prompt=raw, solution='solution')
    expected = run_agent(baseline, deepcopy(params), raw_prompt=deepcopy(raw))
    actual_call = dict(evaluation.server_manager.generate.call_args.kwargs)
    expected_call = dict(baseline.server_manager.generate.call_args.kwargs)
    actual_call.pop('request_id')
    expected_call.pop('request_id')
    assert actual_call == expected_call == dict(prompt_ids=[11, 12], sampling_params=params,
                                               image_data=None, video_data=None)
    for key in ['prompt_ids', 'response_ids', 'response_mask', 'response_logprobs', 'extra_fields']:
        assert getattr(actual, key) == getattr(expected, key)
    assert actual.response_ids == [41, 0]
    assert actual.response_mask == [1, 1]
    assert 'rlsd_expert_prefix_length' not in actual.extra_fields
    assert raw == [dict(role='user', content='question')]
    assert params == dict(temperature=.7, max_new_tokens=2)


def test_single_turn_prefix_is_token_aligned_and_full_response_reconstructed():
    owner = agent()
    params = dict(max_tokens=4, temperature=.7)
    output = run_agent(owner, params, raw_prompt=[dict(role='user', content='question')],
                       rlsd_expert_prefix_ids=[31, 32])
    call = owner.server_manager.generate.call_args.kwargs
    assert call['prompt_ids'] == [11, 12, 31, 32]
    assert call['sampling_params'] == dict(max_new_tokens=2, temperature=.7)
    assert output.prompt_ids == [11, 12]
    assert output.response_ids == [31, 32, 41, 0]
    assert output.response_mask == [1] * 4
    assert output.response_logprobs == [0., 0., -.1, -.2]
    assert output.extra_fields['rlsd_expert_prefix_length'] == 2
    assert params == dict(max_tokens=4, temperature=.7)


@pytest.mark.parametrize('prefix,max_model_len', [([31] * 6, 16), ([31, 32], 4)])
def test_single_turn_rejects_no_suffix_budget(prefix, max_model_len):
    owner = agent()
    owner.rollout_config.max_model_len = max_model_len
    with pytest.raises(ValueError):
        run_agent(owner, {}, raw_prompt=[dict(role='user', content='question')], rlsd_expert_prefix_ids=prefix)
    owner.server_manager.generate.assert_not_called()


@pytest.mark.parametrize('current', [state(1), state(.5, 0), state(.5)])
def test_real_actor_cpu_forwards_decay_metadata_and_masks(monkeypatch, current):
    from verl.utils.profiler import performance
    from verl.workers.actor import dp_actor

    monkeypatch.setattr(dp_actor, 'get_device_id', lambda: 'cpu')
    monkeypatch.setattr(performance, '_get_current_mem_info', lambda: ('0', '0', '0', '0'))
    module = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.constant_(module.weight, -2.)
    gradients = []
    module.weight.register_hook(lambda grad: gradients.append(grad.detach().clone()))
    cfg = config()
    mask = torch.tensor([[1., 1., 0.], [1., 1., 1.], [1., 0., 0.], [0., 0., 0.]])
    prefix = mask.clone() if current['expert_prefix_ratio'] == 1 else torch.tensor(
        [[1., 0., 0.], [1., 0., 0.], [1., 0., 0.], [0., 0., 0.]])
    tensors = dict(responses=torch.ones(4, 3, dtype=torch.long), response_mask=mask,
        expert_prefix_mask=prefix, student_rollout_mask=mask-prefix,
        input_ids=torch.ones(4, 5, dtype=torch.long), attention_mask=torch.ones(4, 5, dtype=torch.long),
        position_ids=torch.arange(5).expand(4, 5), old_log_probs=torch.full((4, 3), -2.),
        advantages=torch.tensor([[.4] * 3, [-.5] * 3, [0.] * 3, [0.] * 3]))
    guided = current['expert_prefix_ratio'] < 1 and current['rlsd_guidance_lambda'] > 0
    if guided:
        tensors['teacher_log_probs'] = torch.full((4, 3), -1.8)
    data = DataProto.from_dict(tensors=tensors, meta_info=dict(temperature=1., rlsd_decay_state=current))
    actor = SimpleNamespace(config=cfg, actor_module=module,
        actor_optimizer=torch.optim.SGD(module.parameters(), lr=0.), use_prefix_grouper=False,
        scaler=None, ulysses_sequence_parallel_size=1,
        _prepare_update_micro_batches=lambda mini, **kwargs: [mini[:1], mini[1:]],
        _forward_micro_batch=lambda batch, **kwargs: dict(
            log_probs=module.weight.view(1, 1).expand_as(batch['responses'])),
        _teacher_forward=Mock(side_effect=AssertionError('unexpected teacher forward')),
        _optimizer_step=lambda: torch.tensor(0.), _update_teacher_shadow=lambda **kwargs: None)
    original = core_algos.get_policy_loss_fn('rlsd_decay_sft')
    calls = []

    def capture(**kwargs):
        calls.append(kwargs)
        assert kwargs['decay_state'] == current
        torch.testing.assert_close(
            kwargs['expert_prefix_mask'] + kwargs['student_rollout_mask'], kwargs['response_mask'])
        if guided:
            torch.testing.assert_close(kwargs['teacher_log_probs'], torch.full_like(kwargs['log_prob'], -1.8))
        else:
            assert kwargs['teacher_log_probs'] is None
        return original(**kwargs)

    get_loss = dp_actor.get_policy_loss_fn
    monkeypatch.setattr(
        dp_actor, 'get_policy_loss_fn', lambda mode: capture if mode == 'rlsd_decay_sft' else get_loss(mode))
    metrics = dp_actor.DataParallelPPOActor.update_policy(actor, data)
    assert len(calls) == 2
    actor._teacher_forward.assert_not_called()
    assert np.isfinite(metrics['actor/pg_loss'])
    assert len(gradients) == 2
    assert all(torch.isfinite(grad).all() for grad in gradients)
    assert sum(grad.abs().sum() for grad in gradients) > 0


def test_trainer_get_gen_batch_preserves_decay_state_through_pure_sft_pipeline():
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    owner = trainer()
    current = state(1)
    batch = rollout_batch(current)
    batch.meta_info['unrelated_training_metadata'] = 'must not reach generation'
    gen_batch = RayPPOTrainer._get_gen_batch(owner, batch)
    assert gen_batch.meta_info == dict(rlsd_decay_state=current)
    assert batch.meta_info['rlsd_decay_state'] == current
    assert gen_batch.meta_info['rlsd_decay_state'] is not batch.meta_info['rlsd_decay_state']
    gen_batch = gen_batch.repeat(repeat_times=3, interleave=True)
    owner._compute_reward_colocate = Mock(side_effect=lambda full: DataProto.from_dict(
        tensors=dict(rm_scores=torch.zeros_like(full.batch['responses'], dtype=torch.float32))))
    output = decay.generate_rollout(owner, gen_batch)
    batch = batch.repeat(repeat_times=3, interleave=True).union(output)
    batch.batch['token_level_scores'] = batch.batch['rm_scores']
    assert decay.prepare_actor_batch(owner, batch) is None
    assert len(batch) == 6
    assert not batch.batch['student_rollout_mask'].any()
    assert batch.batch['expert_prefix_mask'].sum().item() == 24
    owner.async_rollout_manager.generate_sequences.assert_not_called()
    owner._compute_reward_colocate.assert_called_once()


def test_actor_consumes_agent_loop_object_prefix_lengths():
    batch = actor_batch(state(.5, 0))
    batch.non_tensor_batch['rlsd_expert_prefix_length'] = object_array([1, 2])
    assert decay.prepare_actor_batch(trainer(), batch) is None
    torch.testing.assert_close(batch.batch['expert_prefix_mask'].sum(-1), torch.tensor([1., 2.]))
    torch.testing.assert_close(batch.batch['student_rollout_mask'].sum(-1), torch.tensor([1., 1.]))


@pytest.mark.parametrize('lengths', [[None, 0], [-1, 0], [3, 0], [1.5, 0]])
def test_actor_rejects_invalid_agent_prefix_lengths(lengths):
    batch = actor_batch(state(.5, 0))
    batch.non_tensor_batch['rlsd_expert_prefix_length'] = object_array(lengths)
    with pytest.raises(ValueError):
        decay.prepare_actor_batch(trainer(), batch)
