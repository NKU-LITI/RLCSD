"""Regression checks for loss decomposition and real-rollout statistics."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.hybrid_algos import hybrid_policy_loss
from verl.protocol import DataProto
from verl.trainer.ppo.metric_utils import compute_on_policy_rollout_metrics


LOSS_KEYS = ('actor/grpo_loss', 'actor/sft_loss', 'actor/luffy_loss')


def config(method, normalization):
    return OmegaConf.create(dict(
        policy_loss=dict(loss_mode=method, hybrid_loss_normalization=normalization,
                         hpt_sft_coef=2.5),
        clip_ratio=.2, clip_ratio_low=.1, clip_ratio_high=.3,
        global_batch_info={}, use_kl_loss=False, ppo_mini_batch_size=4,
        ppo_epochs=1, use_dynamic_bsz=True, entropy_coeff=0.,
        ppo_micro_batch_size_per_gpu=4, ppo_max_token_len_per_gpu=8,
        calculate_entropy=False, loss_agg_mode='token-mean', use_rollout_log_probs=True))


@pytest.mark.parametrize('method', ['hpt', 'luffy', 'grpo_luffy'])
@pytest.mark.parametrize('aggregation', ['reference', 'token-mean', 'seq-mean-token-mean', 'seq-mean-token-sum-norm'])
def test_loss_components_share_total_normalization(method, aggregation):
    cfg = config(method, 'reference' if aggregation == 'reference' else 'framework')
    lp = torch.tensor([[-2., -1., -3.], [-1., -2., -3.], [-2., -4., -1.]], requires_grad=True)
    old = torch.full_like(lp, -2.)
    adv = torch.tensor([[.4, -.4, .4], [.5, .5, .5], [0., 0., 0.]])
    mask = torch.tensor([[1., 1., 0.], [1., 1., 1.], [0., 0., 0.]])
    loss, metrics = hybrid_policy_loss(old, lp, adv, mask, torch.tensor([False, True, True]),
        method, cfg, loss_agg_mode='token-mean' if aggregation == 'reference' else aggregation)
    assert sum(metrics[key] for key in LOSS_KEYS) == pytest.approx(loss.item(), abs=1e-6)
    unused = 'actor/luffy_loss' if method == 'hpt' else 'actor/sft_loss'
    assert metrics[unused] == 0.
    if method == 'hpt':
        # Weighted SFT contribution uses the mixed denominator, not expert-only NLL.
        if aggregation == 'reference':
            assert metrics['actor/sft_loss'] == pytest.approx(2.5 * 6 / 3)
        elif aggregation == 'token-mean':
            assert metrics['actor/sft_loss'] == pytest.approx(2.5 * 6 / 5)
    loss.backward()
    assert torch.isfinite(lp.grad).all()
    assert not lp.grad[2].any()  # padded expert has no contribution


@pytest.mark.parametrize('method', ['hpt', 'luffy', 'grpo_luffy'])
@pytest.mark.parametrize('expert', [True, False])
def test_absent_loss_branch_is_zero(method, expert):
    lp = torch.full((2, 3), -2., requires_grad=True)
    mask = torch.ones_like(lp)
    _, metrics = hybrid_policy_loss(lp.detach(), lp, mask, mask,
        torch.full((2,), expert), method, config(method, 'framework'))
    if expert:
        assert metrics['actor/grpo_loss'] == 0.
    else:
        assert metrics['actor/sft_loss'] == metrics['actor/luffy_loss'] == 0.
    _, empty = hybrid_policy_loss(lp.detach(), lp, mask, torch.zeros_like(mask),
        torch.full((2,), expert), method, config(method, 'framework'))
    assert all(empty[key] == 0. for key in LOSS_KEYS)


@pytest.mark.parametrize('method', ['hpt', 'luffy', 'grpo_luffy'])
@pytest.mark.parametrize('normalization', ['reference', 'framework'])
def test_actor_accumulates_components_like_pg_loss(monkeypatch, method, normalization):
    """Exercise the real worker loop with unequal micro-batches on CPU."""
    from verl.workers.actor import dp_actor
    from verl.utils.profiler import performance

    monkeypatch.setattr(dp_actor, 'get_device_id', lambda: 'cpu')
    monkeypatch.setattr(performance, '_get_current_mem_info', lambda: ('0', '0', '0', '0'))
    module = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.constant_(module.weight, -2.)
    optimizer = torch.optim.SGD(module.parameters(), lr=0.)
    cfg = config(method, normalization)
    actor = SimpleNamespace(config=cfg, actor_module=module, actor_optimizer=optimizer,
        use_prefix_grouper=False, scaler=None, ulysses_sequence_parallel_size=1,
        _prepare_update_micro_batches=lambda mini, **kwargs: [mini[:1], mini[1:]],
        _forward_micro_batch=lambda inputs, **kwargs: {
            'log_probs': module.weight.view(1, 1).expand_as(inputs['responses'])},
        _optimizer_step=lambda: torch.tensor(0.), _update_teacher_shadow=lambda **kwargs: None)
    mask = torch.tensor([[1., 1., 0.], [1., 1., 1.], [1., 0., 0.], [0., 0., 0.]])
    data = DataProto.from_dict(tensors=dict(
        responses=torch.ones((4, 3), dtype=torch.long), response_mask=mask,
        input_ids=torch.ones((4, 5), dtype=torch.long),
        attention_mask=torch.ones((4, 5), dtype=torch.long),
        position_ids=torch.arange(5).expand(4, 5), old_log_probs=torch.full((4, 3), -2.),
        advantages=torch.tensor([[.4]*3, [.5]*3, [-.3]*3, [0.]*3]),
        expert_mask=torch.tensor([False, True, False, True])), meta_info={'temperature': 1.})
    metrics = dp_actor.DataParallelPPOActor.update_policy(actor, data)
    expected = {key: 0. for key in LOSS_KEYS}
    if normalization == 'reference':
        from src.verl010_batching import prepare_reference_microbatches
        pieces = prepare_reference_microbatches(data, cfg.ppo_max_token_len_per_gpu)
    else:
        pieces = [data[:1], data[1:]]
    for piece in pieces:
        tensors = piece.batch
        _, components = hybrid_policy_loss(tensors['old_log_probs'],
            torch.full_like(tensors['old_log_probs'], -2.), tensors['advantages'],
            tensors['response_mask'], tensors['expert_mask'], method, cfg)
        for key in LOSS_KEYS:
            expected[key] += components[key] * (1. if normalization == 'reference' else len(piece)/4)
    for key in LOSS_KEYS:
        assert metrics[key] == pytest.approx(expected[key])
    assert sum(metrics[key] for key in LOSS_KEYS) == pytest.approx(metrics['actor/pg_loss'], abs=1e-6)


def test_raw_rollout_rewards_and_group_counts():
    # Groups are interleaved and have different sizes; reward is per response.
    scores = torch.tensor([[0., 1.], [0., 0.], [1., 0.], [0., 1.], [0., 0.], [0., 0.], [0., 0.]])
    uids = np.array(['correct', 'wrong', 'mixed', 'correct', 'mixed', 'wrong', 'mixed'], dtype=object)
    metrics = compute_on_policy_rollout_metrics(scores, uids)
    assert metrics['rollout/on_policy_reward/mean'] == pytest.approx(3/7)
    assert metrics['rollout/on_policy_reward/min'] == 0.
    assert metrics['rollout/on_policy_reward/max'] == 1.
    assert metrics['rollout/on_policy_success_rate'] == pytest.approx(3/7)
    assert metrics['rollout/on_policy_sample_count'] == 7.
    assert metrics['rollout/on_policy_group_count'] == 3.
    for name in ('all_correct', 'all_wrong', 'mixed'):
        assert metrics[f'rollout/{name}_group_count'] == 1.
    # Snapshot is immutable when later steps introduce synthetic expert rewards.
    scores.fill_(1.)
    assert metrics['rollout/on_policy_reward/mean'] == pytest.approx(3/7)


def test_group_success_threshold_and_empty_rollouts():
    metrics = compute_on_policy_rollout_metrics(torch.tensor([[.5], [.6], [-1.], [1.]]), ['a','a','b','b'])
    assert metrics['rollout/mixed_group_count'] == 2.
    assert metrics['rollout/on_policy_reward/mean'] == pytest.approx(.275)
    metrics = compute_on_policy_rollout_metrics(torch.tensor([[.5], [.6], [-1.], [1.]]), ['a','a','b','b'], .4)
    assert metrics['rollout/all_correct_group_count'] == 1.
    empty = compute_on_policy_rollout_metrics(torch.zeros(0, 3), [])
    assert all(value == 0. for value in empty.values())
