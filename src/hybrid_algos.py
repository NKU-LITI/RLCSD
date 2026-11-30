"""LUFFY, switch-HPT and GRPO-LUFFY objectives, adapted from Unify-Post-Training.

The expert behavior probability in LUFFY is one (a deterministic dataset
trajectory). Its surrogate is p/(p+mu), differentiated through both terms.
"""
from collections import defaultdict

import torch


def group_rows(uids):
    groups = defaultdict(list)
    for i, uid in enumerate(uids):
        groups[uid].append(i)
    return list(groups.values())


@torch.no_grad()
def joint_luffy_advantages(scores, mask, uids, use_std=False):
    """Center rewards jointly over online and expert rows, before padding."""
    result = torch.zeros_like(mask, dtype=scores.dtype)
    for rows in group_rows(uids):
        rewards = scores[rows]
        centered = rewards - rewards.mean()
        if use_std and len(rows) > 1:
            centered = centered / (rewards.std() + 1e-6)
        result[rows] = centered[:, None] * mask[rows]
    return result


def hybrid_policy_loss(old_log_prob, log_prob, advantages, response_mask,
                       expert_mask, method, config, loss_agg_mode="token-mean",
                       rollout_is_weights=None, **kwargs):
    from verl.trainer.ppo.core_algos import _sd_cfg, agg_loss

    if expert_mask is None or expert_mask.shape != log_prob.shape[:1]:
        raise ValueError("LUFFY/HPT/GRPO-LUFFY require one expert_mask value per trajectory")
    expert = expert_mask.bool()[:, None]
    normalization = _sd_cfg(config, "hybrid_loss_normalization", "reference")
    log_ratio = log_prob - old_log_prob
    ratio = (log_ratio if normalization == "reference" else log_ratio.clamp(-20, 20)).exp()
    online_loss = -advantages * ratio
    clipped = torch.zeros_like(response_mask, dtype=torch.bool)
    if method == "grpo_luffy" and normalization != "reference":
        # Keep verl's vanilla GRPO/PPO objective on online trajectories,
        # including asymmetric and dual clipping.
        low = config.clip_ratio_low if config.clip_ratio_low is not None else config.clip_ratio
        high = config.clip_ratio_high if config.clip_ratio_high is not None else config.clip_ratio
        dual_clip = config.get("clip_ratio_c", 3.0)
        if dual_clip <= 1:
            raise ValueError("clip_ratio_c must be greater than 1")
        clipped_loss = -advantages * ratio.clamp(1 - low, 1 + high)
        clipped = clipped_loss > online_loss
        clipped_online = torch.maximum(online_loss, clipped_loss)
        online_loss = torch.where(
            advantages < 0, torch.minimum(-advantages * dual_clip, clipped_online), clipped_online)
    elif not _sd_cfg(config, "hybrid_remove_clip", True):
        clip = config.clip_ratio
        clipped_loss = -advantages * ratio.clamp(1 - clip, 1 + clip)
        clipped = clipped_loss > online_loss
        online_loss = torch.maximum(online_loss, clipped_loss)
    if rollout_is_weights is not None:
        online_loss = online_loss * rollout_is_weights
    if method in {"luffy", "grpo_luffy"}:
        mu = float(_sd_cfg(config, "luffy_mu", 0.1))
        if mu <= 0:
            raise ValueError("luffy_mu must be positive")
        # sigmoid(log p - log mu) is stable even for very unlikely tokens.
        expert_loss = -advantages * torch.sigmoid(log_prob - log_prob.new_tensor(mu).log())
    elif method == "hpt":
        expert_loss = -log_prob * float(_sd_cfg(config, "hpt_sft_coef", 1.0))
    else:
        raise ValueError(f"Unknown hybrid method: {method}")
    losses = torch.where(expert, expert_loss, online_loss)
    component_metrics = {"actor/grpo_loss": 0.0, "actor/sft_loss": 0.0, "actor/luffy_loss": 0.0}
    if not response_mask.any():
        return log_prob.sum() * 0.0, {
            **component_metrics, "actor/expert_token_fraction": 0.0, "actor/pg_clipfrac": 0.0}
    def aggregate(values):
        # Use the full mixed mask for both branches, so their contributions
        # add up to the training objective even for sequence-based reductions.
        if normalization == "reference":
            return (values * response_mask).sum() / response_mask.shape[-1]
        if normalization == "framework":
            return agg_loss(loss_mat=values, loss_mask=response_mask,
                            loss_agg_mode=loss_agg_mode, **config.global_batch_info)
        raise ValueError("hybrid_loss_normalization must be reference or framework")

    if normalization == "reference":
        # verl 0.1: RL is a token sum / response width. HPT's separate
        # SFT branch is a mean over expert tokens, never a mixed-batch sum.
        online_component = (online_loss * response_mask * ~expert).sum() / response_mask.shape[-1]
        if method == "hpt":
            expert_tokens = response_mask * expert
            expert_component = (-log_prob * expert_tokens).sum() / expert_tokens.sum().clamp_min(1)
            expert_component = expert_component * float(_sd_cfg(config, "hpt_sft_coef", 1.0))
        else:
            expert_component = (expert_loss * response_mask * expert).sum() / response_mask.shape[-1]
        loss = online_component + expert_component
    else:
        loss = aggregate(losses)
        online_component = aggregate(torch.where(expert, 0.0, online_loss))
        expert_component = aggregate(torch.where(expert, expert_loss, 0.0))
    component_metrics["actor/grpo_loss"] = online_component.detach().item()
    expert_key = "actor/sft_loss" if method == "hpt" else "actor/luffy_loss"
    component_metrics[expert_key] = expert_component.detach().item()
    active = response_mask.sum().clamp_min(1)
    metrics = {
        **component_metrics,
        "actor/expert_token_fraction": ((response_mask * expert).sum() / active).detach().item(),
        "actor/pg_clipfrac": ((clipped * response_mask * ~expert).sum() / active).detach().item(),
    }
    return loss, metrics
