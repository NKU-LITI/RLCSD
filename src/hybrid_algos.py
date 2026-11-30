"""LUFFY and switch-HPT objectives, adapted from Unify-Post-Training.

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
        raise ValueError("LUFFY/HPT require one expert_mask value per trajectory")
    expert = expert_mask.bool()[:, None]
    ratio = (log_prob - old_log_prob).clamp(-20, 20).exp()
    online_loss = -advantages * ratio
    clipped = torch.zeros_like(response_mask, dtype=torch.bool)
    if not _sd_cfg(config, "hybrid_remove_clip", True):
        clip = config.clip_ratio
        clipped_loss = -advantages * ratio.clamp(1 - clip, 1 + clip)
        clipped = clipped_loss > online_loss
        online_loss = torch.maximum(online_loss, clipped_loss)
    if rollout_is_weights is not None:
        online_loss = online_loss * rollout_is_weights
    if method == "luffy":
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
    if not response_mask.any():
        return log_prob.sum() * 0.0, {"actor/expert_token_fraction": 0.0, "actor/pg_clipfrac": 0.0}
    normalization = _sd_cfg(config, "hybrid_loss_normalization", "framework")
    if normalization == "reference":
        # loss_remove_token_mean=True in both reference launchers.
        loss = (losses * response_mask).sum() / response_mask.shape[-1]
    elif normalization == "framework":
        loss = agg_loss(loss_mat=losses, loss_mask=response_mask,
                        loss_agg_mode=loss_agg_mode, **config.global_batch_info)
    else:
        raise ValueError("hybrid_loss_normalization must be reference or framework")
    active = response_mask.sum().clamp_min(1)
    metrics = {
        "actor/expert_token_fraction": ((response_mask * expert).sum() / active).detach().item(),
        "actor/pg_clipfrac": ((clipped * response_mask * ~expert).sum() / active).detach().item(),
    }
    return loss, metrics
