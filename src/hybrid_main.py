"""LUFFY / HPT / GRPO-LUFFY entry point using RLCSD's verl rollout and dataset plumbing."""
import math

import torch

from src import self_distill_main as sd
from src.hybrid_algos import group_rows, joint_luffy_advantages
from verl.protocol import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer


def _pad_batch(batch, divisor):
    count = (-len(batch)) % divisor
    if count:
        tail = batch.select_idxs([i % len(batch) for i in range(count)])
        tail.batch["response_mask"].zero_()
        tail.batch["advantages"].zero_()
        if "hybrid_padding_mask" in tail.batch:
            tail.batch["hybrid_padding_mask"].fill_(True)
        batch = DataProto.concat([batch, tail])
    batch.meta_info["global_token_num"] = batch.batch["attention_mask"].sum(-1).tolist()
    return batch


def _expert_tokens(tokenizer, solution, response_width):
    if not solution.strip():
        raise ValueError("LUFFY/HPT/GRPO-LUFFY require extra_info.solution or an assistant target trace")
    ids = tokenizer.encode(solution, add_special_tokens=False)
    eos = tokenizer.eos_token_id
    if eos is not None and (not ids or ids[-1] != eos):
        ids.append(eos)
    if len(ids) > response_width:
        raise ValueError(
            f"Expert trace has {len(ids)} tokens, exceeding max_completion_length={response_width}; "
            "increase the response budget or filter this example rather than truncate the expert answer."
        )
    return ids


def _prepare_actor_update_batch(self, batch):
    method = sd._cfg_get(self, "loss_mode", "vanilla")
    if method not in {"luffy", "hpt", "grpo_luffy"}:
        return sd._prepare_actor_update_batch(self, batch)
    if self.config.algorithm.adv_estimator != "grpo":
        raise ValueError("LUFFY/HPT/GRPO-LUFFY require algorithm.adv_estimator=grpo")
    if self.config.algorithm.use_kl_in_reward:
        raise ValueError("LUFFY/HPT/GRPO-LUFFY require verifier rewards without reward KL")
    if self.config.actor_rollout_ref.actor.use_kl_loss:
        raise ValueError("LUFFY/HPT/GRPO-LUFFY require actor.use_kl_loss=False")
    if self.config.actor_rollout_ref.actor.kl_loss_coef != 0:
        raise ValueError("LUFFY/HPT/GRPO-LUFFY require kl_loss_coef=0")
    if "multi_modal_inputs" in batch.non_tensor_batch and any(batch.non_tensor_batch["multi_modal_inputs"]):
        raise ValueError("LUFFY/HPT/GRPO-LUFFY currently support text-only expert trajectories")

    uids = batch.non_tensor_batch["uid"]
    scores = batch.batch["token_level_scores"].sum(-1)
    threshold = float(sd._cfg_get(self, "hybrid_success_threshold", 0.5))
    gate = int(sd._cfg_get(self, "hpt_switch_gate", 0))
    if gate < 0:
        raise ValueError("hpt_switch_gate must be nonnegative")
    keep, expert_sources = [], []
    replaced_uids = set()
    groups = group_rows(uids)
    for rows in groups:
        successes = int((scores[rows] > threshold).sum().item())
        if method == "luffy":
            keep.extend(rows)
            expert_sources.append(rows[0])
        elif method == "grpo_luffy":
            if len(rows) < 2:
                raise ValueError("grpo_luffy requires at least two online trajectories per group")
            if successes == 0:
                # Replace one failed row, keeping the effective group size G.
                keep.extend(rows[1:])
                expert_sources.append(rows[0])
                replaced_uids.add(uids[rows[0]])
            else:
                keep.extend(rows)
        elif successes <= gate:
            expert_sources.append(rows[0])
        else:
            keep.extend(rows)

    keys = ["prompts", "responses", "input_ids", "attention_mask", "position_ids",
            "response_mask", "old_log_probs", "advantages"]
    if "rollout_is_weights" in batch.batch:
        keys.append("rollout_is_weights")
    online = batch.select(batch_keys=keys, non_tensor_batch_keys=["uid"]).select_idxs(keep)
    online.batch["expert_mask"] = torch.zeros(len(online), dtype=torch.bool, device=scores.device)
    parts = [online] if keep else []
    if expert_sources:
        expert = batch.select(batch_keys=keys, non_tensor_batch_keys=["uid"]).select_idxs(expert_sources)
        _, _, solutions = sd._extract_problems_answers_solutions(self, batch.select_idxs(expert_sources))
        width = expert.batch["responses"].shape[-1]
        prompt_width = expert.batch["prompts"].shape[-1]
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id
        expert.batch["responses"].fill_(pad)
        expert.batch["response_mask"].zero_()
        for row, solution in enumerate(solutions):
            ids = _expert_tokens(self.tokenizer, solution, width)
            expert.batch["responses"][row, :len(ids)] = torch.tensor(ids, device=scores.device)
            expert.batch["response_mask"][row, :len(ids)] = 1
        expert.batch["input_ids"] = torch.cat([expert.batch["prompts"], expert.batch["responses"]], -1)
        expert.batch["attention_mask"][:, prompt_width:] = expert.batch["response_mask"]
        expert.batch["position_ids"] = (expert.batch["attention_mask"].cumsum(-1) - 1).clamp_min(0)
        expert.batch["old_log_probs"].zero_()  # expert objective has no proximal-policy denominator
        expert.batch["advantages"].zero_()
        if "rollout_is_weights" in expert.batch:
            expert.batch["rollout_is_weights"].fill_(1)
        expert.batch["expert_mask"] = torch.ones(len(expert), dtype=torch.bool, device=scores.device)
        parts.append(expert)
    actor_batch = DataProto.concat(parts)
    actor_batch.meta_info = dict(batch.meta_info)
    if method in {"luffy", "grpo_luffy"}:
        mixed_scores = torch.cat([scores[keep], torch.ones(len(expert_sources), device=scores.device)])
        mixed_advantages = joint_luffy_advantages(
            mixed_scores, actor_batch.batch["response_mask"], actor_batch.non_tensor_batch["uid"],
            use_std=self.config.algorithm.get("norm_adv_by_std_in_grpo", method == "grpo_luffy"))
        if method == "grpo_luffy":
            replaced = torch.tensor(
                [uid in replaced_uids for uid in actor_batch.non_tensor_batch["uid"]],
                device=scores.device, dtype=torch.bool)
            # Preserve the original GRPO advantages for every unaffected query.
            actor_batch.batch["advantages"][replaced] = mixed_advantages[replaced]
        else:
            actor_batch.batch["advantages"] = mixed_advantages
    self._hybrid_step_metrics = {
        "hybrid/expert_rows": float(len(expert_sources)),
        "hybrid/online_rows": float(len(keep)),
        "hybrid/expert_group_fraction": len(expert_sources) / len(groups),
    }
    dp_size = sd._get_actor_dp_size(self)
    if sd._cfg_get(self, "hybrid_loss_normalization", "reference") == "reference":
        # Original trainer pads only for DP dispatch, then the actor removes
        # synthetic rows before mini-batching. Do not round up to a full update.
        actor_batch.batch["hybrid_padding_mask"] = torch.zeros(len(actor_batch), dtype=torch.bool)
        actor_batch = _pad_batch(actor_batch, dp_size)
        if dp_size > 1:
            from src.verl010_batching import get_seqlen_balanced_partitions
            lengths = actor_batch.batch["attention_mask"].sum(-1).tolist()
            partitions = get_seqlen_balanced_partitions(lengths, dp_size, equal_size=True)
            actor_batch.reorder(torch.tensor([idx for rows in partitions for idx in rows]))
        actor_batch.meta_info["global_token_num"] = actor_batch.batch["attention_mask"].sum(-1).tolist()
        return actor_batch
    divisor = math.lcm(dp_size,
                       self.config.actor_rollout_ref.actor.ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n)
    return _pad_batch(actor_batch, divisor)


def _judge_rationales(self):
    return getattr(self, "_hybrid_step_metrics", {})


def _apply_patches():
    sd._apply_patches()
    RayPPOTrainer._prepare_actor_update_batch = _prepare_actor_update_batch
    RayPPOTrainer._judge_rationales = _judge_rationales


from verl.trainer.main_ppo import TaskRunner


class HybridTaskRunner(TaskRunner):
    def run(self, config):
        from src.hybrid_main import _apply_patches
        _apply_patches()
        return super().run(config)


if __name__ == "__main__":
    import hydra
    import ray
    from verl.trainer.main_ppo import migrate_legacy_reward_impl, run_ppo
    from verl.utils.device import auto_set_device

    @hydra.main(config_path="../third_party/verl/verl/trainer/config", config_name="ppo_trainer", version_base=None)
    def main(config):
        auto_set_device(config)
        config = sd._ensure_legacy_worker_impl(migrate_legacy_reward_impl(config))
        run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(HybridTaskRunner))

    main()
