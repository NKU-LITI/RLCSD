import math

import numpy as np
import torch

from verl.protocol import DataProto
from verl.trainer.ppo.metric_utils import compute_on_policy_rollout_metrics
from verl.utils.chat_template import apply_chat_template
from verl.utils.tokenizer import normalize_token_ids


def _decay(config, progress, prefix, start, end, decay_start, decay_end):
    start = float(config.get(f"{prefix}_start", start))
    end = float(config.get(f"{prefix}_end", end))
    left = float(config.get(f"{prefix}_decay_start_ratio", decay_start))
    right = float(config.get(f"{prefix}_decay_end_ratio", decay_end))
    kind = config.get(f"{prefix}_decay_type", "linear")
    if not all(math.isfinite(value) for value in (start, end, left, right)):
        raise ValueError("decay 参数必须为有限数")
    if not 0 <= start <= 1 or not 0 <= end <= 1 or not 0 <= left <= right <= 1:
        raise ValueError("decay 数值必须在 [0, 1]，且 start_ratio <= end_ratio")
    if kind not in {"linear", "cosine", "constant"}:
        raise ValueError(f"不支持的 decay_type: {kind}")
    if kind == "constant" or progress <= left:
        return start
    if progress >= right:
        return end
    fraction = (progress - left) / (right - left)
    if kind == "cosine":
        fraction = (1 - math.cos(math.pi * fraction)) / 2
    return start + (end - start) * fraction


def decay_state(config, global_steps, total_steps):
    if int(total_steps) <= 0:
        raise ValueError("total_training_steps 必须为正数")
    progress = min(max((int(global_steps) - 1) / max(int(total_steps) - 1, 1), 0.0), 1.0)
    prefix_config = dict(config)
    prefix_config["expert_prefix_start"] = config.get("expert_prefix_start_ratio", 1.0)
    prefix_config["expert_prefix_end"] = config.get("expert_prefix_end_ratio", 0.0)
    rho = _decay(prefix_config, progress, "expert_prefix", 1.0, 0.0, 0.0, 0.4)
    guidance = _decay(config, progress, "rlsd_guidance", 0.5, 0.0, 0.6, 0.8)
    coefficients = {}
    for name, expected, default in (("sft", "prefix_ratio", rho), ("rl", "inverse_prefix_ratio", 1 - rho)):
        schedule = config.get(f"{name}_coef_schedule", expected)
        if schedule == expected:
            value = default
        elif schedule == "constant":
            value = float(config.get(f"{name}_coef", 1.0))
        else:
            raise ValueError(f"不支持的 {name}_coef_schedule: {schedule}")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name}_coef 必须是非负有限数")
        coefficients[f"{name}_coef"] = value
    return dict(expert_prefix_ratio=rho, rlsd_guidance_lambda=guidance, **coefficients)


def expert_tokens(tokenizer, solution, response_width):
    if not solution.strip():
        raise ValueError("rlsd_decay_sft 要求每个样本包含完整 GT solution")
    ids = list(tokenizer.encode(solution, add_special_tokens=False))
    eos = tokenizer.eos_token_id
    if eos is not None:
        if eos in ids:
            ids = ids[:ids.index(eos) + 1]
        else:
            ids.append(eos)
    if not ids or len(ids) > response_width:
        raise ValueError("专家轨迹为空或超过 response budget，请过滤数据或增加 max_completion_length")
    return ids


def prepare_rollout(self, batch):
    from src import self_distill_main as sd

    if sd._cfg_get(self, "loss_mode", "vanilla") != "rlsd_decay_sft":
        return
    actor = self.config.actor_rollout_ref.actor
    rollout = self.config.actor_rollout_ref.rollout
    if self.config.algorithm.adv_estimator != "grpo" or self.config.algorithm.use_kl_in_reward:
        raise ValueError("rlsd_decay_sft 要求 GRPO advantage 和无 reward KL 的 verifier rewards")
    if actor.use_kl_loss or float(actor.get("entropy_coeff", 0)) != 0:
        raise ValueError("rlsd_decay_sft 要求 use_kl_loss=False、entropy_coeff=0")
    correction = self.config.algorithm.get("rollout_correction", None)
    if correction and any(correction.get(key) for key in ("bypass_mode", "rollout_is", "rollout_rs")):
        raise ValueError("rlsd_decay_sft 不支持 rollout_correction，请使用重算的 old_log_probs")
    if rollout.get("agent", {}).get("default_agent_loop", "single_turn_agent") != "single_turn_agent":
        raise ValueError("rlsd_decay_sft 仅支持 single_turn_agent")
    if sd._custom_cfg_get(self, "privileged_text_source", "gt_cot") != "gt_cot":
        raise ValueError("rlsd_decay_sft 要求 privileged_text_source=gt_cot")
    if sd._custom_cfg_get(self, "privileged_text_mode", "solution_answer") != "solution_answer":
        raise ValueError("rlsd_decay_sft 要求 privileged_text_mode=solution_answer")
    state = decay_state(actor.policy_loss, self.global_steps, self.total_training_steps)
    batch.meta_info["rlsd_decay_state"] = state
    _, _, solutions = sd._extract_problems_answers_solutions(self, batch)
    prefixes = np.empty(len(batch), dtype=object)
    for row, solution in enumerate(solutions):
        ids = expert_tokens(self.tokenizer, solution, int(self.config.data.max_response_length))
        prefixes[row] = ids[:int(state["expert_prefix_ratio"] * len(ids))]
    batch.non_tensor_batch["rlsd_expert_prefix_ids"] = prefixes
    self._aligned_teacher_rollout_details = None


def _sft_rollout(self, gen_batch):
    prompt_width = int(self.config.data.max_prompt_length)
    response_width = int(self.config.data.max_response_length)
    pad_id = self.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = self.tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("tokenizer 必须提供 pad_token_id 或 eos_token_id")
    prompts = torch.full((len(gen_batch), prompt_width), pad_id, dtype=torch.long)
    responses = torch.full((len(gen_batch), response_width), pad_id, dtype=torch.long)
    attention = torch.zeros((len(gen_batch), prompt_width + response_width), dtype=torch.long)
    response_mask = torch.zeros_like(responses)
    lengths = []
    for row, (messages, prefix) in enumerate(zip(
        gen_batch.non_tensor_batch["raw_prompt"], gen_batch.non_tensor_batch["rlsd_expert_prefix_ids"], strict=True
    )):
        if any(not isinstance(message.get("content", ""), str) for message in messages):
            raise ValueError("rlsd_decay_sft 仅支持文本样本")
        ids = normalize_token_ids(apply_chat_template(
            self.tokenizer, list(messages), add_generation_prompt=True, tokenize=True,
            **dict(self.config.data.get("apply_chat_template_kwargs", {}))))
        if not ids or len(ids) > prompt_width:
            raise ValueError("原始问题超过 prompt budget 或为空")
        max_model_len = self.config.actor_rollout_ref.rollout.get("max_model_len", None)
        if max_model_len is not None and len(ids) + len(prefix) > int(max_model_len):
            raise ValueError("问题与专家轨迹超过 max_model_len")
        prompts[row, -len(ids):] = torch.tensor(ids)
        responses[row, :len(prefix)] = torch.tensor(prefix)
        attention[row, prompt_width - len(ids):prompt_width + len(prefix)] = 1
        response_mask[row, :len(prefix)] = 1
        lengths.append(len(prefix))
    output = DataProto.from_dict(tensors=dict(
        prompts=prompts, responses=responses, input_ids=torch.cat([prompts, responses], dim=-1),
        attention_mask=attention, position_ids=(attention.cumsum(-1) - 1).clamp_min(0),
        response_mask=response_mask), non_tensors=dict(
            multi_modal_inputs=np.asarray([{} for _ in lengths], dtype=object),
            rlsd_expert_prefix_length=np.asarray(lengths, dtype=np.int64)), meta_info={"timing": {}})
    reward_batch = DataProto.from_dict(
        tensors=dict(output.batch), non_tensors=dict(gen_batch.non_tensor_batch), meta_info=dict(gen_batch.meta_info))
    reward_batch.non_tensor_batch.update(output.non_tensor_batch)
    output.union(self._compute_reward_colocate(reward_batch))
    return output


def generate_rollout(self, gen_batch):
    state = gen_batch.meta_info.get("rlsd_decay_state")
    if state is None:
        return self.async_rollout_manager.generate_sequences(gen_batch)
    if state["expert_prefix_ratio"] == 1:
        output = _sft_rollout(self, gen_batch)
    else:
        output = self.async_rollout_manager.generate_sequences(gen_batch)
    output.meta_info["rlsd_decay_state"] = state
    if "rollout_log_probs" in output.batch:
        output.batch.pop("rollout_log_probs")
    return output


def prepare_actor_batch(self, batch):
    mask = batch.batch["response_mask"]
    raw_lengths = np.asarray(batch.non_tensor_batch["rlsd_expert_prefix_length"])
    if raw_lengths.shape != (len(batch),) or any(value is None for value in raw_lengths):
        raise ValueError("每条 rollout 必须提供有效的专家前缀长度")
    lengths_np = np.asarray(raw_lengths, dtype=np.int64)
    if not np.array_equal(raw_lengths, lengths_np):
        raise ValueError("专家前缀长度必须为整数")
    lengths = torch.as_tensor(lengths_np, device=mask.device)
    if ((lengths < 0) | (lengths > mask.sum(-1))).any():
        raise ValueError("专家前缀长度必须位于有效 response 长度范围内")
    positions = torch.arange(mask.shape[-1], device=mask.device).unsqueeze(0)
    prefix_mask = (positions < lengths.unsqueeze(-1)).to(mask.dtype) * mask
    suffix_mask = (positions >= lengths.unsqueeze(-1)).to(mask.dtype) * mask
    batch.batch["expert_prefix_mask"] = prefix_mask
    batch.batch["student_rollout_mask"] = suffix_mask
    state = batch.meta_info["rlsd_decay_state"]
    metrics = {f"decay/{key}": float(value) for key, value in state.items()}
    metrics["decay/expert_prefix_length_mean"] = lengths.float().mean().item()
    for name, values in (("expert_prefix", prefix_mask), ("student_generated", suffix_mask), ("full_response", mask)):
        metrics[f"response/{name}_length"] = values.sum(-1).float().mean().item()
    groups = compute_on_policy_rollout_metrics(batch.batch["token_level_scores"], batch.non_tensor_batch["uid"])
    count = max(groups["rollout/on_policy_group_count"], 1)
    for kind in ("all_wrong", "all_correct"):
        metrics[f"train/{kind}_group_ratio"] = groups[f"rollout/{kind}_group_count"] / count
    self._decay_step_metrics = metrics
    if state["expert_prefix_ratio"] == 1 or state["rlsd_guidance_lambda"] == 0 or state["rl_coef"] == 0:
        return None
    from src import self_distill_main as sd

    problems, answers, solutions = sd._extract_problems_answers_solutions(self, batch)
    context = sd._build_teacher_context_payloads(self, problems, answers, solutions)
    self._aligned_teacher_rollout_details = context
    return sd._build_teacher_batch_from_prompts(
        self, context["teacher_prompts"], batch.batch["responses"], response_mask=mask, preserve_prompt=True)
