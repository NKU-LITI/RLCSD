# Task: Implement RLSD-Decay-SFT in RLCSD

当前工作目录为 RLCSD 仓库。我希望你基于仓库中现有的 RLSD 和 GRPO 实现，新增一种训练算法 `rlsd_decay_sft`，实现从 SFT 到 RLSD，再到 GRPO 的连续过渡。

## 1. 实现原则

首先完整阅读当前仓库中 RLSD 和 GRPO 的训练流程，包括：

- Dataset preprocessing
- Rollout generation
- Privileged information construction
- Student/Teacher log probability computation
- Reward and advantage computation
- Actor loss computation
- Training configuration and launch scripts

优先检查 `src/self_distill_main.py`、`src/losses.py`、`src/opsd_format.py`、`third_party/verl` 下的 trainer 和 actor 相关代码，以及现有 RLSD 配置文件。

不要修改已有 RLSD、GRPO、OPSD、RLCSD 的默认训练行为。新增独立的 method、配置文件及启动脚本，尽可能复用现有实现。

## 2. Algorithm Overview

对于每个训练样本，假设：

- `x`：原始问题。
- `r`：数据集中完整的正确专家推理轨迹（GT CoT）。
- `rho`：当前训练 step 对应的专家前缀保留比例。
- `lambda`：当前 RLSD privileged guidance 的权重。

整个训练过程包含两个独立的 decay schedules：

1. Expert Prefix Decay：逐步减少 Student rollout 时直接获得的专家轨迹前缀。
2. RLSD Guidance Decay：逐步减少 Teacher 对 Token-Level Advantage 的调制权重。

最终实现：

SFT → SFT + RLSD → RLSD → GRPO

## 3. Expert Prefix Construction and Rollout

在当前训练 step，根据专家前缀比例 `rho` 计算：

```python
prefix_len = int(rho * len(expert_response_ids))
expert_prefix_ids = expert_response_ids[:prefix_len]
```

必须基于 tokenizer 编码后的 token 数量进行截断，而不是字符串字符数。

Student 的 rollout 输入为：

```python
student_input = question_prompt + expert_prefix_ids
```

Student 在专家轨迹前缀的基础上进行续写，生成 `student_response_ids`。

完整的训练 response 为：

```python
full_response_ids = expert_prefix_ids + student_response_ids
```

同一个问题的所有 group rollouts 必须使用完全相同的专家前缀。

正确处理 chat template、thinking token、EOS token、position IDs、attention mask 以及最大上下文长度。避免因重新 tokenize 导致 prefix 和 response 的 token 对齐错误。

当 `rho == 1` 时，直接执行纯 SFT，不需要 rollout 或 RLSD Teacher forward。

当 `rho == 0` 时，Student 必须完全基于原始问题进行自主生成。

## 4. Reward and Advantage

对于 Student 的每条 rollout，将专家前缀和自主生成部分拼接成完整的 response，再使用原有 verifier 计算 reward。

基于同一问题的 group rewards，使用仓库已有的 GRPO advantage computation，不修改原有 reward normalization 逻辑。

不要对专家前缀计算 policy gradient。

## 5. Token-Level RLSD

仅对 Student 自主生成的 suffix 计算 RLSD。

Student 的条件输入为：

```text
Question + Expert Prefix + Student Generated History
```

Teacher 的条件输入为：

```text
Question + Full Expert Solution as Privileged Context
+ Expert Prefix + Student Generated History
```

Teacher 使用现有 RLSD 的 privileged context template 和 teacher update mechanism。

复用当前仓库 RLSD 的 sampled-token log probability gap、direction-aware weight、clipping 和 GRPO policy loss 实现。

目标形式为：

```python
delta = (teacher_log_probs - student_log_probs).detach()

weight = torch.exp(torch.sign(advantages) * delta)
weight = torch.clamp(weight, 1 - eps_w, 1 + eps_w)

token_advantages = advantages * (
    1.0 + lambda_rlsd * (weight - 1.0)
)
```

以上为目标算法的示意表达，应先核对当前仓库的 RLSD 实现，并复用其已有的数值稳定性处理、student probability source 和 PPO ratio 逻辑。

保证 privileged weights 不参与反向传播，且不会改变原始 advantage 的正负方向。

当 `lambda_rlsd == 0` 时，跳过 Teacher forward，RLSD loss 必须严格退化为当前仓库已有的 GRPO loss。

## 6. SFT Loss on Expert Prefix

对专家前缀计算标准 token-level negative log-likelihood：

```python
sft_loss = masked_mean(
    -actor_log_probs,
    expert_prefix_mask,
)
```

注意：专家前缀虽然是 rollout 阶段的输入，但是在 actor training 阶段必须参与 SFT loss computation。

需要显式构建两个互斥的 token masks：

```python
expert_prefix_mask
student_rollout_mask
```

其中：

- Expert prefix tokens：只计算 SFT Loss。
- Student generated tokens：只计算 RLSD/GRPO Loss。
- Question prompt 和 padding tokens：不计算上述两个 Loss。

两个分支分别进行有效 token normalization，避免因专家前缀长度变化而产生不受控的 loss scale 变化。

同一个问题的专家前缀可能因为 group rollout 被重复 G 次，需要确保 SFT 分支不会因此获得额外 G 倍的样本权重。

当某个 mask 为空时，对应 loss 安全返回 0，避免 division by zero 或 NaN。

## 7. Joint Training Objective

```python
total_loss = (
    sft_coef * sft_loss
    + rl_coef * rlsd_loss
)
```

默认设置：

```python
sft_coef = rho
rl_coef = 1.0 - rho
```

允许通过配置独立控制两个 loss coefficients，方便后续进行消融实验。

对于 all-wrong 或 all-correct groups，不要因为 GRPO advantage 为 0 而错误地跳过有效的 SFT loss。

## 8. Decay Schedules

使用当前 global training step 计算 decay schedules，并保证 checkpoint resume 后能够正确恢复。

建议新增以下配置参数，具体命名遵循当前项目的配置规范：

```yaml
method: rlsd_decay_sft

expert_prefix_start_ratio: 1.0
expert_prefix_end_ratio: 0.0
expert_prefix_decay_start_ratio: 0.0
expert_prefix_decay_end_ratio: 0.4
expert_prefix_decay_type: linear

rlsd_guidance_start: 0.5
rlsd_guidance_end: 0.0
rlsd_guidance_decay_start_ratio: 0.6
rlsd_guidance_decay_end_ratio: 0.8
rlsd_guidance_decay_type: linear

sft_coef_schedule: prefix_ratio
rl_coef_schedule: inverse_prefix_ratio
```

这里的训练进度比例均相对于 total training steps，而不是 epoch 或 PPO mini-batch index。

两个 schedules 必须能够独立配置。

## 9. Training Metrics

新增以下训练指标，集成至当前 TensorBoard/W&B 日志系统：

```text
decay/expert_prefix_ratio
decay/expert_prefix_length_mean
decay/rlsd_guidance_lambda
decay/sft_coef
decay/rl_coef

actor/sft_loss
actor/rlsd_loss
actor/total_loss
actor/privileged_gap_mean
actor/privileged_weight_mean
actor/privileged_weight_clip_fraction

response/expert_prefix_length
response/student_generated_length
response/full_response_length

train/all_wrong_group_ratio
train/all_correct_group_ratio
```

验证和测试阶段一律只使用原始问题，不提供 expert prefix 或任何 privileged information，避免 evaluation leakage。

## 10. Correctness Tests

至少实现以下边界条件和测试：

1. `rho=1`：退化为标准 SFT。
2. `rho=0, lambda>0`：退化为原始 RLSD。
3. `rho=0, lambda=0`：退化为原始 GRPO。
4. Expert prefix tokens 不参与 policy gradient。
5. Student generated tokens 不参与 SFT loss。
6. Teacher forward 不产生梯度。
7. RLSD 不改变 advantage 的正负方向。
8. 全错组中仍能正确计算有效的 SFT loss。
9. 空 mask、padding、EOS 和长度截断不会导致 NaN。
10. Checkpoint resume 后 decay schedule 不会被重置。
11. 新增方法不会影响任何已有 baseline 的行为。

在相同输入、teacher log probabilities、old log probabilities、advantages 和 mask 下，对退化条件进行数值一致性测试，而不仅仅检查代码能否运行。

## 11. Deliverables

完成以下工作：

- 实现 `rlsd_decay_sft` 完整训练流程。
- 注册新的训练 method 和 actor loss。
- 新增对应 YAML 配置。
- 基于现有 RLSD 脚本新增训练启动脚本。
- 添加必要的 correctness tests。
- 编写 README，说明算法公式、数据流、配置参数和启动方式。

先检查当前仓库的真实实现，梳理具体修改计划，再直接完成代码修改，不要只提供伪代码或实现建议。

完成后说明修改了哪些文件、每个文件负责什么功能、如何启动训练，以及目前是否还存在未解决的问题。

不要直接启动大规模 GPU 训练。优先执行静态检查、单元测试和轻量级 smoke tests。