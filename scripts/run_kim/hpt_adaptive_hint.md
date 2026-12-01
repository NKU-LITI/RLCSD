# 实现新算法：HPT-Adaptive-Hint

请阅读当前工作目录中 HPT 算法的完整实现，包括训练流程、rollout、reward calculation、全错组识别、专家轨迹注入、SFT loss 计算以及训练启动脚本。

我希望在现有 HPT 的基础上实现一种新的算法 `hpt_adaptive_hint`。请直接完成代码实现，而不只是提供实现方案。

保留原有 HPT、GRPO 及其他算法的实现，尽可能复用现有代码和基础设施，不进行不必要的重构。

## 1. 算法动机

原有 HPT 对于全错组直接使用完整的专家轨迹进行 SFT 监督训练。但是，完整的专家轨迹可能与当前 student 的推理分布存在较大的差异，且不同问题所需要的专家知识量也不同。

我希望针对全错组，分别提供不同长度的 expert prefix，引导当前 student 重新进行 rollout，从中选择能够使 student 正确解题的最短 expert prefix 对应的完整混合轨迹，并使用该混合轨迹进行 SFT 监督训练。

核心思想是：

- 尽可能减少专家知识的注入量。
- 尽可能保留 student 自身的推理分布。
- 根据 student 当前的能力，自适应地决定不同样本所需要的专家监督程度。
- 避免直接向 student 暴露专家轨迹中的最终答案。

## 2. 算法整体流程

### Step 1: Original On-policy Rollout

完全沿用原有 HPT 的 rollout 流程，对每个 prompt 采样 G 条 response，并计算对应的 reward。

根据原有 HPT 的正确性判断机制识别全错组，即所有 G 条 response 均未通过答案正确性验证的 group。

- 非全错组：完全沿用原有 HPT 的训练逻辑。
- 全错组：进入 Adaptive Hint Rollout 流程。

不要修改原有 rollout 的采样参数、reward function、advantage calculation 和 RL loss。

### Step 2: Extract Answer-free Expert Reasoning

对于每个全错组，获取数据集中对应的完整 expert trajectory。

为了避免 student 直接复制专家轨迹中的最终答案，不允许直接按照完整 expert response 的长度进行比例截断。

请按照以下规则构造可用于 hint 的 expert reasoning：

1. 定位 expert trajectory 中第一次出现的 LaTeX `\boxed` 命令。
2. 默认只保留第一次 `\boxed` 命令之前的内容，不包含该命令本身及其之后的内容。
3. 检查保留的内容是否已经通过其他形式明确给出了最终答案，例如 `The final answer is ...`、`Therefore, the answer is ...`、`####` 等。
4. 如果在第一次 `\boxed` 之前已经出现了能够可靠识别的最终答案声明，则进一步将 hint 截断至该答案声明之前。
5. 如果不存在 `\boxed`，优先复用仓库中已有的 reasoning/answer 分离逻辑或答案提取逻辑，识别最终答案边界。
6. 如果无法可靠识别答案边界，则跳过该样本的 hint rollout，直接回退到原有 HPT 的完整 expert SFT 逻辑，并记录原因。

注意：

- 不要简单地通过字符串匹配删除推理过程中的所有正确答案数值，因为该数值可能是合法的中间计算结果。
- 不要将最终答案、EOS、assistant 结束标记等作为 hint 注入。
- 如果存在 `<think>`、`</think>` 等特殊标记，需要按照当前模型的 chat template 正确处理，避免重复添加。
- 不要使用 ground-truth answer 作为额外的 rollout 输入。
- 上述规则只能尽可能减少显式答案泄露，不能保证自然语言推理中完全不存在隐含的最终答案信息。

将经过上述处理的有效专家推理轨迹记为 `expert_reasoning`。

### Step 3: Construct Expert Prefixes

使用当前 student model 的 tokenizer 对 `expert_reasoning` 进行 tokenize。

设有效专家推理轨迹的 token 长度为 L，分别构造以下四种 expert prefix：

- 25% Hint：前 floor(0.25 × L) 个 tokens。
- 50% Hint：前 floor(0.50 × L) 个 tokens。
- 75% Hint：前 floor(0.75 × L) 个 tokens。
- 100% Hint：全部 L 个有效 reasoning tokens。

注意：

- 必须按照 token 数量截断，而不是按照字符数量截断。
- 必须使用连续的 expert prefix，不允许随机采样或删除中间 tokens。
- 100% Hint 指完整的有效专家推理区间，而不是包含最终答案的完整 expert response。
- 四种 expert prefix 必须是嵌套关系，即较短的 prefix 是较长 prefix 的连续前缀。
- 如果专家轨迹过短，导致不同 hint ratio 对应相同的 token prefix，则可以对重复 rollout 请求进行去重，但必须保留原始 ratio 映射。
- 优先直接使用 token IDs 构造 rollout 输入，避免 decode 后重新 tokenize 导致边界变化。

### Step 4: Hint-guided Re-rollout

对于每个全错组，分别在上述四种 expert prefix 的引导下，使用当前 rollout policy 重新生成 response。

对于 hint ratio r：

```text
rollout_input = original_prompt + expert_prefix_r
student_suffix_r = rollout_policy.generate(rollout_input)
hybrid_response_r = expert_prefix_r + student_suffix_r
```

其中，expert prefix 必须作为 assistant response 已经生成的部分，而不是作为新的 user message 或额外的自然语言提示。

Student 应当直接从 expert prefix 的末尾继续进行 autoregressive generation，直到正常生成最终答案和结束标记。

具体要求：

- 四种 hint ratio 分别独立进行 rollout。
- 每种 hint ratio 默认采样一条 response，支持配置采样数量。
- 默认采用 parallel rollout，将所有全错组的四种 hint rollout 请求合并为 batch，充分利用现有 rollout engine。
- 使用与 original rollout 一致的 policy checkpoint、temperature、top-p 等采样配置。
- 不允许重新生成已经给定的 expert prefix。
- 不允许在 expert prefix 与 student suffix 之间插入新的 assistant turn、EOS 或额外提示词。
- Expert prefix 和 student suffix 的总长度不得超过原有最大 response length。
- Student suffix 的最大生成长度应根据 expert prefix 已占用的 token 数量动态调整。
- 如果当前 rollout engine 不直接支持 assistant prefix continuation，请实现基于 token IDs 的 continuation，而不是通过修改 user prompt 来近似实现。

额外的 hint rollout 只用于构造 SFT 监督数据，不参与原始 on-policy rollout group 的 advantage calculation。

### Step 5: Reward Verification

对每种 hint ratio 生成的完整 hybrid response，使用原有 HPT 的 reward function 进行正确性验证。

```text
reward_r = reward_function(
    original_prompt,
    hybrid_response_r,
    ground_truth
)
```

同时增加以下有效性检查：

- Student suffix 不能为空。
- Student 必须在自主生成的 suffix 中给出可被现有答案提取器识别的最终答案。
- 不能仅因为 expert prefix 中存在答案相关信息，就将 hybrid response 判定为成功。
- 如果存在格式错误、无有效答案或其他不满足原有正确性要求的情况，则该 candidate 不进入正确候选集合。

优先复用现有答案提取和验证逻辑。对于依赖完整上下文的答案提取器，可以对完整 hybrid response 进行验证，但必须额外确认最终答案对应的输出位于 student suffix 中。

不要使用总 reward 是否大于 0 作为唯一正确性标准，因为总 reward 可能包含格式奖励或其他辅助奖励。

### Step 6: Minimum Correct Hint Selection

从四种 hint ratio 对应的候选轨迹中，选择能够使 student 正确解题的最短 expert prefix 对应的轨迹。

选择优先级为：

```text
25% > 50% > 75% > 100%
```

例如：

```text
25% Hint  -> Incorrect
50% Hint  -> Correct
75% Hint  -> Correct
100% Hint -> Correct

Selected: 50% Hint
```

最终选择：

```text
selected_response = expert_prefix_50 + student_suffix_50
```

这里选择的是 expert prefix 最短的正确轨迹，而不是完整 response 长度最短的轨迹，也不是 reward 数值最高的轨迹。

具体要求：

- 每个全错组最多选择一条正确的 hybrid trajectory 进行 SFT。
- 如果同一 hint ratio 存在多条正确轨迹，默认选择按照采样索引排序后的第一条正确轨迹。
- 如果四种 hint ratio 均未生成正确轨迹，则回退到原有 HPT 的完整 expert trajectory SFT 逻辑。
- 如果 expert trajectory 缺失、无有效 reasoning、无法可靠确定答案边界或无法构造有效 prefix，同样回退到原有 HPT 的处理逻辑。
- 必须区分 hint recovery success 和 expert SFT fallback，两者不能混合统计。

### Step 7: Hybrid Trajectory SFT

将选中的完整 hybrid trajectory 作为 SFT target：

```text
SFT target = selected_expert_prefix + selected_student_suffix
```

默认对完整 hybrid trajectory 的所有有效 response tokens 计算标准 SFT cross-entropy loss，包括：

- Expert prefix tokens。
- Student-generated suffix tokens。

数学形式为：

```text
L_sft = -1 / T * sum_t log πθ(y_t | x, y_<t)
```

其中：

- x 为原始 prompt。
- y 为选中的完整 hybrid trajectory。
- T 为参与 SFT loss 计算的有效 response token 数量。

需要特别注意：

1. Original prompt tokens 不参与 SFT loss。
2. Padding tokens 不参与 SFT loss。
3. Expert prefix 虽然在 hint rollout 时被作为输入，但在最终 SFT training batch 中必须被重新视为 response tokens，并参与 SFT loss。
4. Student suffix tokens 同样参与 SFT loss。
5. 不要将 expert prefix 重复拼接到 training prompt 中。
6. 不要直接使用 rollout 阶段缓存的 log probabilities 计算 SFT loss。
7. 使用当前训练中的 student model 对完整 hybrid trajectory 重新 forward，计算带梯度的 token log probabilities。
8. 未被选中的 hint candidates 不参与任何梯度计算。
9. 沿用原有 HPT 的 SFT loss 权重、loss aggregation、normalization 和 RL/SFT 联合优化方式。

除了全错组的 SFT target 构造方式之外，不要修改 HPT 的其他训练机制，包括原始错误轨迹的处理方式。

## 3. SFT Loss Mask

为了方便后续进行消融实验，请支持以下三种 SFT loss mask 模式。

### full_trajectory（默认）

对 expert prefix 和 student suffix 均施加 SFT loss。

```text
Original Prompt | Expert Prefix | Student Suffix
       0        |       1       |       1
```

### prefix_only

仅对 expert prefix 施加 SFT loss。

```text
Original Prompt | Expert Prefix | Student Suffix
       0        |       1       |       0
```

### suffix_only

仅对 student suffix 施加 SFT loss，但 expert prefix 仍作为其条件上下文参与 forward。

```text
Original Prompt | Expert Prefix | Student Suffix
       0        |       0       |       1
```

默认使用 `full_trajectory`。

对于 fallback 到原有完整专家轨迹的样本，始终沿用原有 HPT 的 SFT mask 和监督方式。

## 4. Configuration

按照当前仓库已有的配置管理方式新增配置项。以下配置仅为参考，具体层级和命名可以适配现有代码结构：

```yaml
adaptive_hint:
  enabled: false

  ratios:
    - 0.25
    - 0.50
    - 0.75
    - 1.00

  prefix_unit: token
  prefix_boundary: first_boxed
  answer_leakage_check: true
  require_answer_in_suffix: true

  rollout_n_per_ratio: 1
  rollout_strategy: parallel

  selection_strategy: min_correct_prefix
  tie_breaker: first_correct

  fallback: expert_sft

  sft_target: full_trajectory

  save_rollout_cases: true
```

`rollout_strategy` 支持：

- `parallel`：同时对所有 hint ratio 进行 rollout，再选择最短正确 prefix。
- `progressive`：按照 25%、50%、75%、100% 的顺序逐步进行 rollout，只对尚未成功的 group 增加 hint ratio，成功后停止继续 rollout。

第一版实验默认使用 `parallel`，便于完整分析不同 hint ratio 下的 recovery performance。

默认关闭 `adaptive_hint.enabled`，保证原有 HPT 的训练行为不发生变化。

## 5. Logging and Metrics

请在原有训练日志、WandB 或其他 logger 中新增以下指标。

### Group Statistics

```text
adaptive_hint/num_all_wrong_groups
adaptive_hint/num_eligible_groups
adaptive_hint/num_attempted_groups
adaptive_hint/num_recovered_groups
adaptive_hint/num_fallback_groups
adaptive_hint/num_hint_rollouts
```

### Hint Success Rate

```text
adaptive_hint/success_rate_25
adaptive_hint/success_rate_50
adaptive_hint/success_rate_75
adaptive_hint/success_rate_100
```

分别统计每种 hint ratio 实际尝试的 group 中，至少生成一条正确轨迹的 group 比例。

### Selected Hint Distribution

```text
adaptive_hint/selected_ratio_25
adaptive_hint/selected_ratio_50
adaptive_hint/selected_ratio_75
adaptive_hint/selected_ratio_100
adaptive_hint/mean_selected_hint_ratio
adaptive_hint/mean_actual_prefix_ratio
```

其中：

- selected_ratio_x 表示全部全错组中最终选择该 hint ratio 的比例。
- mean_selected_hint_ratio 仅在成功 recovery 的 group 中计算，不包含 fallback 样本。
- mean_actual_prefix_ratio 根据实际 prefix token 数量除以有效 expert reasoning token 数量计算。

### Recovery and Fallback

```text
adaptive_hint/recovery_rate
adaptive_hint/fallback_rate
adaptive_hint/all_hints_failed_rate
adaptive_hint/invalid_expert_rate
adaptive_hint/invalid_answer_boundary_rate
adaptive_hint/answer_leakage_detected_rate
adaptive_hint/invalid_suffix_rate
```

### Token Statistics

```text
adaptive_hint/mean_expert_reasoning_length
adaptive_hint/mean_expert_prefix_length
adaptive_hint/mean_student_suffix_length
adaptive_hint/mean_hybrid_response_length

adaptive_hint/expert_token_fraction
adaptive_hint/student_token_fraction

adaptive_hint/total_generated_tokens
```

其中 expert_token_fraction 和 student_token_fraction 统计成功选中的混合轨迹中，两类 token 分别占全部有效 response tokens 的比例。

### Loss and Efficiency

```text
adaptive_hint/sft_loss
adaptive_hint/prefix_sft_loss
adaptive_hint/suffix_sft_loss
adaptive_hint/rollout_time
adaptive_hint/reward_time
adaptive_hint/selection_time
adaptive_hint/total_time
```

所有指标需要正确处理分布式聚合和分母为零的情况。Prefix loss 和 suffix loss 可以仅作为诊断指标，不需要改变实际训练 loss。

## 6. Rollout Case Saving

请支持按照 training step 保存 adaptive hint rollout 的完整 JSONL 数据，方便后续进行 case study、可视化和论文分析。

每个全错组对应一条记录，至少包含以下字段：

```json
{
  "global_step": 100,
  "prompt_id": "...",
  "prompt": "...",
  "ground_truth": "...",
  "expert_response": "...",
  "expert_reasoning": "...",
  "expert_response_length": 1500,
  "expert_reasoning_length": 1200,
  "answer_boundary_type": "first_boxed",
  "answer_leakage_detected": false,
  "original_rollout_rewards": [0, 0, 0, 0],
  "hint_candidates": [
    {
      "hint_ratio": 0.25,
      "sample_index": 0,
      "expert_prefix": "...",
      "expert_prefix_length": 300,
      "student_suffix": "...",
      "student_suffix_length": 900,
      "hybrid_response": "...",
      "reward": 0,
      "is_correct": false,
      "valid_suffix_answer": true
    },
    {
      "hint_ratio": 0.5,
      "sample_index": 0,
      "expert_prefix": "...",
      "expert_prefix_length": 600,
      "student_suffix": "...",
      "student_suffix_length": 800,
      "hybrid_response": "...",
      "reward": 1,
      "is_correct": true,
      "valid_suffix_answer": true
    }
  ],
  "selected_hint_ratio": 0.5,
  "selected_expert_prefix": "...",
  "selected_student_suffix": "...",
  "selected_hybrid_response": "...",
  "fallback": false,
  "fallback_reason": null,
  "sft_target": "..."
}
```

实际保存时应包含所有已尝试的 hint candidates，上述 JSON 仅为结构示例。

如果触发 fallback，selected_hint_ratio 应为 null，不允许将 fallback 记录为 100% Hint 成功。

可以增加 case saving 的频率配置，避免完整轨迹保存占用过多存储空间。

## 7. Implementation Requirements

在实现之前，请首先阅读并理解当前 HPT 的完整数据流，重点定位：

1. 原始 rollout 的执行位置。
2. Reward verification 的实现位置。
3. 全错组的识别位置。
4. Expert trajectory 的读取和注入位置。
5. Rollout engine 的 assistant prefix continuation 接口。
6. HPT 中 SFT training batch 的构造位置。
7. SFT response mask 的构造位置。
8. SFT loss 与 RL loss 的联合计算位置。

推荐的数据流为：

```text
Original On-policy Rollout
    -> Reward Verification
    -> All-wrong Group Identification
    -> Expert Reasoning Extraction
    -> Answer Leakage Check
    -> Expert Prefix Construction
    -> Batched Hint-guided Rollout
    -> Hint Reward Verification
    -> Minimum Correct Prefix Selection
    -> Hybrid SFT Batch Construction
    -> Original HPT Actor Update
```

优先复用已有的 rollout engine、reward function、distributed batch processing、padding、attention mask、position IDs 和 SFT loss 实现。

尤其需要检查以下问题：

- 全错组与 expert trajectory 是否正确对应。
- Hint rollout request 与原始 group ID 是否正确对应。
- Expert prefix 是否被重复拼接。
- Rollout 阶段的 prefix 是否在 SFT 阶段正确恢复为 response tokens。
- Response mask、attention mask、position IDs 和 loss mask 是否正确。
- 是否错误地将 hybrid trajectory 加入原始 GRPO group。
- 是否意外修改原有错误 rollout 的 reward 或 advantage。
- 分布式训练时，部分 worker 没有全错组是否会导致 collective hang。
- 额外 rollout 是否导致 GPU OOM。
- Expert prefix 与 student suffix 的总长度是否超过最大 response length。
- 动态 batch size、micro batch size 和 loss normalization 是否正确。
- 新增算法是否影响 checkpoint saving/resume。
- adaptive_hint 关闭时是否能够保持原有 HPT 行为。

不要为了实现该算法而新建另一套独立的训练框架。

## 8. Unit Tests

请增加必要的测试，至少覆盖以下情况：

```text
Case 1:
25% Correct, 50% Correct, 75% Correct, 100% Correct
Expected: Select 25%

Case 2:
25% Incorrect, 50% Correct, 75% Correct, 100% Correct
Expected: Select 50%

Case 3:
25% Incorrect, 50% Incorrect, 75% Correct, 100% Correct
Expected: Select 75%

Case 4:
Only 100% Correct
Expected: Select 100%

Case 5:
All hints Incorrect
Expected: Fallback to original expert SFT

Case 6:
No all-wrong groups
Expected: No additional rollout

Case 7:
Expert response contains multiple boxed expressions
Expected: Use the boundary before the first boxed command

Case 8:
Expert response explicitly gives the final answer before boxed
Expected: Truncate before the explicit final answer declaration

Case 9:
Expert response has no reliable answer boundary
Expected: Fallback to original expert SFT

Case 10:
Student suffix is empty or does not contain a valid final answer
Expected: Reject the candidate

Case 11:
SFT mask uses full_trajectory
Expected: Both prefix and suffix participate in SFT

Case 12:
SFT mask uses prefix_only
Expected: Only expert prefix participates in SFT

Case 13:
SFT mask uses suffix_only
Expected: Only student suffix participates in SFT

Case 14:
Adaptive hint is disabled
Expected: Original HPT behavior
```

同时检查 parallel 和 progressive 两种模式的 group 映射、候选选择以及指标统计是否正确。

如果当前环境不具备完整 GPU 训练条件，请至少完成单元测试、静态检查和可执行的最小规模 smoke test，并明确说明哪些测试实际执行过。

## 9. Training Script

请参考当前 HPT baseline 的训练启动脚本，新增一个独立的训练脚本，例如：

```bash
run_hpt_adaptive_hint.sh
```

默认实验配置：

```yaml
adaptive_hint:
  enabled: true
  ratios: [0.25, 0.5, 0.75, 1.0]
  prefix_boundary: first_boxed
  answer_leakage_check: true
  require_answer_in_suffix: true
  rollout_n_per_ratio: 1
  rollout_strategy: parallel
  selection_strategy: min_correct_prefix
  fallback: expert_sft
  sft_target: full_trajectory
```

其他超参数，包括模型、训练数据、学习率、batch size、original rollout number、response length、KL coefficient、SFT coefficient 等，均继承原有 HPT baseline 的配置。

不要覆盖原有 HPT 训练脚本。

## 10. Expected Deliverables

请直接完成以下工作：

1. 新算法 `hpt_adaptive_hint` 的完整代码实现。
2. 新增配置项及默认值。
3. 独立且可执行的训练启动脚本。
4. Rollout case saving 和训练指标记录。
5. 必要的单元测试和 smoke test。
6. README 或算法使用说明。
7. 完整的修改文件列表以及各文件的修改内容。
8. 从 original rollout 到最终 actor update 的数据流说明。
9. 实际测试结果和仍然存在的潜在问题。

请始终遵循最小修改原则。除全错组 SFT target 的构造方式之外，尽可能保持新算法与原有 HPT baseline 一致，以保证后续实验对比的公平性。

不要仅输出伪代码或实现建议，请直接修改当前仓库并完成实现。