<div align="center">

# RLCSD: Reinforcement Learning with Contrastive On-Policy Self-Distillation

[![Paper](https://img.shields.io/badge/Paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2606.11709)  [![Dataset](https://img.shields.io/badge/Dataset-%23FFD14D?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/datasets/Leyiii/RLCSD)

</div>

## Introduction

On-policy self-distillation (OPSD) gives reasoning models dense, token-level
supervision by aligning the student's distribution with a teacher distribution
conditioned on privileged context, typically a verified solution. This context
can also favor shorter, more assertive phrasing and suppress exploratory
reasoning. We call this **privilege-induced style drift**: the resulting
signal concentrates on **style tokens** and dilutes supervision on
**task-bearing tokens**, contributing to premature response-length shrinkage
and, in some methods, training instability.

**RLCSD** contrasts the teacher–student gaps under a correct and an incorrect
reference solution, presented with the same prompt template. This suppresses
shared stylistic shifts and makes the remaining token-level signal more
focused on task correctness. RLCSD uses that signal to modulate the
verifier-derived GRPO advantage while preserving its update direction.

Across Qwen3 (1.7B / 4B / 8B) and Olmo-3-7B-Think, RLCSD achieves the highest
math and logic averages among the evaluated methods. Math training uses
DeepMath, with evaluation on AMC23, AIME24, and AIME25; logical reasoning
uses Knights & Knaves at both in-domain and harder out-of-domain role counts.

<p align="center">
  <img src="assets/rlcsd_overview.png" width="95%" alt="Figure 1: token-level motivation (a), response length and reward during training (b), and math and logic averages across four model scales (c)"/>
</p>

Figure 1: (a) the largest one-sided and contrastive signals concentrate on
different token types; (b) RLCSD preserves response length and stable training
reward; (c) average math mean@12 and Knights & Knaves pass@1 across all four
model scales. The logic average includes both ID and OOD settings.

## Method overview

<p align="center">
  <img src="assets/method_pipeline.png" width="95%" alt="Figure 3: rollout sampling, contrastive token-level signal, and verifier-anchored two-path optimization"/>
</p>

Figure 3 illustrates the self-rollout option for the positive hint. **The main
experiments use dataset-provided ground-truth reasoning traces (GT CoT)** as
positive hints; incorrect student rollouts supply the negative hints. RLCSD's
teacher is initialized from the same pretrained checkpoint as the student and
**kept fixed throughout training**.

For each query we run three stages:

1. **Rollout sampling and outcome evaluation.** Sample G student rollouts,
   score them with a binary rule-based verifier, and partition them into
   correct (𝒢⁺) and incorrect (𝒢⁻) subsets. The verifier outcomes provide
   the group-relative advantage A<sub>ORM</sub>.
2. **Contrastive token-level signal.** Pair a correct reference y\*<sub>c</sub>
   with K incorrect student rollouts y\*<sub>w,k</sub> from the same query.
   Both branches use an identical reference-solution template, including the
   reasoning trace and final answer. Compute

   ```
   p_c,t   = π_T(y_t | x, y*_c, y_<t)
   p_w,k,t = π_T(y_t | x, y*_{w,k}, y_<t)
   e_ctr,t = log(p_c,t) − log((1/K) Σ_{k=1}^K p_w,k,t)
   ```

   **Average negative-hint probabilities before taking the logarithm** to
   reduce sensitivity to individual error types. **Exclude the target
   rollout from every rollout-derived hint pool**: negatives come from
   𝒢⁻ ∖ {y}; optional self-rollout positives come from 𝒢⁺ ∖ {y}.
3. **Verifier-anchored modulation and two-path loss.** Set
   r<sub>t</sub> = λ tanh(e<sub>ctr,t</sub> / τ) and select tokens with
   |r<sub>t</sub>| > δ. Add the modulation to A<sub>ORM</sub> and clamp at
   zero to prevent a reversal of the verifier's update direction. Within
   each rollout, independently average the PPO clipped objective over the
   unmodulated and modulated token sets, weighting the latter by η; omit
   an empty path. Average across rollouts and queries, and minimize the
   negative of this objective. Independent normalization prevents the
   selected tokens (roughly 20%–30%) from being diluted by the other tokens.

See Sections 3.3–3.6 for the construction and loss, Section 4.4 for component
ablations, and Appendix F for hyperparameter sensitivity. The paper uses
**K = 4, τ = 1.3, λ = 0.5, δ = 0.02, and η = 0.5**.

## Methods supported in this repo

Each YAML config selects a method via the `method:` key. Implementations live in
`third_party/verl/verl/trainer/ppo/core_algos.py` (loss) and
`src/self_distill_main.py` (RLCSD/ECTR rollout-side data path).

| Key          | Method                                                                                   | Reference                                                                  |
|--------------|------------------------------------------------------------------------------------------|----------------------------------------------------------------------------|
| `grpo_luffy` | GRPO with one failed response replaced by an expert only in all-wrong groups; LUFFY off-policy RL on the expert. | This repo |
| `luffy`      | Mixed online/expert policy gradients with joint group advantages and `p/(p+0.1)` expert probability shaping. | Unify-Post-Training `exp_scripts/train_luffy.sh` |
| `hpt`        | Switch between online GRPO and expert SFT according to per-query rollout success. | Unify-Post-Training `exp_scripts/train.sh` |
| `grpo`       | Group Relative Policy Optimization — verifier-only RLVR baseline.                        | Shao et al., 2024 — [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)   |
| `opsd`       | On-policy self-distillation with dense forward-KL distillation and per-token KL clipping. | Zhao et al., 2026 — [arXiv:2601.18734](https://arxiv.org/abs/2601.18734) |
| `sdpo`       | Dense distillation using Jensen–Shannon divergence (mode-balancing variant of OPSD).     | Hübotter et al., 2026 — [arXiv:2601.20802](https://arxiv.org/abs/2601.20802) |
| `srpo`       | Sample-level routing: GRPO on correct rollouts, SDPO-style distillation on failed ones.  | Li et al., 2026 — [arXiv:2604.02288](https://arxiv.org/abs/2604.02288)     |
| `rlsd`       | Per-token sampled-token distillation gap used to *modulate* A<sub>ORM</sub>.             | Yang et al., 2026 — [arXiv:2604.03128](https://arxiv.org/abs/2604.03128)   |
| `rlcsd`      | **This work** — contrastive cancellation across symmetric positive/negative hints, then K-marginalized and integrated as a verifier-anchored A<sub>ORM</sub> modulation. | this repo                                                                  |
| `opsd_ectr`  | OPSD + the contrastive construction grafted onto its dense distillation target (plug-in study, §4.3 of the paper). | this repo                                                                  |
| `rlsd_ectr`  | RLSD + the contrastive construction grafted onto its scalar modulation (plug-in study, §4.3 of the paper). | this repo                                                                  |

The two `_ectr` variants are **not new training methods on their own**; they
exist to show that the contrastive principle behind RLCSD is general — see
[Contrastive hints as a plug-in component](#contrastive-hints-as-a-plug-in-component)
below.

## Repo layout

```
src/
  self_distill_main.py     RLCSD / OPSD / SDPO / RLSD / SRPO trainer entry
  verl_main.py             Legacy non-verl trainer (kept for reference)
  losses.py                generalized_jsd_loss / sdpo_loss / rlsd_loss
  verl_reward.py           Custom reward function used by verl
  opsd_format.py           Prompt template + privileged-context wrapping
  data_utils.py / prompts.py / models.py
configs/
  math_deepmath/           {model}_{algo}.yaml  (4 models × 6 algos + 4B-only ectr)
  logic_kk/                same layout
scripts/
  _run_verl.sh             Launcher: reads a YAML and runs the right entry
  math_deepmath/run_*.sh   Per-config shims
  logic_kk/run_*.sh
  download_data.py         Pull train/eval parquets from HuggingFace
third_party/verl/          Vendored verl with the RLCSD policy losses registered
assets/                    Figures from the paper used in this README
requirements.txt
```

## Install

```bash
# Recommended: a fresh Python 3.10–3.12 env
pip install -r requirements.txt
```

A few practical notes:

- `requirements.txt` pins `torch>=2.5.0,<2.10` to keep a CUDA 12 toolchain.
  torch 2.10+ defaults to CUDA 13 wheels which require a newer NVIDIA driver
  than CUDA 12.x systems ship. For an explicit CUDA match install from the
  PyTorch index:
  ```bash
  pip install "torch>=2.5.0,<2.10" --index-url https://download.pytorch.org/whl/cu126
  ```
- `flash-attn` builds against the installed torch — use
  `pip install flash-attn --no-build-isolation` if pip's build env can't find torch.
- `third_party/verl/` is added to `PYTHONPATH` automatically by `_run_verl.sh`.

## Data

Training and eval parquets live at
[Leyiii/RLCSD](https://huggingface.co/datasets/Leyiii/RLCSD). Pull everything
in one shot:

```bash
python scripts/download_data.py --all
```

This writes to `data/verl/<dataset>/{train,val}.parquet`. The launcher resolves
paths under that root.

| Dataset                              | Used by                            |
|--------------------------------------|------------------------------------|
| `deepmath_filtered_level5_7`         | Qwen3-1.7B (math train)            |
| `deepmath_filtered_level6_8`         | Qwen3-4B (math train)              |
| `deepmath_filtered_level7_10`        | Qwen3-8B + Olmo3-7B (math train)   |
| `amc23+aime24+aime25`                | math eval                          |
| `kk_4to8`                            | logic train (Knights & Knaves 4–8) |
| `kk_4to8_test+kk_9+kk_10+kk_11`      | logic eval (ID 4–8 + OOD 9–11)     |

Training data subsets come from filtering
[DeepMath-103K](https://huggingface.co/datasets/zwhe99/DeepMath-103K)
([He et al., 2025](https://arxiv.org/abs/2504.11456)) by difficulty band.
The Knights & Knaves generator follows
[Logic-RL](https://arxiv.org/abs/2502.14768) (Xie et al., 2025).

## Run

```bash
# RLCSD on Qwen3-4B, math reasoning
bash scripts/math_deepmath/run_qwen3_4b_rlcsd.sh

# SDPO baseline on Olmo3-7B-Think, logic puzzles
bash scripts/logic_kk/run_olmo3_7b_think_sdpo.sh
```

Each shim is a one-liner that forwards a config to `scripts/_run_verl.sh`. To
override individual hyperparameters, append Hydra-style overrides:

```bash
bash scripts/math_deepmath/run_qwen3_4b_rlcsd.sh learning_rate=2e-6 group_size=16
```

The shipped RLCSD configs use `correct_privileged_hint_source=gt_cot` and
`teacher_mode=fixed`, matching the paper's main setup. The correct branch uses
the dataset's ground-truth `extra_info.solution`; the wrong branch uses
incorrect sibling rollouts and excludes the target itself.

To opt into a verified sibling rollout for the correct branch, override the
hint source:

```bash
bash scripts/math_deepmath/run_qwen3_4b_rlcsd.sh correct_privileged_hint_source=self_rollout
```

Common environment overrides:

- `SWANLAB_API_KEY` — for swanlab logging (set `use_swanlab: true` in configs)
- `HF_ENDPOINT` — e.g. `https://hf-mirror.com` for a HuggingFace mirror
- `CUDA_HOME` — defaults to `/usr/local/cuda-12.6`

### KIM platform training

The KIM launchers use Qwen2.5-Math-7B, OpenR1 and eight GPUs, matching the
existing `scripts/run_kim/opsd.sh` and `rlsd.sh` environment conventions:

```bash
bash scripts/run_kim/luffy.sh
bash scripts/run_kim/hpt.sh
bash scripts/run_kim/grpo.sh
bash scripts/run_kim/grpo_luffy.sh
```

By default the scripts resolve `launcher-0` from
`/etc/kml/ssh_configmap/pod_list` and forward through the platform SSH config
when needed. Set `TARGET_HOST=localhost` to run on the current node, or set
`TARGET_HOST=<host-or-IP>` / `TARGET_ROLE=<role>` to choose a node. Without a
platform pod list they run locally.

Defaults are resolved relative to the repository's parent directory:
`miniconda3/envs/rlcsd/bin/python`, `llm/Qwen2.5-Math-7B`, and
`FadePO/data/openr1.parquet` for HPT/LUFFY/GRPO-LUFFY. The existing GRPO,
OPSD and RLSD scripts retain `openr1.1024.8192.hard.parquet`; set `TRAIN_FILE`
explicitly when comparing them. Validation uses AIME24, AMC23 and MATH-500
under `FadePO/data`. Override paths and run settings with environment
variables, and append Hydra overrides as arguments:

```bash
TARGET_HOST=localhost CONDA_ENV=rlcsd \
  MODEL_PATH=/path/to/Qwen2.5-Math-7B DATA_DIR=/path/to/data \
  bash scripts/run_kim/hpt.sh trainer.total_training_steps=500
```

`RLCSD_ROOT`, `CONDA_HOME`, `PYTHON_BIN`, `TRAIN_FILE`, `TEST_FILE`,
`CUDA_VISIBLE_DEVICES`, `N_GPUS_PER_NODE`, `LR`, `EXP_NAME` and `OUTPUT_DIR`
are also supported and forwarded to remote launches. Run-specific outputs
are timestamped beneath `checkpoints/<experiment>/`. The corresponding YAML
files live in `configs/run_kim/`. LUFFY/HPT require trusted expert traces as
described below; GRPO uses the existing clipped, standardized GRPO baseline.

### Training logic updates

The Math/Logic training updates use GT CoT by default for RLCSD. Self-rollout
remains an opt-in implementation capability, without dedicated RLCSD self-rollout
YAML configurations or launch scripts. Environment integrations and cluster
operations are excluded.

### LUFFY and HPT

```bash
bash scripts/math_deepmath/run_qwen3_4b_luffy.sh
bash scripts/math_deepmath/run_qwen3_4b_hpt.sh
bash scripts/logic_kk/run_qwen3_4b_hpt.sh
```

Both methods have configs and launchers for all four models and both tasks.
They reuse the same online rollout budget, verifier, validation and checkpoint
pipeline as GRPO. `src/hybrid_main.py` builds the actor batch after scoring;
`src/hybrid_algos.py` implements the objectives. No privileged teacher forward
is required. Training/validation reward metrics continue to describe real
online rollouts; `hybrid/*` metrics report the actor's expert/online mix.

- **LUFFY:** retain all G online responses and add one dataset expert per query.
  Compute joint advantages over the G+1 rewards (expert reward is assumed to
  be 1). Online rows use the policy ratio; expert rows use the differentiable
  surrogate `-A * p/(p+luffy_mu)`, with `luffy_mu=0.1`.
- **HPT:** when the number of online rewards above
  `hybrid_success_threshold=0.5` is at most `hpt_switch_gate=0`, replace that
  query's online trajectories with one expert SFT trajectory. Otherwise keep
  its online GRPO trajectories. `hpt_sft_coef=1.0` scales expert SFT.

`grpo_luffy` is available through `scripts/run_kim/grpo_luffy.sh` and
`configs/run_kim/grpo_luffy.yaml`. It keeps ordinary GRPO for any query with
at least one successful rollout. For an all-wrong query, it replaces one
failed response with one trusted expert, keeping group size G, then recomputes
advantages over G−1 failed rewards and the expert reward of 1. The expert uses
LUFFY's `-A * p/(p+luffy_mu)` RL surrogate; it does not receive SFT loss.
For example, with G=8 and no standard-deviation normalization, each remaining
failed row gets advantage −1/8 and the expert gets +7/8. Unaffected groups keep
their original advantages. This method requires G≥2 and uses the success
threshold only; `hpt_switch_gate` does not affect it.

All three methods now default to `hybrid_loss_normalization=reference`,
following the supplied verl 0.1 implementation:

- Online RL: sum of masked token losses divided by the padded response width.
- LUFFY/GRPO-LUFFY expert RL: the same sum/response-width reduction.
- HPT expert SFT: mean NLL over **expert valid tokens only**, multiplied by
  `hpt_sft_coef`. It is independently normalized from online RL.

The reference mode also uses the original token-sum Karmarkar-Karp batch
partitioner and fixed accumulation divisor
`local_nominal_mini_batch_size / local_nominal_micro_batch_size`, including
when dynamic token batching produces unequal micro-batches. Stored proximal
log-probabilities are retained even for a single optimizer mini-batch. Only
DP dispatch padding is added; it is removed before optimizer mini-batching.
Zero-loss forward calls keep otherwise empty ranks synchronized without adding
objectives. The original optional large-gradient skip threshold is separate
from gradient clipping.

HPT, LUFFY and GRPO-LUFFY KIM recipes share learning rate `5e-6`, 500 rollout
steps, 128 prompts per rollout, G=8, global nominal mini/micro sizes of 64,
entropy coefficient `0.001`, clipping norm 1 and gradient-skip threshold 80.
They use unstandardized group advantages, unclipped RL and no reference KL.
Hybrid configs also disable the modern rollout IS/rejection corrections by
default, as these are absent from the reference experiment.
For Qwen2.5-Math the recipes also set `rope_theta=40000` and
`max_position_embeddings=16384`. The three KIM wrappers default to the same
`openr1.parquet`; override `TRAIN_FILE` identically for controlled comparisons.
Existing GRPO/OPSD/RLSD recipes are not changed to this experimental setup.

Set `+actor_rollout_ref.actor.policy_loss.hybrid_remove_clip=false` for PPO
clipping. The explicit `framework` normalization option retains the previous
RLCSD reduction and accumulation behavior (and vanilla GRPO clipping for
GRPO-LUFFY). It is an alternate objective, not the verl 0.1 reference recipe.

Experts must be trusted, complete text traces in `extra_info.solution`, or in
an assistant `target` message. Missing/overlong traces raise an error; increase
`max_completion_length` or filter the dataset in advance. EOS tokens remain
supervised even when EOS and PAD share an ID. These methods currently support
text-only training and require `algorithm.adv_estimator=grpo`.

Training metrics are written through the normal verl loggers (TensorBoard,
SwanLab, console and metrics JSONL). For LUFFY, HPT and GRPO-LUFFY:

| Metric | Meaning |
|--------|---------|
| `actor/grpo_loss` | Online RL contribution to the policy loss |
| `actor/sft_loss` | HPT expert SFT contribution, including `hpt_sft_coef` |
| `actor/luffy_loss` | LUFFY/GRPO-LUFFY expert off-policy RL contribution |
| `actor/pg_loss` | Total policy loss; equals the sum of the three contributions |

These are signed objective values with the same normalization and
micro-batch/optimizer-step accumulation as `actor/pg_loss`. An absent branch
logs zero. They are contributions to the actual training objective, rather
than unweighted diagnostic averages; in reference HPT the independent SFT
normalizer is included. Centered GRPO losses can be close to zero even when their gradients are nonzero.

All methods using the standard PPO trainer also log original rollout metrics:

| Metric | Meaning |
|--------|---------|
| `rollout/on_policy_reward/{mean,max,min}` | Verifier reward per real sampled response, before KL shaping or expert mixing |
| `rollout/on_policy_success_rate` | Fraction with reward above `hybrid_success_threshold` (default 0.5) |
| `rollout/on_policy_sample_count` | Number of original sampled responses |
| `rollout/on_policy_group_count` | Number of original query groups |
| `rollout/all_correct_group_count` | Groups whose original responses all succeed |
| `rollout/all_wrong_group_count` | Groups whose original responses all fail |
| `rollout/mixed_group_count` | Groups with both successful and failed responses |

The three group counts sum to the total group count. These are global counts
per training step, grouped by uid; they include all real rollouts (including
failed/aborted responses) and exclude expert traces and padding. Statistics
are captured before rejection sampling, filtering or HPT/GRPO-LUFFY replacement,
so they remain comparable across algorithms.

Run CPU regression checks in an environment with the project dependencies:

```bash
PYTHONPATH=third_party/verl:. python -m pytest -q tests/test_hybrid.py tests/test_training_metrics.py tests/test_verl010_reference.py
```

`tests/test_verl010_reference.py` directly loads losses and masked reducers
from the sibling `Unify-Post-Training/hpt/verl` checkout. Set
`VERL010_REFERENCE_ROOT` to use another location; these tests explicitly skip
if that source is unavailable. They compare loss/gradients across online-only,
expert-only and mixed batches, the original batch partitions, and a real actor
AdamW update including entropy and fixed gradient accumulation. These numerical
checks do not establish equal downstream accuracy across CUDA/FSDP/vLLM versions.

## Results

### Experimental setup

The paper uses full-parameter training on **8 H20 GPUs**, a learning rate of
**1 × 10⁻⁶**, and thinking mode during training and evaluation. The generation
budgets are **16,384 tokens for training** and **38,912 for validation**.
All OPSD baselines and RLCSD use **GT CoT** as the correct privileged context;
RLCSD additionally uses incorrect student rollouts and keeps its teacher fixed
(Section 4.1 and Appendix B).

### Main results across model scales

Table 1 reports one RLCSD row per model.
RLCSD achieves the highest math and logic averages across all four model
blocks. Its gains over the Base model are **+4.6 / +12.9** (math / logic)
at 1.7B, **+2.9 / +8.1** at 4B, **+2.5 / +9.7** at 8B, and **+1.8 / +9.9**
on Olmo-3-7B.

| Model | Method | AMC23 | AIME24 | AIME25 | Math Avg. | KK 4–8 | KK 9 | KK 10 | KK 11 | Logic Avg. |
|-------|--------|------:|-------:|-------:|----------:|-------:|-----:|------:|------:|-----------:|
| Qwen3-1.7B | Base | 74.1 | 48.3 | 33.3 | 51.9 | 63.2 | 53.0 | 43.0 | 31.0 | 47.6 |
|  | GRPO | <u>76.6</u> | <u>51.6</u> | <u>37.2</u> | <u>55.1</u> | 67.4 | <u>59.0</u> | 52.0 | 34.0 | <u>53.1</u> |
|  | OPSD | 74.6 | 47.2 | 36.1 | 52.6 | 62.0 | <u>59.0</u> | 51.0 | 29.0 | 50.3 |
|  | SDPO | 73.0 | 42.2 | 31.4 | 48.9 | 63.8 | 56.0 | 52.0 | <u>36.0</u> | 52.0 |
|  | SRPO | 72.6 | 45.6 | 33.3 | 50.5 | 63.0 | <u>59.0</u> | <u>54.0</u> | 35.0 | 52.8 |
|  | RLSD | 73.9 | 46.1 | 36.9 | 52.3 | <u>68.0</u> | 57.0 | 49.0 | 32.0 | 51.5 |
|  | **RLCSD** | **78.2** | **53.1** | **38.3** | **56.5** (+4.6) | **71.8** | **66.0** | **61.0** | **43.0** | **60.5** (+12.9) |
| Qwen3-4B | Base | 88.6 | 72.5 | 65.3 | 75.5 | 73.2 | 67.0 | 58.0 | 42.0 | 60.1 |
|  | GRPO | 89.1 | <u>75.8</u> | 66.1 | <u>77.0</u> | 75.4 | 71.0 | 61.0 | 45.0 | 63.1 |
|  | OPSD | <u>89.4</u> | 73.3 | 65.8 | 76.2 | 73.4 | 71.0 | 61.0 | 42.0 | 61.9 |
|  | SDPO | 88.2 | 70.3 | 63.6 | 74.0 | 75.8 | 71.0 | 60.0 | 43.0 | 62.5 |
|  | SRPO | 89.2 | 74.2 | <u>66.7</u> | 76.7 | 74.6 | **76.0** | 59.0 | 47.0 | 64.2 |
|  | RLSD | 88.9 | 72.5 | 66.1 | 75.8 | <u>76.0</u> | <u>75.0</u> | <u>67.0</u> | <u>49.0</u> | <u>66.8</u> |
|  | **RLCSD** | **90.8** | **76.4** | **68.1** | **78.4** (+2.9) | **77.6** | **76.0** | **68.0** | **51.0** | **68.2** (+8.1) |
| Qwen3-8B | Base | 88.8 | 74.2 | 66.9 | 76.6 | 72.4 | 67.0 | 55.0 | 44.0 | 59.6 |
|  | GRPO | <u>90.1</u> | <u>76.1</u> | <u>69.7</u> | <u>78.6</u> | <u>76.8</u> | 75.0 | 63.0 | 49.0 | 66.0 |
|  | OPSD | 90.0 | 74.7 | 67.2 | 77.3 | 68.8 | 65.0 | 56.0 | 46.0 | 59.0 |
|  | SDPO | <u>90.1</u> | 74.2 | 64.7 | 76.3 | 76.4 | <u>78.0</u> | <u>66.0</u> | 46.0 | 66.6 |
|  | SRPO | 89.4 | 75.6 | 65.8 | 76.9 | 76.6 | 76.0 | 63.0 | 50.0 | 66.4 |
|  | RLSD | 89.6 | 75.6 | 67.8 | 77.7 | <u>76.8</u> | **79.0** | **67.0** | <u>52.0</u> | <u>68.7</u> |
|  | **RLCSD** | **91.0** | **76.4** | **70.0** | **79.1** (+2.5) | **78.2** | **79.0** | <u>66.0</u> | **54.0** | **69.3** (+9.7) |
| Olmo-3-7B | Base | 91.2 | 73.9 | 66.9 | 77.3 | 70.6 | 64.0 | 55.0 | 35.0 | 56.2 |
|  | GRPO | 92.4 | <u>75.8</u> | **68.9** | <u>79.0</u> | <u>73.8</u> | 69.0 | <u>63.0</u> | 39.0 | 61.2 |
|  | OPSD | 92.3 | 75.4 | 67.1 | 78.3 | 72.6 | <u>70.0</u> | 61.0 | 39.0 | 60.7 |
|  | SDPO | 91.8 | 74.3 | 67.2 | 77.8 | 73.4 | 68.0 | 60.0 | <u>45.0</u> | <u>61.6</u> |
|  | SRPO | 91.9 | 75.2 | 65.6 | 77.6 | 73.0 | 67.0 | 62.0 | 41.0 | 60.8 |
|  | RLSD | <u>92.5</u> | 74.9 | 66.8 | 78.1 | 73.6 | 66.0 | 60.0 | 37.0 | 59.2 |
|  | **RLCSD** | **92.7** | **76.1** | <u>68.6</u> | **79.1** (+1.8) | **75.4** | **76.0** | **65.0** | **48.0** | **66.1** (+9.9) |

Math is reported as **mean@12**; Knights & Knaves as **pass@1**. KK 4–8 is the
in-domain (ID) test set; 9 / 10 / 11 are out-of-domain (OOD) role counts.
**Bold** marks the best result in each model block, including ties, and
<u>underline</u> marks the second-highest result. Parentheses in RLCSD's
average columns show gains over the Base model. RLCSD leads both task-family
averages for every model, while RLSD scores higher on Qwen3-8B KK 10 and GRPO
scores higher on Olmo-3-7B AIME25.

### Training stability

Figure 5 compares **Qwen3-8B** training on math (top) and Knights & Knaves
(bottom), showing actor entropy, response length, training reward, and
validation performance.

- **Math:** OPSD, SDPO, SRPO, and RLSD show declining response lengths and
  limited or deteriorating later-stage validation performance. OPSD and
  SDPO also exhibit rising entropy and sharp reward drops.
- **Logic:** length shrinkage is most evident for SDPO; other baselines
  generally plateau at shorter lengths than RLCSD. OPSD and SDPO show
  increasing entropy and declining validation accuracy, with a sustained
  training-reward drop for OPSD.
- **RLCSD:** training remains stable, response length is preserved on math
  and gradually increases on logic, and validation performance remains
  strong. The validation panels report **AIME25 mean@12** and **KK 4–8
  pass@1**, respectively.

<p align="center">
  <img src="assets/training_dynamics_qwen3_8b.png" width="95%" alt="Figure 5: Qwen3-8B entropy, response length, reward, and validation performance on math and Knights & Knaves"/>
</p>

### Contrastive hints as a plug-in component

Table 2 compares two
privileged-context constructions for OPSD, RLSD, and RLCSD on Qwen3-4B,
with each method's underlying optimization held fixed:

1. **One-sided** — use the dataset-provided GT CoT as the correct privileged
   context.
2. **Contrastive** — retain the same GT CoT positive context and additionally
   use incorrect student rollouts for the same query.

Δ is the gain of the contrastive construction over its one-sided counterpart.
Contrastive contexts improve the math and logic averages for all three
methods, with no decreases on the individual benchmarks reported here.
The math / logic average gains are **+1.0 / +0.9** for OPSD,
**+1.4 / +0.1** for RLSD, and **+3.6 / +6.7** for RLCSD.

| Method | Context construction | AMC23 | AIME24 | AIME25 | Math Avg. | KK 4–8 | KK 9 | KK 10 | KK 11 | Logic Avg. |
|--------|----------------------|------:|-------:|-------:|----------:|-------:|-----:|------:|------:|-----------:|
| OPSD | One-sided | 89.4 | 73.3 | 65.8 | 76.2 | 73.4 | **71.0** | **61.0** | 42.0 | 61.9 |
|  | Contrastive | **89.6** | **75.6** | **66.4** | **77.2** | **74.2** | **71.0** | **61.0** | **45.0** | **62.8** |
|  | Δ | +0.2 | +2.3 | +0.6 | +1.0 | +0.8 | 0.0 | 0.0 | +3.0 | +0.9 |
| RLSD | One-sided | 88.9 | 72.5 | 66.1 | 75.8 | 76.0 | **75.0** | **67.0** | **49.0** | 66.8 |
|  | Contrastive | **89.8** | **75.3** | **66.4** | **77.2** | **76.4** | **75.0** | **67.0** | **49.0** | **66.9** |
|  | Δ | +0.9 | +2.8 | +0.3 | +1.4 | +0.4 | 0.0 | 0.0 | 0.0 | +0.1 |
| RLCSD | One-sided | 88.9 | 73.1 | 62.5 | 74.8 | 73.8 | 71.0 | 58.0 | 43.0 | 61.5 |
|  | Contrastive | **90.8** | **76.4** | **68.1** | **78.4** | **77.6** | **76.0** | **68.0** | **51.0** | **68.2** |
|  | Δ | +1.9 | +3.3 | +5.6 | +3.6 | +3.8 | +5.0 | +10.0 | +8.0 | +6.7 |

Math is reported as **mean@12** and Knights & Knaves as **pass@1**, with
KK 4–8 as ID and KK 9–11 as OOD. **Bold** marks the best result within each
method block, including ties.

**`opsd_ectr` — contrast at the distribution level.** OPSD uses a guided
teacher target `softmax((1 + α) ℓ_c − α ℓ_w)`, where ℓ<sub>c</sub> and
ℓ<sub>w</sub> are teacher logits under the correct and incorrect hints.
A soft mask based on the KL divergence between these distributions gates
the per-token distillation loss (Equations 18–19). Figure 6 shows **Qwen3-4B
on Knights & Knaves**: adding contrast curbs entropy growth and stabilizes
training reward.

<p align="center">
  <img src="assets/opsd_ectr_effect.png" width="80%" alt="Figure 6: one-sided versus contrastive OPSD entropy and training reward on Qwen3-4B Knights & Knaves"/>
</p>

**`rlsd_ectr` — contrast at the scalar modulation level.** The contrastive
signal replaces the one-sided teacher–student gap used to modulate
A<sub>ORM</sub>. Figure 7 shows **Qwen3-4B on math**: contrast mitigates
premature response-length shrinkage for RLSD (left) and RLCSD (right).
The right panel compares full RLCSD with its one-sided ablation.

<p align="center">
  <img src="assets/rlsd_ectr_effect.png" width="80%" alt="Figure 7: one-sided versus contrastive response lengths for RLSD (left) and RLCSD (right) on Qwen3-4B math"/>
</p>

These plug-in results are reported only on Qwen3-4B in the paper, and only
those configs ship here (`configs/{math_deepmath,logic_kk}/qwen3_4b_opsd_ectr.yaml`
and `qwen3_4b_rlsd_ectr.yaml`).

### Component ablations and broader analysis

On Qwen3-4B, every component removal in Table 3 reduces both task-family
averages. Removing K-marginalization lowers math / logic averages by
**1.6 / 3.8 points**; allowing the target rollout into the hint pool lowers
them by **1.6 / 4.5 points**. Removing verifier anchoring causes the largest
drop (**2.7 / 5.8 points**), while replacing the two-path loss with a single
global average costs **2.0 / 4.8 points**.

Section 4.5 extends the task-versus-style analysis to cross-model on-policy
distillation. Its teacher comparison suggests that a stronger standalone
teacher can produce a weaker distilled student when the learning signal is
dominated by stylistic differences. Per-token KL rankings offer a diagnostic
for teacher selection; the paper does not directly apply RLCSD's hint-based
contrast to this setting.

## Built on verl

The vendored fork under `third_party/verl/` is based on
[verl](https://github.com/volcengine/verl) ([Sheng et al., 2024](https://arxiv.org/abs/2409.19256)).
RLCSD-specific extensions live in:

- `third_party/verl/verl/trainer/ppo/core_algos.py` — new policy losses
  registered via `@register_policy_loss("rlcsd" | "opsd_ectr" | "rlsd_ectr")`
- `third_party/verl/verl/workers/{actor,utils}/` — minor plumbing for the
  positive/negative teacher batches required by the RLCSD data path

## Citation

If you use this code or the released RLCSD method, please cite:

```bibtex
@article{pan2026rlcsd,
  title={RLCSD: Reinforcement Learning with Contrastive On-Policy Self-Distillation},
  author={Pan, Leyi and Tao, Shuchang and Zhai, Yunpeng and Zhang, Lingzhe and Liu, Zhaoyang and Ding, Bolin and Liu, Aiwei and Wen, Lijie},
  journal={arXiv preprint arXiv:2606.11709},
  year={2026}
}
```

## RLSD-Decay-SFT：专家前缀与 privileged guidance 独立衰减

`method: rlsd_decay_sft` 是独立方法，使用 `configs/run_kim/rlsd_decay_sft.yaml` 和
`scripts/run_kim/rlsd_decay_sft.sh`，由 `src.self_distill_main` 集成训练模块。
它不修改已有 RLSD、GRPO、OPSD 或 RLCSD 的默认行为，目标为
**SFT → SFT + RLSD → RLSD → GRPO**。

### 目标函数与 token 数据流

设问题为 `x`，完整正确专家轨迹的 token IDs 为 `r`，专家前缀比例为 `rho`，
RLSD guidance 系数为 `lambda`。按 token 数取 `k = int(rho * len(r))`，
同一问题的所有 G 条 rollout 共用 `r[:k]`，不能按字符截取。

1. 问题经 chat template 构建后，直接追加专家前缀 IDs，student 仅生成 suffix。
   不把前缀 decode 后重新 tokenize，以免破坏 thinking token、EOS 和边界对齐。
2. verifier 对 `expert_prefix_ids + student_response_ids` 的完整 response 评分，
   仍用原有 group reward 和 GRPO advantage normalization。
3. actor 训练时将完整 response 放在原始问题后，重新计算各 response token 的 log probability。
   `expert_prefix_mask` 只覆盖专家前缀，`student_rollout_mask` 只覆盖生成 suffix；
   两者互斥，问题和 padding 不参与任何一个损失。
4. teacher 复用现有 RLSD privileged template，条件为原始问题、完整 GT solution、
   专家前缀和已生成 suffix history，只为 suffix 提供 sampled-token log probability。
   `privileged_text_source` 与 `correct_privileged_hint_source` 强制为 `gt_cot`，
   不允许以 self rollout 替换 GT。默认 `teacher_mode: snapshot`、
   `teacher_sync_interval: 10`，沿用 KIM RLSD 的 teacher 更新机制；teacher 不参与反向传播。
5. 验证和测试仅使用原始问题，绝不提供专家前缀或 privileged solution。

令 `A` 为原有 GRPO advantage，`log_pi` 为当前 actor 对采样 token 的 log probability，
`old_log_pi` 为 PPO proximal log probability，损失形式为：

```text
delta_t = stop_gradient(teacher_log_pi_t - log_pi_t)
w_t = clip(exp(sign(A_t) * delta_t), 1 - epsilon_w, 1 + epsilon_w)
A'_t = A_t * (1 + lambda * (w_t - 1))
q_t = exp(log_pi_t - old_log_pi_t)
L_RL = mean_suffix(-min(q_t * A'_t, clip(q_t, 1-epsilon, 1+epsilon) * A'_t))
L_SFT = mean_prefix(-log_pi_t)
L = c_sft * L_SFT + c_rl * L_RL
```

实现复用已有 RLSD 的 student probability source、direction-aware 权重与 PPO 语义；
privileged weights 全部 detach。在有效的 `lambda ∈ [0,1]`、`epsilon_w ∈ [0,1)` 下，
调制不改变 advantage 正负方向。默认 `epsilon=0.2`、`epsilon_w=0.2`，vanilla GRPO 的
`clip_ratio`、`clip_ratio_low`、`clip_ratio_high` 同为 `0.2`。
SFT 与 RL 分别按有效 token 归一化；group 重复的专家前缀不能给 SFT 额外 G 倍权重。
默认关闭 actor KL（`use_kl_loss: false`、`kl_loss_coef: 0.0`）、reward KL 和
entropy（`entropy_coeff: 0.0`），无需 reference policy；snapshot teacher 不是 reference policy。

### Schedule、系数与 checkpoint resume

配置显式指定 `total_training_steps: 500`。两条 schedule 使用
`progress = clip((global_step - 1) / max(total_training_steps - 1, 1), 0, 1)`，
首步保持起点，末步达到终点，不使用 epoch、PPO mini-batch 或 optimizer 内部更新次数。
checkpoint resume 使用恢复的 global step，不能重新从零开始衰减；续训应保持总步数和
schedule 配置一致，否则相同 global step 的权重也会改变。

| 字段 | 默认值 | 含义 |
|------|--------|------|
| `expert_prefix_start_ratio` / `expert_prefix_end_ratio` | `1.0` / `0.0` | 前缀比例起点 / 终点 |
| `expert_prefix_decay_start_ratio` / `expert_prefix_decay_end_ratio` | `0.0` / `0.4` | 前缀衰减的训练进度区间 |
| `expert_prefix_decay_type` | `linear` | `linear`、`cosine` 或 `constant` |
| `rlsd_guidance_start` / `rlsd_guidance_end` | `0.5` / `0.0` | guidance 起点 / 终点 |
| `rlsd_guidance_decay_start_ratio` / `rlsd_guidance_decay_end_ratio` | `0.6` / `0.8` | guidance 衰减的训练进度区间 |
| `rlsd_guidance_decay_type` | `linear` | `linear`、`cosine` 或 `constant` |
| `sft_coef_schedule` | `prefix_ratio` | 仅允许 `prefix_ratio` 或 `constant` |
| `rl_coef_schedule` | `inverse_prefix_ratio` | 仅允许 `inverse_prefix_ratio` 或 `constant` |
| `sft_coef` / `rl_coef` | `1.0` / `1.0` | 对应 coefficient schedule 为 `constant` 时使用的常数 |

对起点值 `v0`、终点值 `v1`、衰减区间 `[a,b]`，令
`u = clip((progress-a)/(b-a), 0, 1)`：linear 为 `v0+(v1-v0)*u`，
cosine 为 `v0+(v1-v0)*(1-cos(pi*u))/2`。区间前后分别保持起点和终点；
`constant` 始终保持起点值，不使用终点值。schedule 的比例应在 `[0,1]` 内且区间有序，
非法参数应报错，而不是静默修正。两条 decay schedule 可独立设定。
默认 `c_sft=rho`、`c_rl=1-rho`；切换为 `constant` 后分别使用 `sft_coef`、`rl_coef`，
不是再乘一次 `rho` 或 `1-rho`。默认前 40% 训练步逐渐移除前缀，
60% 至 80% 训练步将 guidance 从 0.5 降至 0，最后 20% 为 GRPO。

### 支持范围与边界行为

- 仅支持**纯文本、单轮（single-turn）**训练，不支持多模态输入或多轮工具对话。
- 必须提供完整、非空且可信的 GT CoT；缺失专家轨迹应直接报错。
- 专家轨迹、带前缀的 rollout prompt、完整 response 或 teacher privileged context
  超过相应长度预算时应明确报错，不可静默截断专家、丢弃 GT 或破坏 token 对齐。
  `max_prompt_length` 仅需容纳原始问题的 chat template；生成时前缀直接追加到 token 输入，
  训练和 verifier 仍将其放在 response 区。`max_completion_length` 需容纳专家前缀与 suffix
  的完整 response，而不是给二者各分配一个完整预算；问题、前缀与 suffix 的总长度还需
  满足 `max_model_len`。默认 1024/8192 沿用 KIM RLSD，长专家轨迹可能需要增大 response 及上下文预算，
  并同步检查模型上下文和 actor/rollout token budgets，或提前过滤数据。
- `rho=1`：纯 SFT，跳过 rollout 和 RLSD teacher forward；默认系数为 SFT=1、RL=0。
- `rho=0, lambda>0`：无专家前缀，按配置的 guidance 权重退化为原有 RLSD。
- `rho=0, lambda=0`：跳过 teacher forward，严格走原有 vanilla GRPO loss。
- 专家 token 绝不参与 policy gradient，suffix token 绝不参与 SFT；真实 EOS 保留监督，
  即使 EOS 与 PAD 使用同一 token ID 也按真实长度而非 ID 区分 padding。
- 任一分支 mask 为空时该分支安全返回 0；全错组或全对组即使 GRPO advantage 为零，
  也不能跳过非空专家前缀的 SFT。长度取整得到空前缀时同样适用空 mask 规则。

日志通过现有 TensorBoard/SwanLab/console/file logger 输出：
`decay/expert_prefix_ratio`、`decay/expert_prefix_length_mean`、`decay/rlsd_guidance_lambda`、
`decay/sft_coef`、`decay/rl_coef`，以及 `actor/sft_loss`、`actor/rlsd_loss`、
`actor/total_loss`、`actor/privileged_gap_mean`、`actor/privileged_weight_mean`、
`actor/privileged_weight_clip_fraction`；长度与组统计为
`response/expert_prefix_length`、`response/student_generated_length`、`response/full_response_length`、
`train/all_wrong_group_ratio`、`train/all_correct_group_ratio`。

### 启动、覆盖与 CPU 检查

新 wrapper 保留现有 `run_kim/rlsd.sh` 的 SSH 转发、环境变量、模型与数据路径约定，
包括默认目标 `10.48.52.28`。显式设置 `TARGET_HOST=localhost` 可避免远程转发。
训练数据默认 `FadePO/data/openr1.1024.8192.hard.parquet`，验证使用 AIME24、AMC23 和 MATH-500。

```bash
TARGET_HOST=localhost MODEL_PATH=/path/to/Qwen2.5-Math-7B DATA_DIR=/path/to/data \
  bash scripts/run_kim/rlsd_decay_sft.sh
```

YAML 的 schedule 字段由 launcher 转发至 `actor_rollout_ref.actor.policy_loss`。
命令行修改 schedule 时使用完整 Hydra 路径和 `+`，不要传未解析的平铺 schedule 参数：

```bash
TARGET_HOST=localhost bash scripts/run_kim/rlsd_decay_sft.sh \
  +actor_rollout_ref.actor.policy_loss.expert_prefix_decay_type=cosine \
  +actor_rollout_ref.actor.policy_loss.sft_coef_schedule=constant \
  +actor_rollout_ref.actor.policy_loss.sft_coef=0.5 \
  trainer.total_training_steps=500

TARGET_HOST=localhost bash scripts/run_kim/rlsd_decay_sft.sh \
  resume_dir=/path/to/checkpoints/experiment/timestamp
```

`resume_dir` 应指向包含 `latest_checkpointed_iteration.txt` 的时间戳运行目录。
以下为 CPU 回归命令，不启动 Ray/vLLM 或 GPU 训练；运行前需已集成对应训练模块及
`tests/test_rlsd_decay_sft.py`，并安装项目依赖：

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=third_party/verl:. \
  python -m pytest -q tests/test_rlsd_decay_sft.py
bash -n scripts/_run_verl.sh scripts/run_kim/rlsd_decay_sft.sh
```

CPU 测试应覆盖上述三种退化的数值一致性、mask 互斥、teacher 无梯度、advantage 符号、
全错组 SFT、空 mask/EOS/padding、超长输入拒绝、schedule resume 和 baseline 不变性。
这些检查不能代替真实 CUDA/FSDP/vLLM 集成验证。
