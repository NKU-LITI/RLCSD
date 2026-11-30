#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
SCRIPT_DIR=$(dirname -- "$SCRIPT_PATH")
RLCSD_ROOT=${RLCSD_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
EVAL_RESOURCE_ROOT=${EVAL_RESOURCE_ROOT:-$(dirname -- "$RLCSD_ROOT")/FadePO}
TARGET_IP=${TARGET_IP:-10.48.49.209}
TARGET_HOST=${TARGET_HOST:-$TARGET_IP}
TARGET_ROLE=${TARGET_ROLE:-worker-1}
POD_LIST=/etc/kml/ssh_configmap/pod_list
if [[ -z ${TARGET_HOST:-} ]]; then
    if [[ -f "$POD_LIST" ]]; then
        TARGET_HOST=$(awk -v role="$TARGET_ROLE" '$1 ~ ("(^|-)" role "$") { print $3; count++ } END { if (count != 1) exit 1 }' "$POD_LIST") || {
            printf '平台名单中目标角色 %s 必须唯一。\n' "$TARGET_ROLE" >&2
            exit 1
        }
    else
        TARGET_HOST=$(hostname)
    fi
fi
[[ -n "$TARGET_HOST" ]] || { printf '目标主机为空。\n' >&2; exit 1; }
LOCAL_HOST=$(hostname)
LOCAL_FQDN=$(hostname -f 2>/dev/null || true)
LOCAL_IPS=$(hostname -I)
TARGET_NAMES=("$TARGET_HOST")
if [[ -f "$POD_LIST" ]]; then
    while read -r POD_NAME POD_HOST POD_IP POD_UID || [[ -n "$POD_NAME" ]]; do
        if [[ "$TARGET_HOST" == "$POD_NAME" || "$TARGET_HOST" == "$POD_HOST" || "$TARGET_HOST" == "$POD_IP" ]]; then
            TARGET_NAMES+=("$POD_NAME" "$POD_HOST" "$POD_IP")
        fi
    done < "$POD_LIST"
fi
IS_LOCAL=0
read -r -a LOCAL_ADDRESSES <<< "$LOCAL_IPS"
for TARGET_NAME in "${TARGET_NAMES[@]}"; do
    [[ -n "$TARGET_NAME" ]] || continue
    if [[ "$TARGET_NAME" == "$LOCAL_HOST" || "$TARGET_NAME" == "$LOCAL_FQDN" || "$TARGET_NAME" == localhost || "$TARGET_NAME" == 127.0.0.1 || "$TARGET_NAME" == ::1 ]]; then
        IS_LOCAL=1
    fi
    for LOCAL_IP in "${LOCAL_ADDRESSES[@]}"; do
        [[ "$TARGET_NAME" != "$LOCAL_IP" ]] || IS_LOCAL=1
    done
done
if [[ "$IS_LOCAL" != 1 ]]; then
    [[ ${REMOTE_LAUNCH:-0} != 1 ]] || { printf '远程目标不是本机，拒绝重复转发。\n' >&2; exit 1; }
    SSH_OPTIONS=(-o BatchMode=yes -o ConnectTimeout=10)
    SSH_CONFIG_PATH=${SSH_CONFIG:-/etc/kml/ssh/ssh_config}
    if [[ -f "$SSH_CONFIG_PATH" ]]; then
        SSH_OPTIONS+=(-F "$SSH_CONFIG_PATH")
    elif [[ -n ${SSH_CONFIG:-} ]]; then
        printf 'SSH 配置不存在：%s\n' "$SSH_CONFIG_PATH" >&2
        exit 1
    fi
    [[ -z ${SSH_PORT:-} ]] || SSH_OPTIONS+=(-p "$SSH_PORT")
    REMOTE_COMMAND='env REMOTE_LAUNCH=1'
    for ENV_NAME in RLCSD_ROOT EVAL_RESOURCE_ROOT CONDA_HOME CONDA_ENV PYTHON_BIN TARGET_IP TARGET_HOST TARGET_ROLE CKPT DEEPMATH_DIR EVALUATION_MODULE_DIR OUTPUT_ROOT DATASETS DATA_DIR ARC_DATA_FILE AIME26_DATA_FILE AIME26_REVISION SEED TP_SIZE EVAL_WORKERS GPU_MEMORY_UTILIZATION CUDA_DEVICES CUDA_VISIBLE_DEVICES MAX_MODEL_LEN CHECK_ONLY PYTHONUNBUFFERED VLLM_ATTENTION_BACKEND VLLM_USE_V1 HF_ENDPOINT HF_HOME HF_HUB_OFFLINE HF_DATASETS_OFFLINE; do
        if [[ -v "$ENV_NAME" ]]; then
            printf -v ENV_ARGUMENT ' %q' "$ENV_NAME=${!ENV_NAME}"
            REMOTE_COMMAND+="$ENV_ARGUMENT"
        fi
    done
    printf -v SCRIPT_COMMAND ' bash %q' "$SCRIPT_PATH"
    REMOTE_COMMAND+="$SCRIPT_COMMAND"
    printf '转到目标 %s 执行评估。\n' "$TARGET_HOST"
    exec ssh "${SSH_OPTIONS[@]}" -- "$TARGET_HOST" "$REMOTE_COMMAND"
fi
(( $# == 0 )) || { printf '请使用环境变量配置评估，不接受位置参数。\n' >&2; exit 2; }
ROOT=${RLCSD_ROOT:-$(cd -- "$(dirname -- "$SCRIPT_PATH")/.." && pwd)}
ROOT=$(cd -- "$ROOT" && pwd)
export RLCSD_ROOT="$ROOT"
ROOT_PARENT=$(dirname -- "$ROOT")
EVAL_RESOURCE_ROOT=${EVAL_RESOURCE_ROOT:-$ROOT_PARENT/FadePO}
CONDA_HOME=${CONDA_HOME:-$ROOT_PARENT/miniconda3}
CONDA_ENV=${CONDA_ENV:-deepmath-hpt}
PYTHON_BIN=${PYTHON_BIN:-$CONDA_HOME/envs/$CONDA_ENV/bin/python}
[[ "$PYTHON_BIN" == /* && -x "$PYTHON_BIN" ]] || { printf 'Python 不存在或不是可执行绝对路径：%s\n' "$PYTHON_BIN" >&2; exit 2; }
export CKPT=${CKPT:-$ROOT/checkpoints/rlsd-qwen2.5-math-7b/20261129.130414/global_step_185_hf}
export DEEPMATH_DIR=${DEEPMATH_DIR:-$EVAL_RESOURCE_ROOT/.cache/hpt_eval/DeepMath}
export EVALUATION_MODULE_DIR=${EVALUATION_MODULE_DIR:-$EVAL_RESOURCE_ROOT}
export SEED=${SEED:-5}
export MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
# Training checkpoints: <experiment>/<timestamp>/global_step_<step>_hf.
# Name evaluation outputs after the training run, e.g. rlsd-qwen2.5-math-7b-20261129.130414.
if [[ -z ${OUTPUT_ROOT:-} ]]; then
    CKPT_PARENT=$(dirname -- "${CKPT%/}")
    RUN_TIMESTAMP=$(basename -- "$CKPT_PARENT")
    if [[ "$RUN_TIMESTAMP" =~ ^[0-9]{8}\.[0-9]{6}$ ]]; then
        OUTPUT_NAME="$(basename -- "$(dirname -- "$CKPT_PARENT")")-${RUN_TIMESTAMP}"
    else
        OUTPUT_NAME=$(basename -- "${CKPT%/}")
    fi
    OUTPUT_ROOT="$ROOT/evaluation_outputs_kim/$OUTPUT_NAME"
fi
export OUTPUT_ROOT
export DATASETS=${DATASETS:-aime24 aime25 aime26 amc math500 minerva olympiad arc_c gpqa}
export DATA_DIR=${DATA_DIR:-$EVAL_RESOURCE_ROOT/data/SRFT-data}
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export ARC_DATA_FILE=${ARC_DATA_FILE:-$DATA_DIR/valid.arc_c.parquet}
export TP_SIZE=${TP_SIZE:-2}
export GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.7}
export CUDA_VISIBLE_DEVICES=${CUDA_DEVICES:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_ENABLE_V1_MULTIPROCESSING=${VLLM_ENABLE_V1_MULTIPROCESSING:-0}
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export VLLM_USE_V1=${VLLM_USE_V1:-0}
export VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD:-spawn}
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
unset TRITON_PTXAS_PATH
read -r -a gpu_devices <<< "${CUDA_VISIBLE_DEVICES//,/ }"
[[ "$TP_SIZE" =~ ^[1-9][0-9]*$ ]] && (( ${#gpu_devices[@]} >= TP_SIZE )) || {
    printf 'TP_SIZE 必须为正整数且不超过可见 GPU 数量。\n' >&2
    exit 2
}
declare -A seen_gpus=()
for gpu in "${gpu_devices[@]}"; do
    [[ -z ${seen_gpus[$gpu]:-} ]] || { printf 'GPU 重复：%s\n' "$gpu" >&2; exit 2; }
    seen_gpus[$gpu]=1
done
read -r -a selected_datasets <<< "$DATASETS"
MAX_WORKERS=$(( ${#gpu_devices[@]} / TP_SIZE ))
EVAL_WORKERS=${EVAL_WORKERS:-$MAX_WORKERS}
[[ "$EVAL_WORKERS" =~ ^[1-9][0-9]*$ ]] && (( EVAL_WORKERS <= MAX_WORKERS )) || {
    printf 'EVAL_WORKERS 必须为 1 到 %s 之间的整数。\n' "$MAX_WORKERS" >&2
    exit 2
}
if (( EVAL_WORKERS > ${#selected_datasets[@]} )); then
    EVAL_WORKERS=${#selected_datasets[@]}
fi
printf '目标 %s，Python %s，模型 %s。\n' "$TARGET_HOST" "$PYTHON_BIN" "$CKPT"
printf '开始预检，完成后使用 %s 路并行，每路 TP_SIZE=%s。\n' "$EVAL_WORKERS" "$TP_SIZE"
"$PYTHON_BIN" "$ROOT/evaluation_kim/deepmath_eval.py" --check
[[ ${CHECK_ONLY:-0} != 1 ]] || exit 0
for required_command in setsid flock tee; do
    command -v "$required_command" >/dev/null || { printf '缺少命令：%s\n' "$required_command" >&2; exit 2; }
done
mkdir -p "$OUTPUT_ROOT/logs"
exec {LOCK_FD}>"$OUTPUT_ROOT/.evaluation.lock"
flock -n "$LOCK_FD" || { printf '该输出目录已有评估任务：%s\n' "$OUTPUT_ROOT" >&2; exit 2; }
declare -A benchmark_weights=([amc]=2656 [arc_c]=1172 [aime24]=960 [aime25]=960 [aime26]=960 [olympiad]=675 [math500]=500 [minerva]=272 [gpqa]=198)
worker_loads=()
worker_datasets=()
worker_gpus=()
for (( worker=0; worker<EVAL_WORKERS; worker++ )); do
    worker_loads+=(0)
    worker_datasets+=("")
    devices=("${gpu_devices[@]:worker*TP_SIZE:TP_SIZE}")
    printf -v device_list '%s,' "${devices[@]}"
    worker_gpus+=("${device_list%,}")
done
pending_datasets=("${selected_datasets[@]}")
while (( ${#pending_datasets[@]} > 0 )); do
    largest=0
    for (( index=1; index<${#pending_datasets[@]}; index++ )); do
        if (( ${benchmark_weights[${pending_datasets[index]}]:-1} > ${benchmark_weights[${pending_datasets[largest]}]:-1} )); then
            largest=$index
        fi
    done
    benchmark=${pending_datasets[largest]}
    pending_datasets=("${pending_datasets[@]:0:largest}" "${pending_datasets[@]:largest+1}")
    lightest=0
    for (( worker=1; worker<EVAL_WORKERS; worker++ )); do
        if (( worker_loads[worker] < worker_loads[lightest] )); then
            lightest=$worker
        fi
    done
    worker_datasets[lightest]+=" $benchmark"
    worker_loads[lightest]=$(( worker_loads[lightest] + ${benchmark_weights[$benchmark]:-1} ))
done
worker_pids=()
cleanup_workers() {
    trap - INT TERM HUP
    for pid in "${worker_pids[@]}"; do
        kill -TERM -- "-$pid" 2>/dev/null || true
    done
    for pid in "${worker_pids[@]}"; do
        wait "$pid" 2>/dev/null || true
    done
}
trap 'cleanup_workers; exit 130' INT
trap 'cleanup_workers; exit 143' TERM
trap 'cleanup_workers; exit 129' HUP
for (( worker=0; worker<EVAL_WORKERS; worker++ )); do
    printf '评估路 %s，GPU %s，数据集%s，日志 %s/logs/worker_%s.log。\n' "$worker" "${worker_gpus[worker]}" "${worker_datasets[worker]}" "$OUTPUT_ROOT" "$worker"
    read -r -a assigned_datasets <<< "${worker_datasets[worker]}"
    setsid bash -c '
        set -euo pipefail
        python_bin=$1
        script=$2
        export CUDA_VISIBLE_DEVICES=$3
        log=$4
        shift 4
        for benchmark in "$@"; do
            printf "GPU %s 开始评估 %s。\n" "$CUDA_VISIBLE_DEVICES" "$benchmark"
            "$python_bin" "$script" --benchmark "$benchmark"
            printf "GPU %s 完成评估 %s。\n" "$CUDA_VISIBLE_DEVICES" "$benchmark"
        done 2>&1 | tee "$log"
    ' bash "$PYTHON_BIN" "$ROOT/evaluation_kim/deepmath_eval.py" "${worker_gpus[worker]}" "$OUTPUT_ROOT/logs/worker_$worker.log" "${assigned_datasets[@]}" &
    worker_pids+=("$!")
done
failed=0
for (( worker=0; worker<${#worker_pids[@]}; worker++ )); do
    if wait "${worker_pids[worker]}"; then
        printf '评估路 %s 全部完成。\n' "$worker"
    else
        status=$?
        printf '评估路 %s 失败，退出码 %s，请检查 %s/logs/worker_%s.log。\n' "$worker" "$status" "$OUTPUT_ROOT" "$worker" >&2
        failed=1
    fi
done
trap - INT TERM HUP
(( failed == 0 )) || exit 1
"$PYTHON_BIN" "$ROOT/evaluation_kim/deepmath_eval.py" --summarize
