#!/usr/bin/env bash
set -euo pipefail

TARGET_IP="${TARGET_IP:-10.48.52.28}"
INPUT_DIR="${INPUT_DIR:-/mmu_vlm_hdd/zhangliting/kai-verl-fade/RLCSD/checkpoints/rlsd-qwen2.5-math-7b/20261129.130414}"
CKPT_NAME="${CKPT_NAME:-global_step_185}"
SSH_CONFIG_PATH="${SSH_CONFIG:-/etc/kml/ssh/ssh_config}"

SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
ROOT=$(dirname "$SCRIPT_DIR")
ROOT_PARENT=$(dirname "$ROOT")
PYTHON_BIN="${PYTHON_BIN:-$ROOT_PARENT/miniconda3/envs/rlcsd/bin/python}"
BASE_MODEL="${BASE_MODEL:-$ROOT_PARENT/llm/Qwen2.5-Math-7B}"
IS_LOCAL=false
LOCAL_IPS=$(hostname -I 2>/dev/null || true)
if [[ "$TARGET_IP" == "localhost" || "$TARGET_IP" == "127.0.0.1" || " $LOCAL_IPS " == *" $TARGET_IP "* ]]; then
    IS_LOCAL=true
fi
SSH_OPTIONS=(-o BatchMode=yes -o ConnectTimeout=10 -o ConnectionAttempts=1)
if [[ -f "$SSH_CONFIG_PATH" ]]; then
    SSH_OPTIONS+=(-F "$SSH_CONFIG_PATH")
elif [[ -n ${SSH_CONFIG:-} ]]; then
    printf '错误：SSH 配置不存在：%s\n' "$SSH_CONFIG_PATH" >&2
    exit 1
fi
if [[ -n ${SSH_PORT:-} ]]; then
    SSH_OPTIONS+=(-p "$SSH_PORT")
fi
if [[ "$IS_LOCAL" == false ]] && ! ssh "${SSH_OPTIONS[@]}" -- "$TARGET_IP" true; then
    printf '错误：无法连接目标机器 %s，请检查 SSH 配置、端口及免密登录。\n' "$TARGET_IP" >&2
    exit 1
fi
run_target() {
    if [[ "$IS_LOCAL" == true ]]; then
        bash -s -- "$ROOT" "$INPUT_DIR" "$CKPT_NAME" "$PYTHON_BIN" "$BASE_MODEL"
    else
        local remote_command
        printf -v remote_command 'bash -s -- %q %q %q %q %q' "$ROOT" "$INPUT_DIR" "$CKPT_NAME" "$PYTHON_BIN" "$BASE_MODEL"
        ssh "${SSH_OPTIONS[@]}" -- "$TARGET_IP" "$remote_command"
    fi
}
printf '目标机器：%s，执行方式：%s\n' "$TARGET_IP" "$([[ "$IS_LOCAL" == true ]] && printf '本机' || printf 'SSH')"
run_target <<'EOF'
set -euo pipefail
ROOT="$1"
INPUT_DIR="$2"
CKPT_NAME="$3"
PYTHON_BIN="$4"
BASE_MODEL="$5"
ACTOR_DIR="$INPUT_DIR/$CKPT_NAME/actor"
OUTPUT_DIR="$INPUT_DIR/${CKPT_NAME}_hf"
MERGER="$ROOT/evaluation_kim/merge_fsdp_to_hf.py"
shopt -s nullglob
shards=("$ACTOR_DIR"/model_world_size_*_rank_*.pt)
if (( ${#shards[@]} == 0 )); then
    printf '错误：未找到 FSDP 模型分片：%s\n' "$ACTOR_DIR" >&2
    exit 1
fi
shard_name=$(basename "${shards[0]}")
if [[ ! "$shard_name" =~ ^model_world_size_([0-9]+)_rank_([0-9]+)\.pt$ ]]; then
    printf '错误：无效的分片名称：%s\n' "$shard_name" >&2
    exit 1
fi
WORLD_SIZE="${BASH_REMATCH[1]}"
if (( WORLD_SIZE < 1 )); then
    printf '错误：无效的 GPU 数量：%s\n' "$WORLD_SIZE" >&2
    exit 1
fi
if [[ -e "$OUTPUT_DIR" ]]; then
    printf '错误：输出目录已存在：%s\n' "$OUTPUT_DIR" >&2
    exit 1
fi
if [[ ! -f "$MERGER" ]]; then
    printf '错误：目标机器上未找到转换程序：%s\n' "$MERGER" >&2
    exit 1
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
    printf '错误：目标机器上 Python 不存在或不可执行：%s\n' "$PYTHON_BIN" >&2
    exit 1
fi
if [[ ! -d "$BASE_MODEL" ]]; then
    printf '错误：目标机器上基础模型不存在：%s\n' "$BASE_MODEL" >&2
    exit 1
fi
export PYTHONPATH="$ROOT/third_party/verl:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((WORLD_SIZE - 1)))
printf '输入路径：%s\n输出路径：%s\n基础模型：%s\nGPU 数量：%s\nPython：%s\n' "$ACTOR_DIR" "$OUTPUT_DIR" "$BASE_MODEL" "$WORLD_SIZE" "$PYTHON_BIN"
"$PYTHON_BIN" "$MERGER" \
    --ckpt "$ACTOR_DIR" \
    --base-model "$BASE_MODEL" \
    --output-dir "$OUTPUT_DIR" \
    --num-gpus "$WORLD_SIZE" \
    --ray-address local
printf '转换完成：%s\n' "$OUTPUT_DIR"
EOF
