#!/usr/bin/env bash
set -eo pipefail
ALGORITHM=GRPO_LUFFY
# Set TARGET_HOST=localhost to run here, or an IP/hostname to select a node.
# Otherwise resolve TARGET_ROLE from the KIM pod list.
TARGET_HOST=${TARGET_HOST:-10.48.49.209}
TARGET_ROLE=${TARGET_ROLE:-launcher-0}
SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
POD_LIST=/etc/kml/ssh_configmap/pod_list
if [[ -z ${TARGET_HOST:-} ]]; then
    if [[ -f "$POD_LIST" ]]; then
        TARGET_HOST=$(awk -v role="$TARGET_ROLE" '$1 ~ ("(^|-)" role "$") { print $3; count++ } END { if (count != 1) exit 1 }' "$POD_LIST") || { printf '%s：平台名单中目标角色 %s 必须唯一。\n' "$ALGORITHM" "$TARGET_ROLE" >&2; exit 1; }
    else
        TARGET_HOST=$(hostname)
    fi
fi
LOCAL_HOST=$(hostname)
LOCAL_IPS=$(hostname -I)
IS_LOCAL=0
[[ "$TARGET_HOST" == "$LOCAL_HOST" || "$TARGET_HOST" == localhost || "$TARGET_HOST" == 127.0.0.1 ]] && IS_LOCAL=1
for LOCAL_IP in $LOCAL_IPS; do [[ "$TARGET_HOST" != "$LOCAL_IP" ]] || IS_LOCAL=1; done
if [[ "$IS_LOCAL" != 1 ]]; then
    [[ ${REMOTE_LAUNCH:-0} != 1 ]] || { printf '%s：拒绝重复远程转发。\n' "$ALGORITHM" >&2; exit 1; }
    SSH_OPTIONS=(-o BatchMode=yes -o ConnectTimeout=10)
    SSH_CONFIG_PATH=${SSH_CONFIG:-/etc/kml/ssh/ssh_config}
    [[ ! -f "$SSH_CONFIG_PATH" ]] || SSH_OPTIONS+=(-F "$SSH_CONFIG_PATH")
    REMOTE_COMMAND='env REMOTE_LAUNCH=1'
    for ENV_NAME in RLCSD_ROOT CONDA_HOME CONDA_ENV PYTHON_BIN TARGET_HOST TARGET_ROLE CUDA_VISIBLE_DEVICES MODEL MODEL_PATH DATA_DIR TRAIN_FILE TEST_FILE N_GPUS_PER_NODE LR EXP_NAME OUTPUT_DIR; do
        if [[ -v "$ENV_NAME" ]]; then printf -v ENV_ARGUMENT ' %q' "$ENV_NAME=${!ENV_NAME}"; REMOTE_COMMAND+="$ENV_ARGUMENT"; fi
    done
    printf -v SCRIPT_COMMAND ' bash %q' "$SCRIPT_PATH"
    REMOTE_COMMAND+="$SCRIPT_COMMAND"
    if (( $# > 0 )); then printf -v SCRIPT_ARGS ' %q' "$@"; REMOTE_COMMAND+="$SCRIPT_ARGS"; fi
    exec ssh "${SSH_OPTIONS[@]}" -- "$TARGET_HOST" "$REMOTE_COMMAND"
fi
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${RLCSD_ROOT:-$(cd -- "$SCRIPT_DIR/../.." && pwd)}
ROOT_PARENT=$(dirname -- "$ROOT")
CONDA_HOME=${CONDA_HOME:-$ROOT_PARENT/miniconda3}
CONDA_ENV=${CONDA_ENV:-rlcsd}
PYTHON_BIN=${PYTHON_BIN:-$CONDA_HOME/envs/$CONDA_ENV/bin/python}
[[ -x "$PYTHON_BIN" ]] || { printf 'Python 不存在或不可执行：%s\n' "$PYTHON_BIN" >&2; exit 1; }
export PATH="$(dirname -- "$PYTHON_BIN"):$PATH"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export WANDB_MODE=${WANDB_MODE:-offline}
MODEL=${MODEL:-Qwen2.5-Math-7B}
MODEL_PATH=${MODEL_PATH:-$ROOT_PARENT/llm/$MODEL}
DATA_DIR=${DATA_DIR:-$ROOT_PARENT/FadePO/data}
TRAIN_FILE=${TRAIN_FILE:-$DATA_DIR/openr1.1024.8192.hard.parquet}
TEST_FILE=${TEST_FILE:-"[$DATA_DIR/AIME24/test.parquet,$DATA_DIR/AMC23/test.parquet,$DATA_DIR/MATH-500/test.parquet]"}
N_GPUS_PER_NODE=${N_GPUS_PER_NODE:-8}
LR=${LR:-5e-6}
EXP_NAME=${EXP_NAME:-grpo_luffy-qwen2.5-math-7b}
OUTPUT_DIR=${OUTPUT_DIR:-$ROOT/checkpoints/$EXP_NAME}
exec bash "$ROOT/scripts/_run_verl.sh" "$ROOT/configs/run_kim/grpo_luffy.yaml" +ray_kwargs.ray_init.address=local trainer.total_epochs=1 trainer.total_training_steps=null model_path="$MODEL_PATH" train_files="$TRAIN_FILE" val_files="$TEST_FILE" learning_rate="$LR" n_gpus_per_node="$N_GPUS_PER_NODE" experiment_name="$EXP_NAME" output_dir="$OUTPUT_DIR" "$@"
