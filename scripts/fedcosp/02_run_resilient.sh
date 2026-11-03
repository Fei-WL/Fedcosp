#!/usr/bin/env bash
# 抗中断地跑一个 100 轮确认任务：每 5 轮落断点，被杀后自动接着跑。
#
# 用法：bash scripts/fedcosp/02_run_resilient.sh <run名> <GPU> [额外 --set 参数...]
# 例：  bash scripts/fedcosp/02_run_resilient.sh f0a_prime 0 \
#         --set federated.algorithm=local_only --set fedcosp.loss_weights.coarse=0 ...
#
# 为什么需要：4090 上实测长任务会被外部 SIGKILL（两次约 15 分钟被杀，无 traceback）。
# 断点 + 重启让单次被杀的损失不超过 5 轮（约 8 分钟）。
set -u
cd "$(dirname "$0")/../.."

PY="${PY:-python}"
CONFIG="${CONFIG:-configs/fedcosp/rotatebearing_fedcosp_setting2.json}"
ROUNDS="${ROUNDS:-100}"
SEED="${SEED:-3407}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-30}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-5}"

NAME="${1:?需要 run 名}"
GPU="${2:?需要 GPU 编号}"
shift 2

OUTROOT="${OUTROOT:-outputs/confirm}"
LOGDIR="${LOGDIR:-outputs/logs/fedcosp_confirm}"
TMP_ROOT="${TMPDIR:-/tmp}"
mkdir -p "$OUTROOT" "$LOGDIR" "$TMP_ROOT"
OUT="$OUTROOT/$NAME"
LATEST="$OUT/latest.pt"
LOG="$LOGDIR/$NAME.log"

EXTRA=()
if [ -n "${FEDCOSP_DATA_ROOT:-}" ]; then EXTRA+=(--root "$FEDCOSP_DATA_ROOT"); fi
if [ -n "${FEDCOSP_BASE_DIR:-}" ]; then EXTRA+=(--base-dir "$FEDCOSP_BASE_DIR"); fi
if [ -n "${FEDCOSP_MODEL_PATH:-}" ]; then EXTRA+=(--set "model.path=$FEDCOSP_MODEL_PATH"); fi

mkdir -p "$OUT"
: > "$LOG"

for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
  echo "[$(date +%H:%M:%S)] 第 $attempt 次尝试：$NAME（断点 $LATEST）" | tee -a "$LOG"
  CUDA_VISIBLE_DEVICES="$GPU" TMPDIR="$TMP_ROOT" PYTHONIOENCODING=utf-8 \
    "$PY" -u run_fedcosp.py \
      --config "$CONFIG" \
      --rounds "$ROUNDS" \
      --seed "$SEED" \
      --resume "$LATEST" \
      --checkpoint-every "$CHECKPOINT_EVERY" \
      --output-dir "$OUT" \
      "${EXTRA[@]}" \
      "$@" >> "$LOG" 2>&1
  status=$?
  if [ "$status" -eq 0 ]; then
    echo "[$(date +%H:%M:%S)] $NAME 正常结束（第 $attempt 次尝试）" | tee -a "$LOG"
    exit 0
  fi
  echo "[$(date +%H:%M:%S)] 第 $attempt 次尝试异常退出（status=$status），断点存在=$([ -f "$LATEST" ] && echo yes || echo no)，重试" | tee -a "$LOG"
  sleep 15
done

echo "[$(date +%H:%M:%S)] $NAME 连续 $MAX_ATTEMPTS 次失败，放弃" | tee -a "$LOG"
exit 1
