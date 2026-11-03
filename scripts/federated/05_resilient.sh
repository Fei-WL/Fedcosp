#!/usr/bin/env bash
# 基础路径（run_federated.py）的抗中断启动器：每 5 轮落断点，被杀后自动续跑。
#
# 用法：bash scripts/federated/05_resilient.sh <名字> <GPU> [run_federated.py 的其余参数...]
# 例：  bash scripts/federated/05_resilient.sh b1_binary_fedavg 0 \
#         --config configs/fedcosp/rotatebearing_setting2.json --setting Setting2 \
#         --algorithm fedavg --target shared --rounds 100
set -u
cd "$(dirname "$0")/../.."

PY="${PY:-python}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-40}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-5}"
NAME="${1:?需要名字}"
GPU="${2:?需要 GPU}"
shift 2

OUTROOT="${OUTROOT:-outputs/base_baselines}"
LOGDIR="${LOGDIR:-outputs/logs/base_baselines}"
TMP_ROOT="${TMPDIR:-/tmp}"
mkdir -p "$OUTROOT/$NAME" "$LOGDIR" "$TMP_ROOT"
LATEST="$OUTROOT/$NAME/latest.pt"
LOG="$LOGDIR/$NAME.log"
: > "$LOG"

EXTRA=()
if [ -n "${FEDCOSP_DATA_ROOT:-}" ]; then EXTRA+=(--root "$FEDCOSP_DATA_ROOT"); fi
if [ -n "${FEDCOSP_BASE_DIR:-}" ]; then EXTRA+=(--base-dir "$FEDCOSP_BASE_DIR"); fi
if [ -n "${FEDCOSP_MODEL_PATH:-}" ]; then EXTRA+=(--model-path "$FEDCOSP_MODEL_PATH"); fi

for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
  echo "[$(date +%H:%M:%S)] 第 $attempt 次尝试：$NAME" | tee -a "$LOG"
  CUDA_VISIBLE_DEVICES="$GPU" TMPDIR="$TMP_ROOT" PYTHONIOENCODING=utf-8 \
    "$PY" -u run_federated.py \
      --resume "$LATEST" \
      --checkpoint-every "$CHECKPOINT_EVERY" \
      --output-dir "$OUTROOT/$NAME" \
      "${EXTRA[@]}" \
      "$@" >> "$LOG" 2>&1
  status=$?
  if [ "$status" -eq 0 ]; then
    echo "[$(date +%H:%M:%S)] $NAME 正常结束（第 $attempt 次尝试）" | tee -a "$LOG"
    exit 0
  fi
  echo "[$(date +%H:%M:%S)] 第 $attempt 次异常退出（status=$status），重试" | tee -a "$LOG"
  sleep 15
done

echo "[$(date +%H:%M:%S)] $NAME 连续 $MAX_ATTEMPTS 次失败，放弃" | tee -a "$LOG"
exit 1
