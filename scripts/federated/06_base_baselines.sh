#!/usr/bin/env bash
# 基础路径的两条基线（经典 FedAvg 二分类 + CWRU 8 客户端真多分类 FedAvg）。
#
# 前置：4090 上的 /etc/cron.d/gpu-night-guard 在白天 07:00-22:00 会 kill 掉任何显存
# ≥100 MiB 的进程（MODE=kill）。需先 `sudo touch /etc/gpu-night-guard.disabled`，
# 或在 22:00-07:00 之间运行。
#
# 用法：bash scripts/federated/06_base_baselines.sh [GPU_B1] [GPU_B2]

set -u
cd "$(dirname "$0")/../.."

GPU1="${1:-0}"
GPU2="${2:-1}"
CONFIG="${CONFIG:-configs/fedcosp/rotatebearing_setting2.json}"
ROUNDS="${ROUNDS:-100}"
SEED="${SEED:-3407}"
export OUTROOT="${OUTROOT:-outputs/base_baselines}"
export LOGDIR="${LOGDIR:-outputs/logs/base_baselines}"
export MAX_ATTEMPTS="${MAX_ATTEMPTS:-40}"
export CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-5}"
mkdir -p "$OUTROOT" "$LOGDIR"

COMMON=(
  --config "$CONFIG"
  --setting Setting2
  --algorithm fedavg
  --rounds "$ROUNDS"
  --local-epochs 1
  --seed "$SEED"
  --patience 0
  --num-workers 2
)

echo "[$(date +%H:%M:%S)] B1 经典 FedAvg 二分类（14 客户端）-> GPU$GPU1"
setsid nohup bash scripts/federated/05_resilient.sh b1_binary_fedavg "$GPU1" \
  "${COMMON[@]}" --target shared \
  > "$LOGDIR/b1_driver.log" 2>&1 < /dev/null &

sleep 5

echo "[$(date +%H:%M:%S)] B2 CWRU-8 多分类 FedAvg（同一 4 类空间）-> GPU$GPU2"
setsid nohup bash scripts/federated/05_resilient.sh b2_cwru8_fedavg "$GPU2" \
  "${COMMON[@]}" --target local \
  --clients Client1,Client2,Client3,Client4,Client5,Client6,Client7,Client8 \
  > "$LOGDIR/b2_driver.log" 2>&1 < /dev/null &

sleep 20
echo ""
echo "已提交，日志在 $LOGDIR/ ，产物在 $OUTROOT/"
echo "查看进度：tail -3 $LOGDIR/b1_binary_fedavg.log $LOGDIR/b2_cwru8_fedavg.log"
