#!/usr/bin/env bash
# 100 轮协议 v2：不增加 local_epochs（le2 实测更差 => 客户端漂移），改用学习率让 100 轮收敛
#
# 证据（2026-11-23，TRAIN 均衡 + VAL/TEST 自然，FedBN）：
#   shared_only 100 轮 le1 lr1e-3 = 0.9050（best round 64，未收敛）
#   shared_only 200 轮 le1 lr1e-3 = 0.9500（best round 177）
#   full 100 轮 le2 lr1e-3 = 0.8798（比 le1 的 0.9004 更差 => 本地步数不是解）
# 因此本轮只动学习率：100 轮、le=1、lr in {2e-3, 3e-3}。
set -euo pipefail
cd "$(dirname "$0")/../.."
export PY="${PY:-python}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export FEDCOSP_DATA_ROOT="${FEDCOSP_DATA_ROOT:-/home/fwl/Project/dataset/RotateBearing}"
mkdir -p "$TMPDIR" outputs/v2/p100lr

CONFIG="${CONFIG:-configs/v2/balancedtrain_setting2.json}"
SEED="${SEED:-3407}"

run_one() {
  local name="$1"; local gpu="$2"; shift 2
  echo "[$(date +%H:%M:%S)] START ${name} (${gpu})"
  "$PY" -m v2.pipeline --config "$CONFIG" --rounds 100 --local-epochs 1 \
        --seed "$SEED" --patience 20 --device "$gpu" --out "outputs/v2/p100lr/${name}" "$@" \
        > "outputs/v2/p100lr/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

chain_a() {
  run_one shared_lr2e3_100 cuda:3 --mode shared_only --learning-rate 0.002
  run_one shared_lr3e3_100 cuda:3 --mode shared_only --learning-rate 0.003
  echo CHAIN_A_DONE
}
chain_b() {
  run_one coarse_lr2e3_100 cuda:0 --mode full --no-pem --learning-rate 0.002
  run_one full_lr2e3_100   cuda:0 --mode full --learning-rate 0.002
  echo CHAIN_B_DONE
}

chain_a &
chain_b &
wait
echo PROTOCOL100_LR_DONE
