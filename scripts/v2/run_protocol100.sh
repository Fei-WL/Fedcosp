#!/usr/bin/env bash
# 统一 100 轮协议（固定"轮数=100"，把每轮步数提上去）
#
# 背景：每客户端 TRAIN 1,100 条 / batch 64 => 每 epoch 仅 ~17 步。local_epochs=1 时
# 100 轮只有 ~1,700 步，CNN 明显欠训练（shared 在 200 轮时 best round=177）。
# 所以不改轮数，改 local_epochs：le=3 时 100 轮 ≈ 5,100 步，和 200 轮 le=1 的 3,400 步同量级。
#
# 两条链并行（GPU3 / GPU0，各约 800 MB）：
#   A: local_le3_100 -> shared_le3_100 -> full_le3_100
#   B: coarse_le3_100 -> full_le3_m3_100
set -euo pipefail
cd "$(dirname "$0")/../.."
export PY="${PY:-python}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export FEDCOSP_DATA_ROOT="${FEDCOSP_DATA_ROOT:-/home/fwl/Project/dataset/RotateBearing}"
mkdir -p "$TMPDIR" outputs/v2/p100

CONFIG="${CONFIG:-configs/v2/balancedtrain_setting2.json}"
SEED="${SEED:-3407}"
ROUNDS=100
LE=3

run_one() {
  local name="$1"; local gpu="$2"; shift 2
  echo "[$(date +%H:%M:%S)] START ${name} (${gpu})"
  "$PY" -m v2.pipeline --config "$CONFIG" --rounds "$ROUNDS" --local-epochs "$LE" \
        --seed "$SEED" --patience 20 --device "$gpu" --out "outputs/v2/p100/${name}" "$@" \
        > "outputs/v2/p100/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

chain_a() {
  run_one local_le3_100  cuda:3 --mode local_only
  run_one shared_le3_100 cuda:3 --mode shared_only
  run_one full_le3_100   cuda:3 --mode full
  echo CHAIN_A_DONE
}
chain_b() {
  run_one coarse_le3_100  cuda:0 --mode full --no-pem
  run_one full_le3_m3_100 cuda:0 --mode full --slots 3
  echo CHAIN_B_DONE
}

chain_a &
chain_b &
wait
echo PROTOCOL100_DONE
