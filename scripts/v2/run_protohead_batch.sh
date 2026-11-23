#!/usr/bin/env bash
# 第三轮：把原型模块从"共享空间上的损失"改成"独立共享投影头 + 独立槽位空间"
#
# 诊断（200 轮 le1 lr1e-3，FedBN，自然 TEST）：
#   shared 0.9500 / worst 0.8034   <- 基线
#   coarse 0.9256 / 0.5940         <- 加 coarse 损失就掉
#   alignonly 0.9121 / 0.6174      <- 只加 align 也掉
#   lowlam 0.9105 / 0.6328
#   M=3 0.9296 / 0.7235            <- 槽位少一点最好，但仍低于基线
# 结论：原型目标与 fine 分类在**同一个 shared_projection 空间**里互相拉扯，且最差客户端受损最大。
# 本轮把原型模块放到独立 head（prototype_head，共享、聚合），fine 分支照旧用 shared_projection；
# 另加 FedProx 作为"减少客户端漂移"的常规手段（漂移正是最差客户端掉分的原因之一）。
set -euo pipefail
cd "$(dirname "$0")/../.."
export PY="${PY:-python}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export FEDCOSP_DATA_ROOT="${FEDCOSP_DATA_ROOT:-/home/fwl/Project/dataset/RotateBearing}"
mkdir -p "$TMPDIR" outputs/v2/protohead

CONFIG="${CONFIG:-configs/v2/balancedtrain_setting2.json}"
SEED="${SEED:-3407}"
ROUNDS=200

run_one() {
  local name="$1"; local gpu="$2"; shift 2
  echo "[$(date +%H:%M:%S)] START ${name} (${gpu})"
  "$PY" -m v2.pipeline --config "$CONFIG" --rounds "$ROUNDS" --local-epochs 1 \
        --seed "$SEED" --patience 30 --device "$gpu" --out "outputs/v2/protohead/${name}" "$@" \
        > "outputs/v2/protohead/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

# GPU3：原型独立头 + 两个变体
chain_a() {
  run_one full_protohead_r200        cuda:3 --mode full --proto-head
  run_one full_protohead_m3_r200     cuda:3 --mode full --proto-head --slots 3
  run_one full_protohead_lowlam_r200 cuda:3 --mode full --proto-head --align 0.05 --sep 0.05 --balance 0.02
}
# GPU0：FedProx 的两条对照（不加原型头 / 加原型头）
chain_b() {
  run_one shared_fedprox_r200        cuda:0 --mode shared_only --fedprox-mu 0.01
  run_one full_fedprox_r200          cuda:0 --mode full --fedprox-mu 0.01
  run_one full_protohead_fedprox_r200 cuda:0 --mode full --proto-head --fedprox-mu 0.01
}

chain_a &
chain_b &
wait
echo PROTOHEAD_BATCH_DONE
