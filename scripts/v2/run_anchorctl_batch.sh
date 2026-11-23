#!/usr/bin/env bash
# 第六轮：把两个关键对照补齐到 3 个种子（判断"增益来自任意锚点的正则"还是"来自共享学到的原型内容"）
#
# 已有（100 轮，异构骨干，TRAIN 均衡 + 自然 TEST，FedBN）：
#   hetero_local        0.8722 / 0.9182 / 0.9315   mean 0.9073
#   hetero_proto        0.9229 / 0.9621 / 0.9347   mean 0.9399   (+0.033)
#   proto_random s3407  0.9135   (冻结的正交随机锚点，永不更新)
#   proto_local  s3407  0.8991   (每客户端各自一套原型，服务器不共享)
#   hom_proto           0.9599 / 0.9529 / 0.9585   mean 0.9571
set -euo pipefail
cd "$(dirname "$0")/../.."
export PY="${PY:-python}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export FEDCOSP_DATA_ROOT="${FEDCOSP_DATA_ROOT:-/home/fwl/Project/dataset/RotateBearing}"
mkdir -p "$TMPDIR" outputs/v2/anchorctl

CONFIG="${CONFIG:-configs/v2/balancedtrain_setting2.json}"
ROUNDS=100

run_one() {
  local name="$1"; local gpu="$2"; shift 2
  echo "[$(date +%H:%M:%S)] START ${name} (${gpu})"
  "$PY" -m v2.pipeline --config "$CONFIG" --rounds "$ROUNDS" --local-epochs 1 \
        --patience 20 --device "$gpu" --out "outputs/v2/anchorctl/${name}" "$@" \
        > "outputs/v2/anchorctl/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

chain_a() {
  run_one proto_random_s2025 cuda:3 --mode proto_only --hetero --random-prototypes --seed 2025
  run_one proto_local_s2025  cuda:3 --mode proto_only --hetero --local-prototypes --seed 2025
}
chain_b() {
  run_one proto_random_s7777 cuda:0 --mode proto_only --hetero --random-prototypes --seed 7777
  run_one proto_local_s7777  cuda:0 --mode proto_only --hetero --local-prototypes --seed 7777
}

chain_a &
chain_b &
wait
echo ANCHORCTL_BATCH_DONE
