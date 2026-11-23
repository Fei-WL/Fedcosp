#!/usr/bin/env bash
# 第五轮：给"原型在模型异构下有效"这个信号做多种子 + 两个关键对照
#
# 已有（100 轮，seed 3407，TRAIN 均衡 + 自然 TEST，FedBN）：
#   hetero_local          0.8722 / worst 0.4614   （异构骨干，不共享）
#   hetero_proto          0.9229 / worst 0.4695   （异构 + 只共享原型）  <= +0.051
#   hetero_proto_group    0.8922 / worst 0.3603   （按组分开的原型库）
#   hom_proto             0.9599 / worst 0.8526   （同构但不聚合、只共享原型）
#
# 本轮要回答两个问题：
#   Q1 增益是不是只是"对齐到任意固定锚"的正则？
#      -> hetero_proto_random（原型库冻结在初始正交锚点、永不更新）
#   Q2 增益是不是来自"跨客户端共享"本身？
#      -> hetero_proto_local（每客户端各自一套原型、服务器不共享）
# 外加 seed 2025 / 7777 的重复，用来判断 +0.051 是否稳定。
set -euo pipefail
cd "$(dirname "$0")/../.."
export PY="${PY:-python}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export FEDCOSP_DATA_ROOT="${FEDCOSP_DATA_ROOT:-/home/fwl/Project/dataset/RotateBearing}"
mkdir -p "$TMPDIR" outputs/v2/protoseed

CONFIG="${CONFIG:-configs/v2/balancedtrain_setting2.json}"
ROUNDS=100

run_one() {
  local name="$1"; local gpu="$2"; shift 2
  echo "[$(date +%H:%M:%S)] START ${name} (${gpu})"
  "$PY" -m v2.pipeline --config "$CONFIG" --rounds "$ROUNDS" --local-epochs 1 \
        --patience 20 --device "$gpu" --out "outputs/v2/protoseed/${name}" "$@" \
        > "outputs/v2/protoseed/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

chain_a() {
  run_one hetero_proto_random_s3407 cuda:3 --mode proto_only --hetero --random-prototypes --seed 3407
  run_one hetero_proto_local_s3407  cuda:3 --mode proto_only --hetero --local-prototypes --seed 3407
  run_one hetero_local_s2025        cuda:3 --mode local_only --hetero --seed 2025
  run_one hetero_proto_s2025        cuda:3 --mode proto_only --hetero --seed 2025
}
chain_b() {
  run_one hetero_local_s7777        cuda:0 --mode local_only --hetero --seed 7777
  run_one hetero_proto_s7777        cuda:0 --mode proto_only --hetero --seed 7777
  run_one hom_proto_s2025           cuda:0 --mode proto_only --seed 2025
  run_one hom_proto_s7777           cuda:0 --mode proto_only --seed 7777
}

chain_a &
chain_b &
wait
echo PROTOSEED_BATCH_DONE
