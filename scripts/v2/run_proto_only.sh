#!/usr/bin/env bash
# 第四轮（关键转向）：把原型放到"它唯一能起作用"的设定——模型异构、只共享原型
#
# 依据：在同构主干 + 全类标注的设定里，共享主干已到 0.9500（local 0.9657），
# 原型模块无论怎么改都是负的（coarse/align/lowlam/M=3/proto-head/FedProx 全部 < 0.95）。
# 原型路线的原始设定（FedProto/FedTGP）是：客户端模型不同、参数无法平均，只有原型能传。
#
# 三个 200 轮 run：
#   hetero_local  每个客户端不同骨干（不同 width/kernel），不共享任何东西  <- 基线
#   hetero_proto  同上 + 只共享原型（局部对齐到全局原型库）                <- 原型是否可传
#   hom_proto     同构骨干但不聚合、只共享原型（FedProto 设定）            <- 对照
set -euo pipefail
cd "$(dirname "$0")/../.."
export PY="${PY:-python}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export FEDCOSP_DATA_ROOT="${FEDCOSP_DATA_ROOT:-/home/fwl/Project/dataset/RotateBearing}"
mkdir -p "$TMPDIR" outputs/v2/protoonly

CONFIG="${CONFIG:-configs/v2/balancedtrain_setting2.json}"
SEED="${SEED:-3407}"
ROUNDS=100

run_one() {
  local name="$1"; local gpu="$2"; shift 2
  echo "[$(date +%H:%M:%S)] START ${name} (${gpu})"
  "$PY" -m v2.pipeline --config "$CONFIG" --rounds "$ROUNDS" --local-epochs 1 \
        --seed "$SEED" --patience 30 --device "$gpu" --out "outputs/v2/protoonly/${name}" "$@" \
        > "outputs/v2/protoonly/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

chain_a() {
  run_one hetero_local_r200 cuda:3 --mode local_only --hetero
  run_one hetero_proto_r200 cuda:3 --mode proto_only --hetero
}
chain_b() {
  run_one hom_proto_r200 cuda:0 --mode proto_only
}

chain_a &
chain_b &
wait
echo PROTO_ONLY_BATCH_DONE
