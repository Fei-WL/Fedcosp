#!/usr/bin/env bash
# 第四轮：把原型放到它唯一能起作用的设定，并加入"标签共享组"版原型库
#
# 协议：100 轮、le=1、lr=1e-3、FedBN、TRAIN 均衡 + VAL/TEST 自然。
#
# 四个 run：
#   hetero_local_r100        每个客户端不同骨干，不共享任何东西（基线）
#   hetero_proto_r100        异构骨干 + 只共享**全局**原型库
#   hetero_proto_group_r100  异构骨干 + **按标签共享组**分别维护原型库（组内 fine 语义一致）
#   hom_proto_r100           同构骨干但不聚合、只共享全局原型（FedProto 设定）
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
        --seed "$SEED" --patience 20 --device "$gpu" --out "outputs/v2/protoonly/${name}" "$@" \
        > "outputs/v2/protoonly/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

chain_a() {
  run_one hetero_local_r100       cuda:3 --mode local_only --hetero
  run_one hetero_proto_r100       cuda:3 --mode proto_only --hetero
}
chain_b() {
  run_one hetero_proto_group_r100 cuda:0 --mode proto_only --hetero --group-prototypes
  run_one hom_proto_r100          cuda:0 --mode proto_only
}

chain_a &
chain_b &
wait
echo PROTO_ONLY_BATCH_DONE
