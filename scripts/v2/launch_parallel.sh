#!/usr/bin/env bash
# 并行补充实验（后台）：在不打断 suite2 顺序扫描的前提下，用第二块 GPU 补关键对照
#
# 已经/正在跑的（GPU0，顺序）：
#   coarse_r200（coarse 基线跑满 200 轮）
#   full_lowlam_r200（原型权重减半）
#   full_m3_r200（M=3）
#
# 本脚本补三个（GPU3 两个并行 + GPU0 一个并行，每进程约 400 MB / 低利用率）：
#   shared_r200        FedBN 基线跑满 200 轮（当前 best round 64，可能没收敛）
#   full_alignonly_r200 只保留 align、关掉 sep/balance（判断是哪一项在拖后腿）
#   full_le2_r100      local_epochs=2（私有分支每轮有更多时间跟随共享主干）
#
# 用法（A6000，后台）：
#   nohup bash scripts/v2/launch_parallel.sh > outputs/v2/parallel.log 2>&1 &
set -euo pipefail

cd "$(dirname "$0")/../.."
export PY="${PY:-python}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export FEDCOSP_DATA_ROOT="${FEDCOSP_DATA_ROOT:-/home/fwl/Project/dataset/RotateBearing}"
mkdir -p "$TMPDIR" outputs/v2/suite2

CONFIG="${CONFIG:-configs/v2/balancedtrain_setting2.json}"
SEED="${SEED:-3407}"

launch() {
  local name="$1"; local gpu="$2"; shift 2
  echo "[$(date +%H:%M:%S)] launch ${name} on ${gpu}"
  nohup "$PY" -m v2.pipeline --config "$CONFIG" --rounds 200 --seed "$SEED" \
        --patience 30 --device "$gpu" --out "outputs/v2/suite2/${name}" "$@" \
        > "outputs/v2/suite2/${name}.log" 2>&1 &
  echo "  pid=$!"
}

launch shared_r200        cuda:3 --mode shared_only
launch full_alignonly_r200 cuda:3 --mode full --align 0.1 --sep 0.0 --balance 0.0
launch full_le2_r100      cuda:0 --mode full --rounds 100 --local-epochs 2

wait
echo "[$(date +%H:%M:%S)] PARALLEL_DONE"
