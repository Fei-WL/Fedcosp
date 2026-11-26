#!/usr/bin/env bash
# 信息缺失协议的上下限：下限 = local_only + 缺失信息；上限 = L0（全标签 local_only，已跑）
set -euo pipefail
cd /home/fwl/Project/fedcosp
export PY="${PY:-$HOME/miniconda3/envs/qwen35/bin/python}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export FEDCOSP_DATA_ROOT="${FEDCOSP_DATA_ROOT:-/home/fwl/Project/dataset/RotateBearing}"
mkdir -p outputs/v2/setting1/bounds

run() {
  local name="$1" setting="$2" gpu="$3"
  echo "[$(date +%H:%M:%S)] START ${name} (${setting}, ${gpu})"
  "$PY" -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting "$setting" --mode local_only --rounds 100 --seed 3407 \
        --device "$gpu" --out "outputs/v2/setting1/bounds/${name}" \
        > "outputs/v2/setting1/bounds/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

run B_lower  Setting1_B   cuda:2 &
run A05_lower Setting1_A05 cuda:3 &
wait
run A10_lower Setting1_A10 cuda:2 &
run A20_lower Setting1_A20 cuda:3 &
wait
echo BOUNDS_DONE
