#!/usr/bin/env bash
# CL-peer 超参快速扫描（单 seed）：权重 0.2 / 温度 0.05
set -euo pipefail
cd /home/fwl/Project/fedcosp
export PY="${PY:-$HOME/miniconda3/envs/qwen35/bin/python}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export FEDCOSP_DATA_ROOT="${FEDCOSP_DATA_ROOT:-/home/fwl/Project/dataset/RotateBearing}"
mkdir -p outputs/v2/setting1_m

run() {
  local name="$1"; shift
  echo "[$(date +%H:%M:%S)] START ${name}"
  "$PY" -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting Setting1_M --rounds 100 --seed 3407 \
        --device cuda:3 --out "outputs/v2/setting1_m/${name}" \
        --mode shared_only --motif --motif-slots 16 "$@" \
        > "outputs/v2/setting1_m/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

run M_cl_peer_w02 --cl-peer-weight 0.2
run M_cl_peer_tau05 --cl-peer-weight 0.1 --cl-tau 0.05
echo CL_TUNE_DONE
