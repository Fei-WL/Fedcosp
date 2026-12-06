#!/usr/bin/env bash
# CL-peer 权重继续上探：0.3 / 0.5
set -euo pipefail
cd /home/fwl/Project/fedcosp
export PY="${PY:-$HOME/miniconda3/envs/qwen35/bin/python}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export FEDCOSP_DATA_ROOT="${FEDCOSP_DATA_ROOT:-/home/fwl/Project/dataset/RotateBearing}"
mkdir -p outputs/v2/setting1_m

run() {
  local name="$1"; local w="$2"
  echo "[$(date +%H:%M:%S)] START ${name}"
  "$PY" -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting Setting1_M --rounds 100 --seed 3407 \
        --device cuda:3 --out "outputs/v2/setting1_m/${name}" \
        --mode shared_only --motif --motif-slots 16 \
        --cl-peer-weight "$w" > "outputs/v2/setting1_m/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

run M_cl_peer_w03 0.3
run M_cl_peer_w05 0.5
echo CL_TUNE2_DONE
