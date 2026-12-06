#!/usr/bin/env bash
# dev mask 上的 CL-peer 权重选择（λ ∈ {0.1, 0.2, 0.3, 0.5}），只用 dev 选 λ*
set -euo pipefail
cd /home/fwl/Project/fedcosp
export PY="${PY:-$HOME/miniconda3/envs/qwen35/bin/python}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export FEDCOSP_DATA_ROOT="${FEDCOSP_DATA_ROOT:-/home/fwl/Project/dataset/RotateBearing}"
mkdir -p outputs/v2/setting1_m_dev

run() {
  local name="$1" w="$2"
  echo "[$(date +%H:%M:%S)] START ${name} (lambda=${w})"
  "$PY" -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting Setting1_M_dev --rounds 100 --seed 3407 \
        --device cuda:3 --out "outputs/v2/setting1_m_dev/${name}" \
        --mode shared_only --motif --motif-slots 16 --cl-peer-weight "$w" \
        > "outputs/v2/setting1_m_dev/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

run Mdev_cl_peer_w010 0.1
run Mdev_cl_peer_w020 0.2
run Mdev_cl_peer_w030 0.3
run Mdev_cl_peer_w050 0.5
echo DEV_SWEEP_DONE
