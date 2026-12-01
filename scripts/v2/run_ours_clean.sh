#!/bin/bash
# A6000：clean 协议上跑我们自己的方法（CL-peer λ 扫描 + 主协议）
set -euo pipefail
cd /home/fwl/Project/fedcosp
export PY="${PY:-$HOME/miniconda3/envs/qwen35/bin/python}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export FEDCOSP_DATA_ROOT="${FEDCOSP_DATA_ROOT:-/home/fwl/Project/dataset/RotateBearing}"
mkdir -p outputs/v2/setting1_m_clean

run() {
  local name="$1"; local gpu="$2"; local setting="$3"; shift 3
  echo "[$(date +%H:%M:%S)] START ${name} (${gpu}, ${setting})"
  "$PY" -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting "$setting" --rounds 100 --seed 3407 \
        --device "$gpu" --out "outputs/v2/setting1_m_clean/${name}" \
        --mode shared_only --motif --motif-slots 16 "$@" \
        > "outputs/v2/setting1_m_clean/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

run cl_dev_w01 cuda:3 Setting1_M_dev_clean --cl-peer-weight 0.1 &
run cl_dev_w02 cuda:2 Setting1_M_dev_clean --cl-peer-weight 0.2 &
wait
run cl_dev_w03 cuda:3 Setting1_M_dev_clean --cl-peer-weight 0.3 &
run cl_dev_w05 cuda:2 Setting1_M_dev_clean --cl-peer-weight 0.5 &
wait
run cl_main_w03 cuda:3 Setting1_M_clean --cl-peer-weight 0.3 &
echo "[$(date +%H:%M:%S)] START local_main"
"$PY" -m v2.pipeline --config configs/v2/setting1_local.json \
  --setting Setting1_M_clean --rounds 100 --seed 3407 --device cuda:2 \
  --mode local_only --out outputs/v2/setting1_m_clean/local_main \
  > outputs/v2/setting1_m_clean/local_main.log 2>&1 &
wait
echo OURS_CLEAN_DONE
