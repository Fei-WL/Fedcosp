#!/bin/bash
# 4090：clean 协议上跑第一批基线
set -euo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
mkdir -p outputs/v2/setting1_m_clean

run() {
  local name="$1"; local gpu="$2"; shift 2
  echo "[$(date +%H:%M:%S)] START ${name} (${gpu})"
  python -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting Setting1_M_clean --rounds 100 --seed 3407 \
        --device "$gpu" --out "outputs/v2/setting1_m_clean/${name}" \
        --mode shared_only "$@" \
        > "outputs/v2/setting1_m_clean/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

run bl_shared cuda:3 &
run bl_fedprox cuda:2 --fedprox-mu 0.01 &
wait
run bl_fedproto cuda:3 --proto-baseline fedproto --proto-weight 0.1 &
run bl_fedtgp cuda:2 --proto-baseline fedtgp --proto-weight 0.1 --proto-tau 0.1 --proto-margin 0.5 &
wait
run bl_fedgp cuda:3 --proto-baseline fedgp --proto-weight 0.1 &
run bl_fedsc cuda:2 --proto-baseline fedsc --proto-weight 0.1 &
wait
echo BASELINES_CLEAN_DONE
