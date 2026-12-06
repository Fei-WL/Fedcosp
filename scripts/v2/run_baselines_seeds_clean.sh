#!/bin/bash
# 4090：clean 主 mask 上基线多 seed 复跑（seed 2025 / 7777）
set -euo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
mkdir -p outputs/v2/setting1_m_clean

run() {
  local name="$1"; local gpu="$2"; local seed="$3"; shift 3
  echo "[$(date +%H:%M:%S)] START ${name} (${gpu}, seed=${seed})"
  python -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting Setting1_M_clean --rounds 100 --seed "$seed" \
        --device "$gpu" --out "outputs/v2/setting1_m_clean/${name}" \
        --mode shared_only "$@" \
        > "outputs/v2/setting1_m_clean/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

run bl_fedprox_s2025 cuda:2 2025 --fedprox-mu 0.01 &
run bl_fedprox_s7777 cuda:3 7777 --fedprox-mu 0.01 &
wait
run bl_fedtgp_s2025 cuda:2 2025 --proto-baseline fedtgp --proto-weight 0.1 --proto-tau 0.1 --proto-margin 0.5 &
run bl_fedtgp_s7777 cuda:3 7777 --proto-baseline fedtgp --proto-weight 0.1 --proto-tau 0.1 --proto-margin 0.5 &
wait
run bl_fedsc_s2025 cuda:2 2025 --proto-baseline fedsc --proto-weight 0.1 &
run bl_fedsc_s7777 cuda:3 7777 --proto-baseline fedsc --proto-weight 0.1 &
wait
run bl_fedgp_s2025 cuda:2 2025 --proto-baseline fedgp --proto-weight 0.1 &
run bl_fedgp_s7777 cuda:3 7777 --proto-baseline fedgp --proto-weight 0.1 &
wait
echo BASELINE_SEEDS_DONE
