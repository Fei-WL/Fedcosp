#!/bin/bash
# 4090 GPU0：补 Mdev FedSC s5678（可能被中断）+ M3 FedSC 5 seeds
set -uo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean
run() {
  local name="$1"; local setting="$2"; local seed="$3"; shift 3
  echo "[$(date +%H:%M:%S)] START ${name}"
  python -m v2.pipeline --config configs/v2/setting1_local.json --setting "$setting" \
    --rounds 100 --seed "$seed" --device cuda:0 --out "$OUT/${name}" --mode shared_only "$@" \
    > "$OUT/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}
run final_Mdev_bl_fedsc_s5678 Setting1_M_dev_clean 5678 --proto-baseline fedsc --proto-weight 0.1
for seed in 3407 2025 7777 1234 5678; do
  run final_M3_bl_fedsc_s${seed} Setting1_M3_clean "$seed" --proto-baseline fedsc --proto-weight 0.1
done
echo M3_GPU0_DONE
