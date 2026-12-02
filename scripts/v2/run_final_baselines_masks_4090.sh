#!/bin/bash
# 4090（GPU0）：最终确认——M_dev_clean / M3_clean 上 FedProx、FedSC 各 5 seeds
set -uo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean

run() {
  local name="$1"; local setting="$2"; local seed="$3"; shift 3
  echo "[$(date +%H:%M:%S)] START ${name} (${setting})"
  python -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting "$setting" --rounds 100 --seed "$seed" \
        --device cuda:0 --out "$OUT/${name}" --mode shared_only "$@" \
        > "$OUT/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

for setting in Setting1_M_dev_clean Setting1_M3_clean; do
  if [ "$setting" = "Setting1_M_dev_clean" ]; then tag=Mdev; else tag=M3; fi
  for seed in 3407 2025 7777 1234 5678; do
    run final_${tag}_bl_fedprox_s${seed} "$setting" "$seed" --fedprox-mu 0.01
    run final_${tag}_bl_fedsc_s${seed} "$setting" "$seed" --proto-baseline fedsc --proto-weight 0.1
  done
done
echo FINAL_BASELINES_MASKS_DONE
