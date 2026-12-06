#!/bin/bash
# 4090 GPU1：等主基线结束后，跑 M3 FedProx 5 seeds
set -uo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean
while ! grep -q FINAL_BASELINES_MAIN_DONE "$OUT/final_bl_main.log" 2>/dev/null; do
  sleep 30
done
run() {
  local name="$1"; local seed="$2"
  echo "[$(date +%H:%M:%S)] START ${name}"
  python -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M3_clean \
    --rounds 100 --seed "$seed" --device cuda:1 --out "$OUT/${name}" --mode shared_only \
    --fedprox-mu 0.01 > "$OUT/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}
for seed in 3407 2025 7777 1234 5678; do
  run final_M3_bl_fedprox_s${seed} "$seed"
done
echo M3_GPU1_DONE
