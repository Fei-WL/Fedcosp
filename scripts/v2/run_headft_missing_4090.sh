#!/bin/bash
# 4090：等 FedBN/FedProto 补 seed 训练完成后，做 head 校准
set -uo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean
while ! grep -q MISSING_SEEDS_DONE "$OUT/missing_seq.log" 2>/dev/null; do
  sleep 60
done
for f in bl_shared_s2025 bl_shared_s7777 bl_fedproto_s2025 bl_fedproto_s7777; do
  echo "[$(date +%H:%M:%S)] head_ft $f"
  python -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json \
      --setting Setting1_M_clean --run-dir "$OUT/$f" --out "$OUT/$f/head_ft.json" \
      --device cuda:0 --mode head --epochs 10 --lr 1e-3 > "$OUT/$f/head_ft.log" 2>&1
  echo "[$(date +%H:%M:%S)] done $f"
done
echo MISSING_HEADFT_DONE
