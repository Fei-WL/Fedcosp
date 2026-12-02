#!/bin/bash
# 4090：对所有基线 checkpoint 做统一 head 校准（10 epochs, lr=1e-3, head-only）
set -uo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean

# 已有 checkpoint 的基线（FedProx 已做过）
for f in bl_fedtgp bl_fedtgp_s2025 bl_fedtgp_s7777 \
         bl_fedsc bl_fedsc_s2025 bl_fedsc_s7777 \
         bl_fedgp bl_fedgp_s2025 bl_fedgp_s7777 \
         bl_shared bl_fedproto; do
  [ -f "$OUT/$f/best.pt" ] || { echo "skip $f (no ckpt)"; continue; }
  echo "[$(date +%H:%M:%S)] head_ft $f"
  python -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json \
      --setting Setting1_M_clean --run-dir "$OUT/$f" \
      --out "$OUT/$f/head_ft.json" --device cuda:0 \
      --mode head --epochs 10 --lr 1e-3 > "$OUT/$f/head_ft.log" 2>&1
  echo "[$(date +%H:%M:%S)] done $f"
done
echo BASELINE_HEADFT_DONE
