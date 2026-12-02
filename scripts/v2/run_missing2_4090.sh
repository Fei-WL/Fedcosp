#!/bin/bash
# 4090：补 FedBN s7777 / FedProto s2025,s7777，然后统一 head 校准
set -uo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean

train() {
  local name="$1"; local gpu="$2"; local seed="$3"; shift 3
  echo "[$(date +%H:%M:%S)] START ${name}"
  python -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting Setting1_M_clean --rounds 100 --seed "$seed" --device "$gpu" \
        --out "$OUT/${name}" --mode shared_only "$@" > "$OUT/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

train bl_shared_s7777 cuda:2 7777 &
train bl_fedproto_s2025 cuda:3 2025 --proto-baseline fedproto --proto-weight 0.1 &
train bl_fedproto_s7777 cuda:0 7777 --proto-baseline fedproto --proto-weight 0.1 &
wait

for f in bl_shared_s2025 bl_shared_s7777 bl_fedproto_s2025 bl_fedproto_s7777; do
  echo "[$(date +%H:%M:%S)] head_ft $f"
  python -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json \
      --setting Setting1_M_clean --run-dir "$OUT/$f" --out "$OUT/$f/head_ft.json" \
      --device cuda:0 --mode head --epochs 10 --lr 1e-3 > "$OUT/$f/head_ft.log" 2>&1
  echo "[$(date +%H:%M:%S)] done $f"
done
echo MISSING2_DONE
