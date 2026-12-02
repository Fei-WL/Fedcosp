#!/bin/bash
# 4090：补齐 FedBN / FedProto 的 2 个 seed（主 mask），随后可直接做 head 校准
set -uo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean
mkdir -p "$OUT"

run() {
  local name="$1"; local gpu="$2"; local seed="$3"; shift 3
  echo "[$(date +%H:%M:%S)] START ${name}"
  python -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting Setting1_M_clean --rounds 100 --seed "$seed" \
        --device "$gpu" --out "$OUT/${name}" --mode shared_only "$@" \
        > "$OUT/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

run bl_shared_s2025 cuda:0 2025 &
run bl_shared_s7777 cuda:1 7777 &
wait
run bl_fedproto_s2025 cuda:0 2025 --proto-baseline fedproto --proto-weight 0.1 &
run bl_fedproto_s7777 cuda:1 7777 --proto-baseline fedproto --proto-weight 0.1 &
wait
echo MISSING_SEEDS_DONE
