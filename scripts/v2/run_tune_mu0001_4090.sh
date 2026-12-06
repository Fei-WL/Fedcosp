#!/bin/bash
# 4090 追加：FedProx μ=0.001 在 M_clean 的 3 个 seed（等主调参复跑结束）
set -uo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean
while ! grep -q TUNE_MAIN_DONE "$OUT/tune_main.log" 2>/dev/null; do
  sleep 60
done
run() {
  local name="$1"; local gpu="$2"; local seed="$3"
  echo "[$(date +%H:%M:%S)] START ${name}"
  python -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting Setting1_M_clean --rounds 100 --seed "$seed" --device "$gpu" \
        --out "$OUT/${name}" --mode shared_only --fedprox-mu 0.001 \
        > "$OUT/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}
run bl_fedprox_mu0001_s3407 cuda:0 3407 &
run bl_fedprox_mu0001_s2025 cuda:1 2025 &
wait
run bl_fedprox_mu0001_s7777 cuda:0 7777 &
wait
echo FEDPROX_MU0001_DONE
