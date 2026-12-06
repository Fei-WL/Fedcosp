#!/bin/bash
# 4090：调参后的 FedProx(μ=0.1) 与 FedTGP(w=0.05) 在 M_clean 主 mask 上复跑
set -uo pipefail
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
        --mode shared_only "$@" > "outputs/v2/setting1_m_clean/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

run bl_fedprox_mu01_s3407 cuda:0 3407 --fedprox-mu 0.1 &
run bl_fedprox_mu01_s2025 cuda:1 2025 --fedprox-mu 0.1 &
wait
run bl_fedprox_mu01_s7777 cuda:0 7777 --fedprox-mu 0.1 &
run bl_fedtgp_w005_s3407 cuda:1 3407 --proto-baseline fedtgp --proto-weight 0.05 --proto-tau 0.1 --proto-margin 0.5 &
wait
run bl_fedtgp_w005_s2025 cuda:0 2025 --proto-baseline fedtgp --proto-weight 0.05 --proto-tau 0.1 --proto-margin 0.5 &
run bl_fedtgp_w005_s7777 cuda:1 7777 --proto-baseline fedtgp --proto-weight 0.05 --proto-tau 0.1 --proto-margin 0.5 &
wait
echo TUNE_MAIN_DONE
