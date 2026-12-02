#!/bin/bash
# A6000：最终确认实验（ours v1：CL-peer+FedProx 0.01）
# M_clean 补 2 seeds；M_dev_clean / M3_clean 各 5 seeds
set -uo pipefail
cd /home/fwl/Project/fedcosp
export PY="$HOME/miniconda3/envs/qwen35/bin/python"
export TMPDIR="$HOME/tmp"
export FEDCOSP_DATA_ROOT="/home/fwl/Project/dataset/RotateBearing"
OUT=outputs/v2/setting1_m_clean
mkdir -p "$OUT"

run() {
  local name="$1"; local setting="$2"; local seed="$3"
  echo "[$(date +%H:%M:%S)] START ${name} (${setting}, seed=${seed})"
  "$PY" -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting "$setting" --rounds 100 --seed "$seed" \
        --device cuda:3 --out "$OUT/${name}" --mode shared_only \
        --cl-peer-weight 0.2 --fedprox-mu 0.01 > "$OUT/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

for seed in 1234 5678; do
  run final_M_ours_s${seed} Setting1_M_clean "$seed"
done
for seed in 3407 2025 7777 1234 5678; do
  run final_Mdev_ours_s${seed} Setting1_M_dev_clean "$seed"
done
for seed in 3407 2025 7777 1234 5678; do
  run final_M3_ours_s${seed} Setting1_M3_clean "$seed"
done
echo FINAL_OURS_DONE
