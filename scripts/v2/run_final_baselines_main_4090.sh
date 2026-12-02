#!/bin/bash
# 4090（GPU1）：最终确认——M_clean 补 2 个 seed 的全部基线
set -uo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean

run() {
  local name="$1"; local seed="$2"; shift 2
  echo "[$(date +%H:%M:%S)] START ${name}"
  python -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting Setting1_M_clean --rounds 100 --seed "$seed" \
        --device cuda:1 --out "$OUT/${name}" --mode shared_only "$@" \
        > "$OUT/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

for seed in 1234 5678; do
  run final_M_bl_fedbn_s${seed} "$seed"
  run final_M_bl_fedprox_s${seed} "$seed" --fedprox-mu 0.01
  run final_M_bl_fedsc_s${seed} "$seed" --proto-baseline fedsc --proto-weight 0.1
  run final_M_bl_fedtgp_s${seed} "$seed" --proto-baseline fedtgp --proto-weight 0.1 --proto-tau 0.1 --proto-margin 0.5
  run final_M_bl_fedgp_s${seed} "$seed" --proto-baseline fedgp --proto-weight 0.1
  run final_M_bl_fedproto_s${seed} "$seed" --proto-baseline fedproto --proto-weight 0.1
done
echo FINAL_BASELINES_MAIN_DONE
