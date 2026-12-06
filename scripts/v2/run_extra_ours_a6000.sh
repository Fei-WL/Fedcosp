#!/bin/bash
# A6000 GPU3：ours 额外 seed 在 M/Mdev/M3 三 mask 上（并行两条流时各跑一条）
set -uo pipefail
cd /home/fwl/Project/fedcosp
export PY="$HOME/miniconda3/envs/qwen35/bin/python"
export TMPDIR="$HOME/tmp"
export FEDCOSP_DATA_ROOT="/home/fwl/Project/dataset/RotateBearing"
OUT=outputs/v2/setting1_m_clean
run() {
  local name="$1"; local setting="$2"; local seed="$3"
  echo "[$(date +%H:%M:%S)] START ${name}"
  "$PY" -m v2.pipeline --config configs/v2/setting1_local.json --setting "$setting" \
    --rounds 100 --seed "$seed" --device cuda:3 --out "$OUT/${name}" --mode shared_only \
    --cl-peer-weight 0.2 --fedprox-mu 0.01 > "$OUT/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}
seed=$1
run final_M_ours_s${seed} Setting1_M_clean "$seed"
run final_Mdev_ours_s${seed} Setting1_M_dev_clean "$seed"
run final_M3_ours_s${seed} Setting1_M3_clean "$seed"
echo EXTRA_OURS_S${seed}_DONE
