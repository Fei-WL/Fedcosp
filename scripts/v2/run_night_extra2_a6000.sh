#!/bin/bash
# A6000 追加 2：CL-peer + FedProx(μ=0.1) 的 4 个 run（等夜间主批 + extra 完成）
set -uo pipefail
cd /home/fwl/Project/fedcosp
export PY="$HOME/miniconda3/envs/qwen35/bin/python"
export TMPDIR="$HOME/tmp"
export FEDCOSP_DATA_ROOT="/home/fwl/Project/dataset/RotateBearing"
OUT=outputs/v2/setting1_m_clean
while ! grep -q NIGHT_EXTRA_DONE "$OUT/night_extra.log" 2>/dev/null; do
  sleep 60
done
run() {
  local name="$1"; local gpu="$2"; local setting="$3"; local seed="$4"
  echo "[$(date +%H:%M:%S)] START ${name}"
  "$PY" -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting "$setting" --rounds 100 --seed "$seed" \
        --device "$gpu" --out "$OUT/${name}" \
        --mode shared_only --cl-peer-weight 0.2 --fedprox-mu 0.1 \
        > "$OUT/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}
run night_fp01_main_s3407 cuda:0 Setting1_M_clean 3407 &
run night_fp01_main_s2025 cuda:1 Setting1_M_clean 2025 &
run night_fp01_dev_s3407 cuda:2 Setting1_M_dev_clean 3407 &
run night_fp01_dev_s2025 cuda:3 Setting1_M_dev_clean 2025 &
wait
echo NIGHT_EXTRA2_DONE
