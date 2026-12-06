#!/bin/bash
# A6000 追加：CL-peer + FedProx 的第 3 个 seed（等主夜跑结束后执行）
set -uo pipefail
cd /home/fwl/Project/fedcosp
export PY="$HOME/miniconda3/envs/qwen35/bin/python"
export TMPDIR="$HOME/tmp"
export FEDCOSP_DATA_ROOT="/home/fwl/Project/dataset/RotateBearing"
OUT=outputs/v2/setting1_m_clean
while ! grep -q NIGHT_A6000_DONE "$OUT/night_batch.log" 2>/dev/null; do
  sleep 60
done
run() {
  local name="$1"; local gpu="$2"; local setting="$3"; local seed="$4"
  echo "[$(date +%H:%M:%S)] START ${name}"
  "$PY" -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting "$setting" --rounds 100 --seed "$seed" \
        --device "$gpu" --out "$OUT/${name}" \
        --mode shared_only --cl-peer-weight 0.2 --fedprox-mu 0.01 \
        > "$OUT/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}
run night_fp_only_main_s7777 cuda:0 Setting1_M_clean 7777 &
run night_fp_only_dev_s7777 cuda:1 Setting1_M_dev_clean 7777 &
wait
echo NIGHT_EXTRA_DONE
