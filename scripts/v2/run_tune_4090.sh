#!/bin/bash
# 4090：基线等预算调参（M_dev_clean）
set -euo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
mkdir -p outputs/v2/setting1_tune_4090

run() {
  local name="$1"; local gpu="$2"; shift 2
  echo "[$(date +%H:%M:%S)] START ${name} (${gpu})"
  python -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting Setting1_M_dev_clean --rounds 100 --seed 3407 \
        --device "$gpu" --out "outputs/v2/setting1_tune_4090/${name}" \
        --mode shared_only "$@" \
        > "outputs/v2/setting1_tune_4090/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

run fedprox_mu001 cuda:0 --fedprox-mu 0.001 &
run fedprox_mu01 cuda:1 --fedprox-mu 0.1 &
wait
run fedtgp_w005 cuda:0 --proto-baseline fedtgp --proto-weight 0.05 --proto-tau 0.1 --proto-margin 0.5 &
run fedtgp_w02t005m0 cuda:1 --proto-baseline fedtgp --proto-weight 0.2 --proto-tau 0.05 --proto-margin 0.0 &
wait
run fedsc_w02 cuda:0 --proto-baseline fedsc --proto-weight 0.2 &
run fedgp_w02 cuda:1 --proto-baseline fedgp --proto-weight 0.2 &
wait
echo TUNE_4090_DONE
