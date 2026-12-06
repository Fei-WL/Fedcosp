#!/bin/bash
# GPU0/1：等现有 M3 跑完后，补 Mdev/M3 的 FedProx/FedSC 额外 seeds（GPU0: seed 9, GPU1: seed 123）
set -uo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean
while ! grep -q M3_GPU1_DONE "$OUT/m3_gpu1.log" 2>/dev/null; do sleep 60; done
run() {
  local name="$1"; local setting="$2"; local seed="$3"; local gpu="$4"; shift 4
  echo "[$(date +%H:%M:%S)] START ${name}"
  python -m v2.pipeline --config configs/v2/setting1_local.json --setting "$setting" \
    --rounds 100 --seed "$seed" --device "$gpu" --out "$OUT/${name}" --mode shared_only "$@" \
    > "$OUT/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}
( seed=9
  for setting in Setting1_M_dev_clean Setting1_M3_clean; do
    if [ "$setting" = "Setting1_M_dev_clean" ]; then tag=Mdev; else tag=M3; fi
    run final_${tag}_bl_fedprox_s${seed} "$setting" "$seed" cuda:0 --fedprox-mu 0.01
    run final_${tag}_bl_fedsc_s${seed} "$setting" "$seed" cuda:0 --proto-baseline fedsc --proto-weight 0.1
  done
  echo EXTRA2_MASKS_FP_SC_GPU0_DONE ) &
( seed=123
  for setting in Setting1_M_dev_clean Setting1_M3_clean; do
    if [ "$setting" = "Setting1_M_dev_clean" ]; then tag=Mdev; else tag=M3; fi
    run final_${tag}_bl_fedprox_s${seed} "$setting" "$seed" cuda:1 --fedprox-mu 0.01
    run final_${tag}_bl_fedsc_s${seed} "$setting" "$seed" cuda:1 --proto-baseline fedsc --proto-weight 0.1
  done
  echo EXTRA2_MASKS_FP_SC_GPU1_DONE ) &
wait
