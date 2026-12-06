#!/bin/bash
# GPU3 额外并行流：Mdev/M3 上 FedBN/FedTGP/FedGP/FedProto × 指定 seed
set -uo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean
run() {
  local name="$1"; local setting="$2"; local seed="$3"; shift 3
  echo "[$(date +%H:%M:%S)] START ${name}"
  python -m v2.pipeline --config configs/v2/setting1_local.json --setting "$setting" \
    --rounds 100 --seed "$seed" --device "$dev" --out "$OUT/${name}" --mode shared_only "$@" \
    > "$OUT/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}
seed=$1
dev=${2:-cuda:3}
for setting in Setting1_M_dev_clean Setting1_M3_clean; do
  if [ "$setting" = "Setting1_M_dev_clean" ]; then tag=Mdev; else tag=M3; fi
  run final_${tag}_bl_fedbn_s${seed} "$setting" "$seed"
  run final_${tag}_bl_fedtgp_s${seed} "$setting" "$seed" --proto-baseline fedtgp --proto-weight 0.1 --proto-tau 0.1 --proto-margin 0.5
  run final_${tag}_bl_fedgp_s${seed} "$setting" "$seed" --proto-baseline fedgp --proto-weight 0.1
  run final_${tag}_bl_fedproto_s${seed} "$setting" "$seed" --proto-baseline fedproto --proto-weight 0.1
done
echo EXTRA2_MASKS_S${seed}_DONE
