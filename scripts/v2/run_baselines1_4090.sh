#!/bin/bash
# 4090 上的第一批基线 + 参考运行（Setting1_M, seed 3407, 100 轮）
set -euo pipefail
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
mkdir -p outputs/v2/setting1_m

run() {
  local name="$1"; local gpu="$2"; shift 2
  echo "[$(date +%H:%M:%S)] START ${name} (${gpu})"
  python -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting Setting1_M --rounds 100 --seed 3407 \
        --device "$gpu" --out "outputs/v2/setting1_m/${name}" \
        --mode shared_only "$@" \
        > "outputs/v2/setting1_m/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

run M_bl_shared cuda:3 &
run M_bl_fedprox cuda:2 --fedprox-mu 0.01 &
wait
run M_bl_fedproto cuda:3 --proto-baseline fedproto --proto-weight 0.1 &
run M_bl_fedtgp cuda:2 --proto-baseline fedtgp --proto-weight 0.1 --proto-tau 0.1 --proto-margin 0.5 &
wait
run M_bl_fedgp cuda:3 --proto-baseline fedgp --proto-weight 0.1 &
run M_bl_fedsc cuda:2 --proto-baseline fedsc --proto-weight 0.1 &
wait
echo "[$(date +%H:%M:%S)] START local_only"
python -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M \
  --rounds 100 --seed 3407 --device cuda:3 --out outputs/v2/setting1_m/M_base_local \
  --mode local_only > outputs/v2/setting1_m/M_base_local.log 2>&1 &
python -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M \
  --rounds 100 --seed 3407 --device cuda:2 --out outputs/v2/setting1_m/M_cl_peer_w03 \
  --mode shared_only --motif --motif-slots 16 --cl-peer-weight 0.3 \
  > outputs/v2/setting1_m/M_cl_peer_w03.log 2>&1 &
wait
echo BL1_4090_DONE
