#!/bin/bash
cd /mnt/big_disk/wlfei/Project/fedcosp_v2 || exit 1
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean
mkdir -p "$OUT"
setsid nohup python -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M3_clean --rounds 100 --seed 1234 --device cuda:0 --out "$OUT/norm_gn_M3" --mode shared_only --cl-peer-weight 0.2 --fedprox-mu 0.01 --cl-peer-mask-missing --peer-anchor-alpha 0.5 --norm-mode gn > "$OUT/norm_gn_M3.log" 2>&1 < /dev/null &
setsid nohup python -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M3_clean --rounds 100 --seed 1234 --device cuda:0 --out "$OUT/norm_ln_M3" --mode shared_only --cl-peer-weight 0.2 --fedprox-mu 0.01 --cl-peer-mask-missing --peer-anchor-alpha 0.5 --norm-mode ln > "$OUT/norm_ln_M3.log" 2>&1 < /dev/null &
setsid nohup python -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --rounds 100 --seed 1234 --device cuda:1 --out "$OUT/norm_fedbn_Mdev" --mode shared_only --cl-peer-weight 0.2 --fedprox-mu 0.01 --cl-peer-mask-missing --peer-anchor-alpha 0.5 > "$OUT/norm_fedbn_Mdev.log" 2>&1 < /dev/null &
setsid nohup python -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M3_clean --rounds 100 --seed 1234 --device cuda:1 --out "$OUT/norm_fedbn_M3" --mode shared_only --cl-peer-weight 0.2 --fedprox-mu 0.01 --cl-peer-mask-missing --peer-anchor-alpha 0.5 > "$OUT/norm_fedbn_M3.log" 2>&1 < /dev/null &
sleep 20
pgrep -af "v2.pipeline" | wc -l
