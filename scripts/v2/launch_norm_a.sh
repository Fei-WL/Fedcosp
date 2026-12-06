#!/bin/bash
cd /home/fwl/Project/fedcosp || exit 1
export PY="$HOME/miniconda3/envs/qwen35/bin/python"
export TMPDIR="$HOME/tmp"
export FEDCOSP_DATA_ROOT="/home/fwl/Project/dataset/RotateBearing"
OUT=outputs/v2/setting1_m_clean
mkdir -p "$OUT"
setsid nohup "$PY" -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M_clean --rounds 100 --seed 1234 --device cuda:0 --out "$OUT/norm_gn_M" --mode shared_only --cl-peer-weight 0.2 --fedprox-mu 0.01 --cl-peer-mask-missing --peer-anchor-alpha 0.5 --norm-mode gn > "$OUT/norm_gn_M.log" 2>&1 < /dev/null &
setsid nohup "$PY" -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M_clean --rounds 100 --seed 1234 --device cuda:0 --out "$OUT/norm_ln_M" --mode shared_only --cl-peer-weight 0.2 --fedprox-mu 0.01 --cl-peer-mask-missing --peer-anchor-alpha 0.5 --norm-mode ln > "$OUT/norm_ln_M.log" 2>&1 < /dev/null &
setsid nohup "$PY" -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --rounds 100 --seed 1234 --device cuda:3 --out "$OUT/norm_gn_Mdev" --mode shared_only --cl-peer-weight 0.2 --fedprox-mu 0.01 --cl-peer-mask-missing --peer-anchor-alpha 0.5 --norm-mode gn > "$OUT/norm_gn_Mdev.log" 2>&1 < /dev/null &
setsid nohup "$PY" -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --rounds 100 --seed 1234 --device cuda:3 --out "$OUT/norm_ln_Mdev" --mode shared_only --cl-peer-weight 0.2 --fedprox-mu 0.01 --cl-peer-mask-missing --peer-anchor-alpha 0.5 --norm-mode ln > "$OUT/norm_ln_Mdev.log" 2>&1 < /dev/null &
sleep 20
pgrep -af "v2.pipeline" | wc -l
