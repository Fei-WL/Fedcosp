#!/bin/bash
# 归一化筛查 runner：run_norm_screen.sh <device> <setting> <tag> <normmode> <seed>
set -uo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export PY=python
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean
DEV="$1"; SETTING="$2"; TAG="$3"; NORM="$4"; SEED="${5:-1234}"
NORMARG=""
if [ "$NORM" != "fedbn" ]; then NORMARG="--norm-mode $NORM"; fi
name=${TAG}_s${SEED}
echo "[$(date +%H:%M:%S)] START ${name} (${SETTING}, norm=${NORM})"
$PY -m v2.pipeline --config configs/v2/setting1_local.json --setting "$SETTING" \
  --rounds 100 --seed "$SEED" --device "$DEV" --out "$OUT/$name" --mode shared_only \
  --cl-peer-weight 0.2 --fedprox-mu 0.01 --cl-peer-mask-missing --peer-anchor-alpha 0.5 $NORMARG \
  > "$OUT/$name.log" 2>&1
echo "[$(date +%H:%M:%S)] END ${name}"
$PY -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json \
  --setting "$SETTING" --run-dir "$OUT/$name" --out "$OUT/$name/_zs.json" \
  --device "$DEV" --skip-motif --use-saved-protos > "$OUT/$name/_zs.log" 2>&1
$PY -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json \
  --setting "$SETTING" --run-dir "$OUT/$name" --out "$OUT/$name/head_ft.json" \
  --device "$DEV" --mode head --epochs 10 --lr 1e-3 --use-saved-protos > "$OUT/$name/head_ft.log" 2>&1
echo DONE_${TAG}
