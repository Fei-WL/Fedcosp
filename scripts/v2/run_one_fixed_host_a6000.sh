#!/bin/bash
METHOD=$1
SETTING=$2
SEED=$3
GPU=$4

cd /home/fwl/Project/fedcosp || exit 1
export PY=$HOME/miniconda3/envs/qwen35/bin/python
export TMPDIR=$HOME/tmp
export FEDCOSP_DATA_ROOT=/home/fwl/Project/dataset/RotateBearing
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

OUT=outputs/v2/fixed_hosts_20261208
TAG=${SETTING#Setting1_}; TAG=${TAG%_clean}
NAME=${METHOD}_${TAG}_s${SEED}
mkdir -p "$OUT"

COMMON="--cl-peer-weight 0.2 --fedprox-mu 0.01"
case "$METHOD" in
  base)  EXTRA="$COMMON" ;;
  combo) EXTRA="$COMMON --cl-peer-mask-missing --peer-anchor-alpha 0.5 --group-bn --group-bn-max-clients 3" ;;
  *) echo "unknown method $METHOD"; exit 2 ;;
esac

$PY -m v2.pipeline --config configs/v2/setting1_local.json --setting "$SETTING" \
  --rounds 100 --seed "$SEED" --device "$GPU" --out "$OUT/$NAME" --mode shared_only \
  $EXTRA > "$OUT/$NAME.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "TRAIN_FAIL $NAME rc=$rc" >> "$OUT/failures.log"; exit $rc; fi

$PY -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json \
  --setting "$SETTING" --run-dir "$OUT/$NAME" --out "$OUT/$NAME/head_ft.json" \
  --device "$GPU" --mode head --epochs 10 --lr 1e-3 --seed 1234 \
  > "$OUT/$NAME/head_ft.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "HEAD_FAIL $NAME rc=$rc" >> "$OUT/failures.log"; exit $rc; fi
echo "DONE $NAME"
