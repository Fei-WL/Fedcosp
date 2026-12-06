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

OUT=outputs/v2/fixed_baselines_20261206
TAG=${SETTING#Setting1_}; TAG=${TAG%_clean}
NAME=${METHOD}_${TAG}_s${SEED}
mkdir -p "$OUT/$NAME"

COMMON="--config configs/v2/setting1_local.json --setting $SETTING --rounds 100 --seed $SEED --device $GPU --out $OUT/$NAME --mode shared_only"

case "$METHOD" in
  fedgp)        EXTRA="--proto-baseline fedgp --proto-weight 0.1" ;;
  fedproto_gbn) EXTRA="--proto-baseline fedproto --proto-weight 0.1 --group-bn --group-bn-max-clients 3" ;;
  fedtgp_gbn)   EXTRA="--proto-baseline fedtgp --proto-weight 0.1 --proto-tau 0.1 --proto-margin 0.5 --group-bn --group-bn-max-clients 3" ;;
  *) echo "unknown method $METHOD"; exit 2 ;;
esac

$PY -m v2.pipeline $COMMON $EXTRA > "$OUT/$NAME/run.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "TRAIN_FAIL $NAME rc=$rc" >> "$OUT/failures.log"; exit $rc; fi

$PY -m scripts.analysis.head_finetune \
  --config configs/v2/setting1_local.json --setting "$SETTING" \
  --run-dir "$OUT/$NAME" --out "$OUT/$NAME/head_ft.json" \
  --device "$GPU" --mode head --epochs 10 --lr 1e-3 --use-saved-protos \
  > "$OUT/$NAME/head_ft.log" 2>&1
rc=$?
[ $rc -ne 0 ] && echo "HEAD_FAIL $NAME rc=$rc" >> "$OUT/failures.log"
exit $rc
