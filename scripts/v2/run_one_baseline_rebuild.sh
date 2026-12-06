#!/bin/bash
# One baseline run on rebuilt data: train + eval + head calibration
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

OUT=outputs/v2/rebuild_20261204
TAG=${SETTING#Setting1_}
TAG=${TAG%_clean}
NAME=${METHOD}_${TAG}_s${SEED}
mkdir -p "$OUT"

case "$METHOD" in
  fedbn)     EXTRA="" ;;
  fedprox)   EXTRA="--fedprox-mu 0.01" ;;
  fedproto)  EXTRA="--proto-baseline fedproto --proto-weight 0.1" ;;
  fedtgp)    EXTRA="--proto-baseline fedtgp --proto-weight 0.1 --proto-tau 0.1 --proto-margin 0.5" ;;
  fedgp)     EXTRA="--proto-baseline fedgp --proto-weight 0.1" ;;
  fedsc)     EXTRA="--proto-baseline fedsc_faithful" ;;
  *) echo "unknown method $METHOD"; exit 2 ;;
esac

$PY -m v2.pipeline --config configs/v2/setting1_local.json --setting "$SETTING" \
  --rounds 100 --seed "$SEED" --device "$GPU" --out "$OUT/$NAME" --mode shared_only \
  $EXTRA > "$OUT/$NAME.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "TRAIN_FAIL $NAME rc=$rc" >> "$OUT/failures.log"; exit $rc; fi

$PY -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json \
  --setting "$SETTING" --run-dir "$OUT/$NAME" --out "$OUT/$NAME/_zs.json" \
  --device "$GPU" --skip-motif --use-saved-protos > "$OUT/$NAME/_zs.log" 2>&1
$PY -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json \
  --setting "$SETTING" --run-dir "$OUT/$NAME" --out "$OUT/$NAME/head_ft.json" \
  --device "$GPU" --mode head --epochs 10 --lr 1e-3 --use-saved-protos > "$OUT/$NAME/head_ft.log" 2>&1
echo "DONE $NAME"
