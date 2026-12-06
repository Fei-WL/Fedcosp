#!/bin/bash
# FedSC faithful + group-BN control on rebuilt data
SETTING=$1
SEED=$2
GPU=$3

cd /home/fwl/Project/fedcosp || exit 1
export PY=$HOME/miniconda3/envs/qwen35/bin/python
export TMPDIR=$HOME/tmp
export FEDCOSP_DATA_ROOT=/home/fwl/Project/dataset/RotateBearing
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

OUT=outputs/v2/rebuild_20261205_fedsc_gbn
TAG=${SETTING#Setting1_}
TAG=${TAG%_clean}
NAME=fedsc_gbn_${TAG}_s${SEED}
mkdir -p "$OUT"

$PY -m v2.pipeline --config configs/v2/setting1_local.json --setting "$SETTING" \
  --rounds 100 --seed "$SEED" --device "$GPU" --out "$OUT/$NAME" --mode shared_only \
  --proto-baseline fedsc_faithful --group-bn --group-bn-max-clients 3 \
  > "$OUT/$NAME.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "TRAIN_FAIL $NAME rc=$rc" >> "$OUT/failures.log"; exit $rc; fi

$PY -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json \
  --setting "$SETTING" --run-dir "$OUT/$NAME" --out "$OUT/$NAME/_zs.json" \
  --device "$GPU" --skip-motif --use-saved-protos > "$OUT/$NAME/_zs.log" 2>&1
$PY -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json \
  --setting "$SETTING" --run-dir "$OUT/$NAME" --out "$OUT/$NAME/head_ft.json" \
  --device "$GPU" --mode head --epochs 10 --lr 1e-3 --use-saved-protos > "$OUT/$NAME/head_ft.log" 2>&1
echo "DONE $NAME"
