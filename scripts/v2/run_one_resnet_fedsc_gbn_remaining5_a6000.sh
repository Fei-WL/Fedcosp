#!/bin/bash
SETTING=$1
SEED=$2
GPU=${3:-cuda:0}
ROUNDS=${4:-100}

set -e
cd /home/fwl/Project/fedcosp || exit 1
export PY=$HOME/miniconda3/envs/qwen35/bin/python
export TMPDIR=$HOME/tmp
export FEDCOSP_DATA_ROOT=/home/fwl/Project/dataset/RotateBearing
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

OUT=outputs/v2/resnet1d_fedsc_gbn_10seed_20261209
TAG=${SETTING#Setting1_}; TAG=${TAG%_clean}
NAME=resnet1d_fedsc_gbn_${TAG}_s${SEED}
mkdir -p "$OUT"

$PY -m v2.pipeline --config configs/v2/setting1_resnet1d_fedsc_gbn.json \
  --setting "$SETTING" --rounds "$ROUNDS" --seed "$SEED" --device "$GPU" \
  --out "$OUT/$NAME" --mode shared_only --backbone resnet1d \
  --proto-baseline fedsc_faithful --group-bn --group-bn-max-clients 3 \
  > "$OUT/$NAME.log" 2>&1

$PY -m scripts.analysis.head_finetune --config configs/v2/setting1_resnet1d_fedsc_gbn.json \
  --setting "$SETTING" --run-dir "$OUT/$NAME" --out "$OUT/$NAME/head_ft.json" \
  --device "$GPU" --mode head --epochs 10 --lr 1e-3 --seed 1234 \
  > "$OUT/$NAME/head_ft.log" 2>&1

for transport in donor procrustes; do
  $PY -m scripts.analysis.stage2_adpr_transport \
    --config configs/v2/setting1_resnet1d_fedsc_gbn.json --setting "$SETTING" \
    --run-dir "$OUT/$NAME" --out "$OUT/$NAME/${transport}.json" \
    --device "$GPU" --transport "$transport" --base peer \
    --analysis-seed 1234 --head-seed 1234 --transport-seed 1234 \
    --backbone resnet1d > "$OUT/$NAME/${transport}.log" 2>&1
done

echo "DONE $NAME"
