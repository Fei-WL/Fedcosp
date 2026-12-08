#!/bin/bash
LR=$1
SETTING=$2
SEED=$3
GPU=${4:-cuda:0}
ROUNDS=${5:-100}

set -e
cd /home/fwl/Project/fedcosp || exit 1
export PY=$HOME/miniconda3/envs/qwen35/bin/python
export TMPDIR=$HOME/tmp
export FEDCOSP_DATA_ROOT=/home/fwl/Project/dataset/RotateBearing
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

OUT=outputs/v2/resnet1d_fedsc_gbn_dev_20261208
TAG=${SETTING#Setting1_}; TAG=${TAG%_clean}
NAME=lr${LR}_${TAG}_s${SEED}
mkdir -p "$OUT"

$PY -m v2.pipeline --config configs/v2/setting1_resnet1d_fedsc_gbn.json \
  --setting "$SETTING" --rounds "$ROUNDS" --seed "$SEED" --device "$GPU" \
  --out "$OUT/$NAME" --mode shared_only --backbone resnet1d \
  --learning-rate "$LR" \
  --proto-baseline fedsc_faithful --group-bn --group-bn-max-clients 3 \
  > "$OUT/$NAME.log" 2>&1
echo "DONE $NAME"
