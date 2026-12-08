#!/bin/bash
# Train + head-calibrate + donor/Procrustes evaluate one ResNet1D run.
SETTING=$1
SEED=$2
GPU=$3
ROUNDS=${4:-100}

set -e
cd /mnt/big_disk/wlfei/Project/fedcosp_v2 || exit 1
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

OUT=outputs/v2/resnet1d_pilot_20261208
TAG=${SETTING#Setting1_}; TAG=${TAG%_clean}
NAME=resnet1d_${TAG}_s${SEED}
mkdir -p "$OUT"

python -m v2.pipeline --config configs/v2/setting1_resnet1d.json \
  --setting "$SETTING" --rounds "$ROUNDS" --seed "$SEED" --device "$GPU" \
  --out "$OUT/$NAME" --mode shared_only --backbone resnet1d \
  > "$OUT/$NAME.log" 2>&1

python -m scripts.analysis.head_finetune --config configs/v2/setting1_resnet1d.json \
  --setting "$SETTING" --run-dir "$OUT/$NAME" --out "$OUT/$NAME/head_ft.json" \
  --device "$GPU" --mode head --epochs 10 --lr 1e-3 --seed 1234 \
  > "$OUT/$NAME/head_ft.log" 2>&1

for transport in donor procrustes; do
  python -m scripts.analysis.stage2_adpr_transport \
    --config configs/v2/setting1_resnet1d.json --setting "$SETTING" \
    --run-dir "$OUT/$NAME" --out "$OUT/$NAME/${transport}.json" \
    --device "$GPU" --transport "$transport" --base peer \
    --analysis-seed 1234 --head-seed 1234 --transport-seed 1234 \
    --backbone resnet1d > "$OUT/$NAME/${transport}.log" 2>&1
done

echo "DONE $NAME"
