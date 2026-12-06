#!/bin/bash
# One run for the four 4090 ACPP variants.
VARIANT=$1
SETTING=$2
SEED=$3
GPU=$4

cd /mnt/big_disk/wlfei/Project/fedcosp_v2 || exit 1
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

OUT=outputs/v2/acpp_four_20261206
TAG=${SETTING#Setting1_}
TAG=${TAG%_clean}
NAME=${VARIANT}_${TAG}_s${SEED}
mkdir -p "$OUT/$NAME"

COMMON="--config configs/v2/setting1_local.json --setting $SETTING --seed $SEED --device $GPU --out $OUT/$NAME --bn-mode group"

if [ "$VARIANT" = "lite_gauss" ]; then
  # strong FedSC+groupBN checkpoint + distributional unseen reader
  python -m scripts.analysis.acpp_lite_reader \
    --config configs/v2/setting1_local.json --setting "$SETTING" \
    --run-dir "outputs/v2/rebuild_20261204/fedsc_${TAG}_s${SEED}" \
    --out "$OUT/$NAME/summary.json" --device "$GPU" --reader gaussian \
    > "$OUT/$NAME/run.log" 2>&1
  exit $?
fi

BASE="--rounds 100 --align-weight 0.2 --align-tau 0.1 --residual-mlp --post-calibrate \
  --domain-offset-beta 0.3 --parent-affinity 0.5 --residual-scale 0.5 \
  --fedprox-mu 0.01 --selection-metric source_macro"

case "$VARIANT" in
  acpp_v2)
    EXTRA="--graph-mode donor" ;;
  graph44)
    EXTRA="--graph-mode graph44" ;;
  perclient)
    EXTRA="--graph-mode perclient" ;;
  *)
    echo "unknown variant $VARIANT"; exit 2 ;;
esac

python -m v2.acpp $COMMON $BASE $EXTRA > "$OUT/$NAME/run.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "FAIL $NAME rc=$rc" >> "$OUT/failures.log"; fi
exit $rc
