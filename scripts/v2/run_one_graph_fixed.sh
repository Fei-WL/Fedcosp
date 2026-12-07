#!/bin/bash
MODE=$1
SETTING=$2
SEED=$3
GPU=$4

cd /mnt/big_disk/wlfei/Project/fedcosp_v2 || exit 1
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

OUT=outputs/v2/graph_fixed_20261207
TAG=${SETTING#Setting1_}; TAG=${TAG%_clean}
NAME=${MODE}_${TAG}_s${SEED}
mkdir -p "$OUT/$NAME"

python -m v2.acpp \
  --config configs/v2/setting1_local.json --setting "$SETTING" \
  --rounds 100 --seed "$SEED" --device "$GPU" --out "$OUT/$NAME" \
  --bn-mode group --graph-mode "$MODE" \
  --align-weight 0.2 --align-tau 0.1 --residual-mlp --post-calibrate \
  --domain-offset-beta 0.3 --parent-affinity 0.5 --residual-scale 0.5 \
  --fedprox-mu 0.01 --selection-metric source_macro \
  > "$OUT/$NAME/run.log" 2>&1
rc=$?
[ $rc -ne 0 ] && echo "FAIL $NAME rc=$rc" >> "$OUT/failures.log"
exit $rc
