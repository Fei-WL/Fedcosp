#!/bin/bash
TRANSPORT=$1
SETTING=$2
SEED=$3
GPU=$4

cd /mnt/big_disk/wlfei/Project/fedcosp_v2 || exit 1
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

OUT=outputs/v2/fixed_combo_10seed_eval_20261208
TAG=${SETTING#Setting1_}; TAG=${TAG%_clean}
NAME=${TRANSPORT}_${TAG}_s${SEED}
mkdir -p "$OUT/$NAME"

python -m scripts.analysis.stage2_adpr_transport \
  --config configs/v2/setting1_local.json --setting "$SETTING" \
  --run-dir "outputs/v2/fixed_combo_10seed_20261208/combo_${TAG}_s${SEED}" \
  --out "$OUT/$NAME/summary.json" --device "$GPU" \
  --transport "$TRANSPORT" --base peer --analysis-seed 1234 \
  --head-seed 1234 --transport-seed 1234 \
  > "$OUT/$NAME/run.log" 2>&1
rc=$?
[ $rc -ne 0 ] && echo "FAIL $NAME rc=$rc" >> "$OUT/failures.log"
exit $rc
