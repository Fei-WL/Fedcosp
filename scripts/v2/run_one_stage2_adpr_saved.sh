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

OUT=outputs/v2/stage2_adpr_saved_20261206
TAG=${SETTING#Setting1_}; TAG=${TAG%_clean}
NAME=${TRANSPORT}_${TAG}_s${SEED}
mkdir -p "$OUT/$NAME"

# saved base is only defined for the donor transport; the old "saved + linear"
# combination was invalid and is now rejected explicitly.
if [ "$TRANSPORT" != "donor" ]; then
  echo "saved runner only supports TRANSPORT=donor (got $TRANSPORT)" >&2
  exit 2
fi

python -m scripts.analysis.stage2_adpr_transport \
  --config configs/v2/setting1_local.json --setting "$SETTING" \
  --run-dir "outputs/v2/rebuild_20261205_fedsc_gbn/fedsc_gbn_${TAG}_s${SEED}" \
  --out "$OUT/$NAME/summary.json" --device "$GPU" \
  --transport donor --base saved --analysis-seed 1234 --epochs 150 \
  > "$OUT/$NAME/run.log" 2>&1
rc=$?
[ $rc -ne 0 ] && echo "FAIL $NAME rc=$rc" >> "$OUT/failures.log"
exit $rc
