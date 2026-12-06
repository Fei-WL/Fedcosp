#!/bin/bash
SETTING=$1
SEED=$2
GPU=$3
cd /mnt/big_disk/wlfei/Project/fedcosp_v2 || exit 1
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
export OMP_NUM_THREADS=2
OUT=outputs/v2/stage2_elpg_20261206
TAG=${SETTING#Setting1_}; TAG=${TAG%_clean}
NAME=elpg_${TAG}_s${SEED}
mkdir -p "$OUT/$NAME"
python -m scripts.analysis.stage2_transport \
  --config configs/v2/setting1_local.json --setting "$SETTING" \
  --run-dir "outputs/v2/rebuild_20261204/fedsc_${TAG}_s${SEED}" \
  --out "$OUT/$NAME/summary.json" --device "$GPU" \
  --transport elpg --epochs 150 --unified-head --head-epochs 10 --virtual-weight 1.0 \
  > "$OUT/$NAME/run.log" 2>&1
rc=$?
[ $rc -ne 0 ] && echo "FAIL $NAME rc=$rc" >> "$OUT/failures.log"
exit $rc
