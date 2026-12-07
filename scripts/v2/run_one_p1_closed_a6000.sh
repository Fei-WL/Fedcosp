#!/bin/bash
TRANSPORT=$1
SETTING=$2
SEED=$3
GPU=$4

cd /home/fwl/Project/fedcosp || exit 1
export PY=$HOME/miniconda3/envs/qwen35/bin/python
export TMPDIR=$HOME/tmp
export FEDCOSP_DATA_ROOT=/home/fwl/Project/dataset/RotateBearing
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

OUT=outputs/v2/p1_closed_10seed_20261207
TAG=${SETTING#Setting1_}; TAG=${TAG%_clean}
NAME=${TRANSPORT}_${TAG}_s${SEED}
mkdir -p "$OUT/$NAME"

$PY -m scripts.analysis.stage2_adpr_transport \
  --config configs/v2/setting1_local.json --setting "$SETTING" \
  --run-dir "outputs/v2/rebuild_20261205_fedsc_gbn/fedsc_gbn_${TAG}_s${SEED}" \
  --out "$OUT/$NAME/summary.json" --device "$GPU" \
  --transport "$TRANSPORT" --base peer --analysis-seed 1234 \
  > "$OUT/$NAME/run.log" 2>&1
rc=$?
[ $rc -ne 0 ] && echo "FAIL $NAME rc=$rc" >> "$OUT/failures.log"
exit $rc
