#!/bin/bash
HOST=$1
TRANSPORT=$2
SETTING=$3
SEED=$4
GPU=$5

cd /home/fwl/Project/fedcosp || exit 1
export PY=$HOME/miniconda3/envs/qwen35/bin/python
export TMPDIR=$HOME/tmp
export FEDCOSP_DATA_ROOT=/home/fwl/Project/dataset/RotateBearing
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

OUT=outputs/v2/fixed_hosts_eval_20261208
TAG=${SETTING#Setting1_}; TAG=${TAG%_clean}
NAME=${HOST}_${TRANSPORT}_${TAG}_s${SEED}
mkdir -p "$OUT/$NAME"

$PY -m scripts.analysis.stage2_adpr_transport \
  --config configs/v2/setting1_local.json --setting "$SETTING" \
  --run-dir "outputs/v2/fixed_hosts_20261208/${HOST}_${TAG}_s${SEED}" \
  --out "$OUT/$NAME/summary.json" --device "$GPU" \
  --transport "$TRANSPORT" --base peer --analysis-seed 1234 \
  --head-seed 1234 --transport-seed 1234 \
  > "$OUT/$NAME/run.log" 2>&1
rc=$?
[ $rc -ne 0 ] && echo "FAIL $NAME rc=$rc" >> "$OUT/failures.log"
exit $rc
