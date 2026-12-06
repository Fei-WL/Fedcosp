#!/bin/bash
# One full ACPP run (graph + domain offset + bounded residual + visibility)
SETTING=$1
SEED=$2
GPU=$3

cd /home/fwl/Project/fedcosp || exit 1
export PY=$HOME/miniconda3/envs/qwen35/bin/python
export TMPDIR=$HOME/tmp
export FEDCOSP_DATA_ROOT=/home/fwl/Project/dataset/RotateBearing
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

OUT=outputs/v2/acpp_full_20261205
TAG=${SETTING#Setting1_}
TAG=${TAG%_clean}
NAME=acpp_full_${TAG}_s${SEED}
mkdir -p "$OUT"

$PY -m v2.acpp --config configs/v2/setting1_local.json --setting "$SETTING" \
  --rounds 100 --seed "$SEED" --device "$GPU" --out "$OUT/$NAME" \
  --visibility --residual-center \
  --domain-offset-beta 0.3 --parent-affinity 0.5 --residual-scale 0.5 \
  --fedprox-mu 0.01 --bn-mode group --selection-metric client_macro_f1 \
  > "$OUT/$NAME.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "FAIL $NAME rc=$rc" >> "$OUT/failures.log"; fi
exit $rc
