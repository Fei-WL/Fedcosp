#!/bin/bash
# One 1-seed ACPP ablation run.
VARIANT=$1
SETTING=$2
SEED=$3
GPU=$4

cd /home/fwl/Project/fedcosp || exit 1
export PY=$HOME/miniconda3/envs/qwen35/bin/python
export TMPDIR=$HOME/tmp
export FEDCOSP_DATA_ROOT=/home/fwl/Project/dataset/RotateBearing
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

OUT=outputs/v2/acpp_ablation_20261205
TAG=${SETTING#Setting1_}
TAG=${TAG%_clean}
NAME=${VARIANT}_${TAG}_s${SEED}
mkdir -p "$OUT"

BASE="--parent-affinity 0.5 --residual-scale 0.5 --fedprox-mu 0.01 --selection-metric client_macro_f1"
case "$VARIANT" in
  full)
    EXTRA="--visibility --residual-center --domain-offset-beta 0.3 --bn-mode group" ;;
  no_vis)
    EXTRA="--residual-center --domain-offset-beta 0.3 --bn-mode group" ;;
  no_rcenter)
    EXTRA="--visibility --domain-offset-beta 0.3 --bn-mode group" ;;
  rscale1)
    EXTRA="--visibility --residual-center --domain-offset-beta 0.3 --bn-mode group --residual-scale 1.0" ;;
  no_graph)
    EXTRA="--visibility --residual-center --domain-offset-beta 0.3 --bn-mode group --no-acpp-graph" ;;
  beta0)
    EXTRA="--visibility --residual-center --domain-offset-beta 0.0 --bn-mode group" ;;
  bn_fedbn)
    EXTRA="--visibility --residual-center --domain-offset-beta 0.3 --bn-mode fedbn" ;;
  bn_global)
    EXTRA="--visibility --residual-center --domain-offset-beta 0.3 --bn-mode global" ;;
  *)
    echo "unknown variant $VARIANT"; exit 2 ;;
esac

$PY -m v2.acpp --config configs/v2/setting1_local.json --setting "$SETTING" \
  --rounds 100 --seed "$SEED" --device "$GPU" --out "$OUT/$NAME" \
  $BASE $EXTRA > "$OUT/$NAME.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "FAIL $NAME rc=$rc" >> "$OUT/failures.log"; fi
exit $rc
