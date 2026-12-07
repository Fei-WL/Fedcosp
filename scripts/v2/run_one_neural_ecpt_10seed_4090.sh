#!/bin/bash
VARIANT=$1
SETTING=$2
SEED=$3
GPU=$4

cd /mnt/big_disk/wlfei/Project/fedcosp_v2 || exit 1
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

OUT=outputs/v2/neural_ecpt_10seed_20261207
TAG=${SETTING#Setting1_}; TAG=${TAG%_clean}
NAME=${VARIANT}_${TAG}_s${SEED}
mkdir -p "$OUT/$NAME"

case "$VARIANT" in
  donor)       TRANSPORT=donor;       RANK=4 ;;
  mean)        TRANSPORT=mean;        RANK=4 ;;
  procrustes)  TRANSPORT=procrustes;  RANK=4 ;;
  neural_r4)   TRANSPORT=neural;      RANK=4 ;;
  neural_r8)   TRANSPORT=neural;      RANK=8 ;;
  neural_r16)  TRANSPORT=neural;      RANK=16 ;;
  *) echo "unknown variant $VARIANT"; exit 2 ;;
esac

python -m scripts.analysis.stage2_adpr_transport \
  --config configs/v2/setting1_local.json --setting "$SETTING" \
  --run-dir "outputs/v2/rebuild_20261205_fedsc_gbn/fedsc_gbn_${TAG}_s${SEED}" \
  --out "$OUT/$NAME/summary.json" --device "$GPU" \
  --transport "$TRANSPORT" --base peer --analysis-seed 1234 \
  --head-seed 1234 --transport-seed 1234 \
  --epochs 150 --transport-rank "$RANK" --transport-wd 0.01 \
  --transport-gamma 0.3 \
  > "$OUT/$NAME/run.log" 2>&1
rc=$?
[ $rc -ne 0 ] && echo "FAIL $NAME rc=$rc" >> "$OUT/failures.log"
exit $rc
