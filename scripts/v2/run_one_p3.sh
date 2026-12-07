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

OUT=outputs/v2/p3_readout_alpha_20261207
TAG=${SETTING#Setting1_}; TAG=${TAG%_clean}
NAME=${VARIANT}_${TAG}_s${SEED}
mkdir -p "$OUT/$NAME"

case "$VARIANT" in
  donor_adpr)       TRANSPORT=donor;       READOUT=adpr; ALPHA=1.0; FPR=0.95 ;;
  proc_adpr)        TRANSPORT=procrustes;  READOUT=adpr; ALPHA=1.0; FPR=0.95 ;;
  proc_fixed_thr)   TRANSPORT=procrustes;  READOUT=fixed_donor_threshold; ALPHA=1.0; FPR=0.95 ;;
  proc_pure)        TRANSPORT=procrustes;  READOUT=pure_proto; ALPHA=1.0; FPR=0.95 ;;
  proc_a0)          TRANSPORT=procrustes;  READOUT=adpr; ALPHA=0.0; FPR=0.95 ;;
  proc_a01)         TRANSPORT=procrustes;  READOUT=adpr; ALPHA=0.1; FPR=0.95 ;;
  proc_a05)         TRANSPORT=procrustes;  READOUT=adpr; ALPHA=0.5; FPR=0.95 ;;
  proc_a5)          TRANSPORT=procrustes;  READOUT=adpr; ALPHA=5.0; FPR=0.95 ;;
  proc_a10)         TRANSPORT=procrustes;  READOUT=adpr; ALPHA=10.0; FPR=0.95 ;;
  proc_fpr90)       TRANSPORT=procrustes;  READOUT=adpr; ALPHA=1.0; FPR=0.90 ;;
  proc_fpr85)       TRANSPORT=procrustes;  READOUT=adpr; ALPHA=1.0; FPR=0.85 ;;
  *) echo "unknown variant $VARIANT"; exit 2 ;;
esac

python -m scripts.analysis.stage2_adpr_transport \
  --config configs/v2/setting1_local.json --setting "$SETTING" \
  --run-dir "outputs/v2/rebuild_20261205_fedsc_gbn/fedsc_gbn_${TAG}_s${SEED}" \
  --out "$OUT/$NAME/summary.json" --device "$GPU" \
  --transport "$TRANSPORT" --base peer --analysis-seed 1234 \
  --head-seed 1234 --transport-seed 1234 \
  --readout "$READOUT" --procrustes-alpha "$ALPHA" --fpr "$FPR" \
  > "$OUT/$NAME/run.log" 2>&1
rc=$?
[ $rc -ne 0 ] && echo "FAIL $NAME rc=$rc" >> "$OUT/failures.log"
exit $rc
