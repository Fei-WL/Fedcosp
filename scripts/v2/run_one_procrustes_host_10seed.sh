#!/bin/bash
HOST=$1
SETTING=$2
SEED=$3
GPU=$4

cd /mnt/big_disk/wlfei/Project/fedcosp_v2 || exit 1
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

OUT=outputs/v2/procrustes_hosts_10seed_20261207
TAG=${SETTING#Setting1_}; TAG=${TAG%_clean}
NAME=${HOST}_${TAG}_s${SEED}
mkdir -p "$OUT/$NAME"

case "$HOST" in
  combo)        RUN_DIR="outputs/v2/rebuild_20261205/combo_${TAG}_s${SEED}" ;;
  base)         RUN_DIR="outputs/v2/rebuild_20261205/base_${TAG}_s${SEED}" ;;
  fedproto_gbn) RUN_DIR="outputs/v2/fixed_baselines_20261206/fedproto_gbn_${TAG}_s${SEED}" ;;
  fedtgp_gbn)   RUN_DIR="outputs/v2/fixed_baselines_20261206/fedtgp_gbn_${TAG}_s${SEED}" ;;
  *) echo "unknown host $HOST"; exit 2 ;;
esac

python -m scripts.analysis.stage2_adpr_transport \
  --config configs/v2/setting1_local.json --setting "$SETTING" \
  --run-dir "$RUN_DIR" --out "$OUT/$NAME/summary.json" --device "$GPU" \
  --transport procrustes --base peer --analysis-seed 1234 \
  --head-seed 1234 --transport-seed 1234 \
  > "$OUT/$NAME/run.log" 2>&1
rc=$?
[ $rc -ne 0 ] && echo "FAIL $NAME rc=$rc" >> "$OUT/failures.log"
exit $rc
