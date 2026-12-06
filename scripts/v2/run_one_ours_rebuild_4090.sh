#!/bin/bash
# One ours run on rebuilt data: base / step2 / step3d / combo
METHOD=$1
SETTING=$2
SEED=$3
GPU=$4

cd /mnt/big_disk/wlfei/Project/fedcosp_v2 || exit 1
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

OUT=outputs/v2/rebuild_20261205
TAG=${SETTING#Setting1_}
TAG=${TAG%_clean}
NAME=${METHOD}_${TAG}_s${SEED}
mkdir -p "$OUT"

COMMON="--cl-peer-weight 0.2 --fedprox-mu 0.01"
case "$METHOD" in
  base)   EXTRA="$COMMON" ;;
  step2)  EXTRA="$COMMON --cl-peer-mask-missing --peer-anchor-alpha 0.5" ;;
  step3d) EXTRA="$COMMON --group-bn --group-bn-max-clients 3" ;;
  combo)  EXTRA="$COMMON --cl-peer-mask-missing --peer-anchor-alpha 0.5 --group-bn --group-bn-max-clients 3" ;;
  *) echo "unknown method $METHOD"; exit 2 ;;
esac

python -m v2.pipeline --config configs/v2/setting1_local.json --setting "$SETTING" \
  --rounds 100 --seed "$SEED" --device "$GPU" --out "$OUT/$NAME" --mode shared_only \
  $EXTRA > "$OUT/$NAME.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "TRAIN_FAIL $NAME rc=$rc" >> "$OUT/failures.log"; exit $rc; fi

python -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json \
  --setting "$SETTING" --run-dir "$OUT/$NAME" --out "$OUT/$NAME/_zs.json" \
  --device "$GPU" --skip-motif > "$OUT/$NAME/_zs.log" 2>&1
python -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json \
  --setting "$SETTING" --run-dir "$OUT/$NAME" --out "$OUT/$NAME/head_ft.json" \
  --device "$GPU" --mode head --epochs 10 --lr 1e-3 > "$OUT/$NAME/head_ft.log" 2>&1
echo "DONE $NAME"
