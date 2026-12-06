#!/bin/bash
NAME=$1; SETTING=$2; SEED=$3; GPU=$4; WEIGHT=$5; MAXGROUP=$6
cd /mnt/big_disk/wlfei/Project/fedcosp_v2 || exit 1
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean
python -m v2.pipeline --config configs/v2/setting1_local.json --setting $SETTING \
  --rounds 100 --seed $SEED --device $GPU --out "$OUT/$NAME" --mode shared_only \
  --cl-peer-weight 0.2 --fedprox-mu 0.01 --cl-peer-mask-missing --peer-anchor-alpha 0.5 \
  --consist-weight $WEIGHT --consist-max-group-size $MAXGROUP > "$OUT/$NAME.log" 2>&1
python -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json \
  --setting $SETTING --run-dir "$OUT/$NAME" --out "$OUT/$NAME/_zs.json" --device $GPU \
  --skip-motif --use-saved-protos > "$OUT/$NAME/_zs.log" 2>&1
python -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json \
  --setting $SETTING --run-dir "$OUT/$NAME" --out "$OUT/$NAME/head_ft.json" --device $GPU \
  --mode head --epochs 10 --lr 1e-3 --use-saved-protos > "$OUT/$NAME/head_ft.log" 2>&1
echo "DONE $NAME"
