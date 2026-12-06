#!/bin/bash
# 分片 postprocess：只处理给定 glob 的目录（eval + head 校准）
set -uo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean
DEV="$1"; shift
PATTERNS="$*"
LOG=$OUT/postprocess_shard_${DEV//:/_}.log
while true; do
  busy=0
  for pat in $PATTERNS; do
    for d in "$OUT"/$pat; do
      [ -d "$d" ] || continue
      [ -f "$d/summary.json" ] || continue
      name=$(basename "$d")
      setting=Setting1_M_clean
      case "$name" in *Mdev*) setting=Setting1_M_dev_clean ;; *M3*) setting=Setting1_M3_clean ;; esac
      if [ ! -f "$d/_zs.json" ]; then
        echo "[$(date '+%H:%M:%S')] eval $name" >> "$LOG"
        python -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json \
            --setting "$setting" --run-dir "$d" --out "$d/_zs.json" --device "$DEV" \
            --skip-motif --use-saved-protos > "$d/_zs.log" 2>&1
        busy=1
      fi
      if [ ! -f "$d/head_ft.json" ]; then
        echo "[$(date '+%H:%M:%S')] head_ft $name" >> "$LOG"
        python -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json \
            --setting "$setting" --run-dir "$d" --out "$d/head_ft.json" --device "$DEV" \
            --mode head --epochs 10 --lr 1e-3 --use-saved-protos > "$d/head_ft.log" 2>&1
        busy=1
      fi
    done
  done
  sleep 45
done
