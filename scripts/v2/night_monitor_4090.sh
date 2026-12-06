#!/bin/bash
# 4090 夜间监控 + 自动评估（调参网格）
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_tune_4090
LOG=$OUT/night_monitor.log
EVALLOG=$OUT/night_eval.log
while true; do
  echo "===== $(date '+%Y-%m-%d %H:%M:%S') =====" >> "$LOG"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader >> "$LOG"
  for f in "$OUT"/*.log; do
    [ -f "$f" ] && echo "$(basename "$f"): $(tail -1 "$f")" >> "$LOG"
  done
  for d in "$OUT"/*; do
    [ -d "$d" ] || continue
    [ -f "$d/summary.json" ] || continue
    [ -f "$d/_zs.json" ] && continue
    name=$(basename "$d")
    echo "[$(date '+%H:%M:%S')] eval start $name" >> "$EVALLOG"
    python -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json \
        --setting Setting1_M_dev_clean --run-dir "$d" --out "$d/_zs.json" --device cuda:0 \
        --skip-motif --use-saved-protos > "$d/_zs.log" 2>&1
    echo "[$(date '+%H:%M:%S')] eval done $name" >> "$EVALLOG"
  done
  sleep 300
done
