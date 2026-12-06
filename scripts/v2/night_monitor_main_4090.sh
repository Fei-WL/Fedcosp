#!/bin/bash
# 4090 主 mask 运行监控 + 自动评估（baseline 调参后复跑）
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean
LOG=$OUT/night_monitor_4090.log
EVALLOG=$OUT/night_eval_4090.log
while true; do
  echo "===== $(date '+%Y-%m-%d %H:%M:%S') =====" >> "$LOG"
  for d in "$OUT"/bl_fedprox_mu01_* "$OUT"/bl_fedtgp_w005_*; do
    [ -d "$d" ] || continue
    [ -f "$d/summary.json" ] || continue
    [ -f "$d/_zs.json" ] && continue
    name=$(basename "$d")
    echo "[$(date '+%H:%M:%S')] eval start $name" >> "$EVALLOG"
    python -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json \
        --setting Setting1_M_clean --run-dir "$d" --out "$d/_zs.json" --device cuda:0 \
        --skip-motif --use-saved-protos > "$d/_zs.log" 2>&1
    echo "[$(date '+%H:%M:%S')] eval done $name" >> "$EVALLOG"
  done
  sleep 300
done
