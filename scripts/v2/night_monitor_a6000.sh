#!/bin/bash
# A6000 夜间监控 + 自动评估
cd /home/fwl/Project/fedcosp
export PY="$HOME/miniconda3/envs/qwen35/bin/python"
export FEDCOSP_DATA_ROOT="/home/fwl/Project/dataset/RotateBearing"
export TMPDIR="$HOME/tmp"
OUT=outputs/v2/setting1_m_clean
LOG=$OUT/night_monitor.log
EVALLOG=$OUT/night_eval.log
while true; do
  echo "===== $(date '+%Y-%m-%d %H:%M:%S') =====" >> "$LOG"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader >> "$LOG"
  for f in "$OUT"/night_*.log; do
    [ -f "$f" ] && echo "$(basename "$f"): $(tail -1 "$f")" >> "$LOG"
  done
  # 自动评估已完成的 run
  for d in "$OUT"/night_*; do
    [ -d "$d" ] || continue
    [ -f "$d/summary.json" ] || continue
    [ -f "$d/_zs.json" ] && continue
    name=$(basename "$d")
    setting=Setting1_M_clean
    case "$name" in *"_dev_"*) setting=Setting1_M_dev_clean ;; esac
    extra="--skip-motif"
    case "$name" in *motif*) extra="" ;; esac
    echo "[$(date '+%H:%M:%S')] eval start $name ($setting)" >> "$EVALLOG"
    $PY -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json \
        --setting "$setting" --run-dir "$d" --out "$d/_zs.json" --device cuda:0 $extra \
        > "$d/_zs.log" 2>&1
    echo "[$(date '+%H:%M:%S')] eval done $name" >> "$EVALLOG"
  done
  sleep 300
done
