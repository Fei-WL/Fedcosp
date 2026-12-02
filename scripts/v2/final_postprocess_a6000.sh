#!/bin/bash
# A6000：final_* 自动评估 + head 校准
cd /home/fwl/Project/fedcosp
export PY="$HOME/miniconda3/envs/qwen35/bin/python"
export FEDCOSP_DATA_ROOT="/home/fwl/Project/dataset/RotateBearing"
export TMPDIR="$HOME/tmp"
OUT=outputs/v2/setting1_m_clean
LOG=$OUT/final_postprocess.log
while true; do
  for d in "$OUT"/final_*; do
    [ -d "$d" ] || continue
    [ -f "$d/summary.json" ] || continue
    name=$(basename "$d")
    setting=Setting1_M_clean
    case "$name" in *Mdev*) setting=Setting1_M_dev_clean ;; *M3*) setting=Setting1_M3_clean ;; esac
    if [ ! -f "$d/_zs.json" ]; then
      echo "[$(date '+%H:%M:%S')] eval $name ($setting)" >> "$LOG"
      $PY -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json \
          --setting "$setting" --run-dir "$d" --out "$d/_zs.json" --device cuda:3 \
          --skip-motif > "$d/_zs.log" 2>&1
    fi
    if [ ! -f "$d/head_ft.json" ]; then
      echo "[$(date '+%H:%M:%S')] head_ft $name" >> "$LOG"
      $PY -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json \
          --setting "$setting" --run-dir "$d" --out "$d/head_ft.json" --device cuda:3 \
          --mode head --epochs 10 --lr 1e-3 > "$d/head_ft.log" 2>&1
    fi
  done
  sleep 180
done
