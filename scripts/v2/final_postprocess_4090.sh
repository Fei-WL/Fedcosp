#!/bin/bash
# 4090：final_* 自动评估 + head 校准（原型基线使用保存的服务器原型）
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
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
      python -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json \
          --setting "$setting" --run-dir "$d" --out "$d/_zs.json" --device cuda:1 \
          --skip-motif --use-saved-protos > "$d/_zs.log" 2>&1
    fi
    if [ ! -f "$d/head_ft.json" ]; then
      echo "[$(date '+%H:%M:%S')] head_ft $name" >> "$LOG"
      python -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json \
          --setting "$setting" --run-dir "$d" --out "$d/head_ft.json" --device cuda:1 \
          --mode head --epochs 10 --lr 1e-3 --use-saved-protos > "$d/head_ft.log" 2>&1
    fi
  done
  sleep 180
done
