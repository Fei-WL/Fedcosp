#!/bin/bash
cd /home/fwl/Project/fedcosp
LOG=outputs/v2/setting1_m_clean/night_monitor.log
while true; do
  echo "===== $(date '+%Y-%m-%d %H:%M:%S') =====" >> "$LOG"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader >> "$LOG"
  pgrep -af "v2.pipeline" | cut -c1-120 >> "$LOG"
  for f in outputs/v2/setting1_m_clean/night_*.log; do
    [ -f "$f" ] && echo "$(basename "$f"): $(tail -1 "$f")" >> "$LOG"
  done
  sleep 300
done
