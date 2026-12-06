#!/bin/bash
# 停止串行 wrapper 与当前训练进程，保留已完成目录
cd /mnt/big_disk/wlfei/Project/fedcosp_v2 || exit 1
for pat in "run_fedsc_faithful" "step2consist" "v2.pipeline"; do
  pids=$(pgrep -f "$pat" || true)
  [ -n "$pids" ] && kill $pids 2>/dev/null
done
sleep 3
cd outputs/v2/setting1_m_clean || exit 1
for d in fedsc_faithful_* step2consist_*; do
  [ -d "$d" ] || continue
  if [ ! -f "$d/head_ft.json" ]; then rm -rf "$d" "$d.log" "$d/_zs.log" "$d/head_ft.log"; fi
done
echo "remaining pipelines: $(pgrep -f v2.pipeline | wc -l)"
echo CLEAN_DONE
