#!/bin/bash
# 4090 清理重复的 combo 验证进程与半成品目录
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
pids1=$(pgrep -f "run_final2.sh cuda" || true)
pids2=$(pgrep -f "v2.pipeline --config" || true)
echo "wrappers: $pids1"
echo "pipeline: $pids2"
[ -n "$pids1" ] && kill $pids1 2>/dev/null
[ -n "$pids2" ] && kill $pids2 2>/dev/null
sleep 3
cd outputs/v2/setting1_m_clean
rm -rf combo_dev_s* combo_m3_s* step3d_m3_s*
echo "remaining pipeline: $(pgrep -f 'v2.pipeline --config' | wc -l)"
echo CLEAN_DONE
