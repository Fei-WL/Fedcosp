#!/bin/bash
# 清理 norm 筛查的所有训练/包装进程与半成品
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
for pat in "run_norm_screen" "norm_a_gpu" "norm_b_gpu" "v2.pipeline"; do
  pids=$(pgrep -f "$pat" || true)
  [ -n "$pids" ] && kill $pids 2>/dev/null
done
sleep 3
cd outputs/v2/setting1_m_clean
rm -rf norm_gn_* norm_ln_* norm_fedbn_* norm_*.log norm_a*.log norm_b*.log
echo "remaining: $(pgrep -f v2.pipeline | wc -l)"
echo CLEAN_DONE
