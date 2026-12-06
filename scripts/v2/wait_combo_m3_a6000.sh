#!/bin/bash
# A6000：等 combo M 跑完后，用 GPU0 继续跑 combo_m3（5 seeds）
cd /home/fwl/Project/fedcosp
OUT=outputs/v2/setting1_m_clean
while ! grep -q DONE_combo "$OUT/combo_m.log" 2>/dev/null; do sleep 30; done
bash scripts/v2/run_final2.sh cuda:0 Setting1_M3_clean combo_m3 combo 1234 5678 9 123 2025 > "$OUT/combo_m3.log" 2>&1
echo COMBO_M3_LAUNCH_DONE
