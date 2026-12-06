#!/bin/bash
# 4090 GPU0：combo 在 M_dev 与 M3 上顺序跑（5 seeds each）
set -uo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
bash scripts/v2/run_final2.sh cuda:0 Setting1_M_dev_clean combo_dev combo 1234 5678 9 123 2025
bash scripts/v2/run_final2.sh cuda:0 Setting1_M3_clean combo_m3 combo 1234 5678 9 123 2025
echo COMBO_DEVM3_4090_DONE
