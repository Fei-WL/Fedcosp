#!/bin/bash
set -uo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
bash scripts/v2/run_norm_screen_4090.sh cuda:0 Setting1_M3_clean norm_gn_M3 gn
bash scripts/v2/run_norm_screen_4090.sh cuda:0 Setting1_M3_clean norm_ln_M3 ln
