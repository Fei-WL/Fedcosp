#!/bin/bash
set -uo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
bash scripts/v2/run_norm_screen_4090.sh cuda:1 Setting1_M_dev_clean norm_fedbn_Mdev fedbn
bash scripts/v2/run_norm_screen_4090.sh cuda:1 Setting1_M3_clean norm_fedbn_M3 fedbn
