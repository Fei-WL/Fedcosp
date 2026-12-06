#!/bin/bash
set -uo pipefail
cd /home/fwl/Project/fedcosp
bash scripts/v2/run_norm_screen_a6000.sh cuda:3 Setting1_M_dev_clean norm_gn_Mdev gn
bash scripts/v2/run_norm_screen_a6000.sh cuda:3 Setting1_M_dev_clean norm_ln_Mdev ln
