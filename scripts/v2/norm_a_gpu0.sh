#!/bin/bash
set -uo pipefail
cd /home/fwl/Project/fedcosp
bash scripts/v2/run_norm_screen_a6000.sh cuda:0 Setting1_M_clean norm_gn_M gn
bash scripts/v2/run_norm_screen_a6000.sh cuda:0 Setting1_M_clean norm_ln_M ln
