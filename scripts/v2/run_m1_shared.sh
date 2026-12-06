#!/usr/bin/env bash
# M1 机制验证：共享主干（公共嵌入空间）+ motif 组合原型
set -euo pipefail
cd /home/fwl/Project/fedcosp
export PY="${PY:-$HOME/miniconda3/envs/qwen35/bin/python}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export FEDCOSP_DATA_ROOT="${FEDCOSP_DATA_ROOT:-/home/fwl/Project/dataset/RotateBearing}"
mkdir -p outputs/v2/setting1/m1
"$PY" -m v2.pipeline --config configs/v2/setting1_local.json \
  --setting Setting1_B --mode shared_only --rounds 100 --seed 3407 \
  --device cuda:3 --out outputs/v2/setting1/m1/B_motif_shared \
  --motif --motif-slots 16 > outputs/v2/setting1/m1/B_motif_shared.log 2>&1
echo SHARED_DONE
