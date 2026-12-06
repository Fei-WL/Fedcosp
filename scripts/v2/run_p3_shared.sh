#!/usr/bin/env bash
# P3-base/mask（共享主干版）：原型迁移需要公共嵌入空间，shared_only 才是正确口径
set -euo pipefail
cd /home/fwl/Project/fedcosp
export PY="${PY:-$HOME/miniconda3/envs/qwen35/bin/python}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export FEDCOSP_DATA_ROOT="${FEDCOSP_DATA_ROOT:-/home/fwl/Project/dataset/RotateBearing}"
mkdir -p outputs/v2/setting1_m

run() {
  local name="$1" gpu="$2"; shift 2
  echo "[$(date +%H:%M:%S)] START ${name} (${gpu})"
  "$PY" -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting Setting1_M --rounds 100 --seed 3407 \
        --device "$gpu" --out "outputs/v2/setting1_m/${name}" "$@" \
        > "outputs/v2/setting1_m/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

run M_base_shared cuda:2 --mode shared_only --motif --motif-slots 16 &
run M_mask_shared cuda:3 --mode shared_only --motif --motif-slots 16 --ce-mask &
wait
echo P3_SHARED_DONE
