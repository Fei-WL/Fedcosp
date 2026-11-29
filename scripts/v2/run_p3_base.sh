#!/usr/bin/env bash
# P3-base：中等协议 Setting1_M 下的本地基线 + motif 基线（原训练方式，无 CE mask）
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

run M_base_local cuda:2 --mode local_only &
run M_base_motif cuda:3 --mode proto_only --motif --motif-slots 16 &
wait
echo P3_BASE_DONE
