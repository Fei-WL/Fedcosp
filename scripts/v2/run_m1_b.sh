#!/usr/bin/env bash
# M1 首批：协议 B 上 motif 组合原型 vs 冻结槽位对照
set -euo pipefail
cd /home/fwl/Project/fedcosp
export PY="${PY:-$HOME/miniconda3/envs/qwen35/bin/python}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export FEDCOSP_DATA_ROOT="${FEDCOSP_DATA_ROOT:-/home/fwl/Project/dataset/RotateBearing}"
mkdir -p outputs/v2/setting1/m1

run() {
  local name="$1" gpu="$2"; shift 2
  echo "[$(date +%H:%M:%S)] START ${name} (${gpu})"
  "$PY" -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting Setting1_B --mode proto_only --rounds 100 --seed 3407 \
        --device "$gpu" --out "outputs/v2/setting1/m1/${name}" "$@" \
        > "outputs/v2/setting1/m1/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

run B_motif_m16 cuda:2 --motif --motif-slots 16 &
run B_motif_random_m16 cuda:3 --motif --motif-slots 16 --motif-random &
wait
echo M1_BATCH_DONE
