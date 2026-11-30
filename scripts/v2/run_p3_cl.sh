#!/usr/bin/env bash
# P3-CL：在 motif 方法上加入对比学习目标（本地类原型 ProtoNCE / 跨客户端 peer 原型 ProtoNCE）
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
        --device "$gpu" --out "outputs/v2/setting1_m/${name}" \
        --mode shared_only --motif --motif-slots 16 "$@" \
        > "outputs/v2/setting1_m/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

run M_cl_local cuda:2 --cl-local-weight 0.1 &
run M_cl_peer cuda:3 --cl-peer-weight 0.1 &
wait
run M_cl_both cuda:2 --cl-local-weight 0.1 --cl-peer-weight 0.1 &
wait
echo P3_CL_DONE
