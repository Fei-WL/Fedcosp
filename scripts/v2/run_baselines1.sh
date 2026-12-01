#!/usr/bin/env bash
# 第一批原型联邦基线（同协议 Setting1_M、seed 3407、100 轮、shared_only）
set -euo pipefail
cd /home/fwl/Project/fedcosp
export PY="${PY:-$HOME/miniconda3/envs/qwen35/bin/python}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export FEDCOSP_DATA_ROOT="${FEDCOSP_DATA_ROOT:-/home/fwl/Project/dataset/RotateBearing}"
mkdir -p outputs/v2/setting1_m

run() {
  local name="$1"; local gpu="$2"; shift 2
  echo "[$(date +%H:%M:%S)] START ${name} (${gpu})"
  "$PY" -m v2.pipeline --config configs/v2/setting1_local.json \
        --setting Setting1_M --rounds 100 --seed 3407 \
        --device "$gpu" --out "outputs/v2/setting1_m/${name}" \
        --mode shared_only "$@" \
        > "outputs/v2/setting1_m/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
}

run M_bl_shared cuda:3 &
run M_bl_fedprox cuda:2 --fedprox-mu 0.01 &
wait
run M_bl_fedproto cuda:3 --proto-baseline fedproto --proto-weight 0.1 &
run M_bl_fedtgp cuda:2 --proto-baseline fedtgp --proto-weight 0.1 --proto-tau 0.1 --proto-margin 0.5 &
wait
run M_bl_fedgp cuda:3 --proto-baseline fedgp --proto-weight 0.1 &
run M_bl_fedsc cuda:2 --proto-baseline fedsc --proto-weight 0.1 &
wait
echo BL1_DONE
