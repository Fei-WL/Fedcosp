#!/usr/bin/env bash
# CL-peer w=0.3 在硬协议 B 上的压力测试 + 第二个 seed（2025）稳定性
set -euo pipefail
cd /home/fwl/Project/fedcosp
export PY="${PY:-$HOME/miniconda3/envs/qwen35/bin/python}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export FEDCOSP_DATA_ROOT="${FEDCOSP_DATA_ROOT:-/home/fwl/Project/dataset/RotateBearing}"
mkdir -p outputs/v2/setting1_m outputs/v2/setting1

echo "[$(date +%H:%M:%S)] START hard_B_cl_peer_w03"
"$PY" -m v2.pipeline --config configs/v2/setting1_local.json \
  --setting Setting1_B --rounds 100 --seed 3407 --device cuda:3 \
  --out outputs/v2/setting1/hard_B_cl_peer_w03 \
  --mode shared_only --motif --motif-slots 16 --cl-peer-weight 0.3 \
  > outputs/v2/setting1/hard_B_cl_peer_w03.log 2>&1
echo "[$(date +%H:%M:%S)] END hard_B_cl_peer_w03"

echo "[$(date +%H:%M:%S)] START M_cl_peer_w03_s2025"
"$PY" -m v2.pipeline --config configs/v2/setting1_local.json \
  --setting Setting1_M --rounds 100 --seed 2025 --device cuda:3 \
  --out outputs/v2/setting1_m/M_cl_peer_w03_s2025 \
  --mode shared_only --motif --motif-slots 16 --cl-peer-weight 0.3 \
  > outputs/v2/setting1_m/M_cl_peer_w03_s2025.log 2>&1
echo "[$(date +%H:%M:%S)] END M_cl_peer_w03_s2025"
echo CL_HARD_SEED_DONE
