#!/bin/bash
# Step2：CL-peer 缺失类负排斥屏蔽 + 单 donor anchor（5 seeds）
set -uo pipefail
cd /home/fwl/Project/fedcosp
export PY="$HOME/miniconda3/envs/qwen35/bin/python"
export TMPDIR="$HOME/tmp"
export FEDCOSP_DATA_ROOT="/home/fwl/Project/dataset/RotateBearing"
OUT=outputs/v2/setting1_m_clean
for seed in 1234 5678 9 123 2025; do
  name=step2_s${seed}
  echo "[$(date +%H:%M:%S)] START ${name}"
  $PY -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M_clean \
    --rounds 100 --seed $seed --device cuda:0 --out $OUT/$name --mode shared_only \
    --cl-peer-weight 0.2 --fedprox-mu 0.01 --cl-peer-mask-missing --peer-anchor-alpha 0.5 \
    > $OUT/$name.log 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
  $PY -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json \
    --setting Setting1_M_clean --run-dir $OUT/$name --out $OUT/$name/_zs.json \
    --device cuda:0 --skip-motif > $OUT/$name/_zs.log 2>&1
  $PY -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json \
    --setting Setting1_M_clean --run-dir $OUT/$name --out $OUT/$name/head_ft.json \
    --device cuda:0 --mode head --epochs 10 --lr 1e-3 > $OUT/$name/head_ft.log 2>&1
done
echo STEP2_DONE
