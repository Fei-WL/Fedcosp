#!/bin/bash
# Step3d：修复后的按签名组过滤 BN 共享（A6000 GPU3，seeds 1234/9/2025）
set -uo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export PY=python
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean
for seed in 5678 123; do
  name=step3d_s${seed}
  echo "[$(date +%H:%M:%S)] START ${name}"
  $PY -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M_clean \
    --rounds 100 --seed $seed --device cuda:1 --out $OUT/$name --mode shared_only \
    --cl-peer-weight 0.2 --fedprox-mu 0.01 --group-bn --group-bn-max-clients 3 \
    > $OUT/$name.log 2>&1
  echo "[$(date +%H:%M:%S)] END ${name}"
  $PY -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json \
    --setting Setting1_M_clean --run-dir $OUT/$name --out $OUT/$name/_zs.json \
    --device cuda:1 --skip-motif --use-saved-protos > $OUT/$name/_zs.log 2>&1
  $PY -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json \
    --setting Setting1_M_clean --run-dir $OUT/$name --out $OUT/$name/head_ft.json \
    --device cuda:1 --mode head --epochs 10 --lr 1e-3 --use-saved-protos > $OUT/$name/head_ft.log 2>&1
done
echo STEP3D_B_DONE
