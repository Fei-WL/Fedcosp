#!/bin/bash
set -uo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean
echo "START step2m3_s123"
python -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M3_clean --rounds 100 --seed 123 --device cuda:1 --out "$OUT/step2m3_s123" --mode shared_only --cl-peer-weight 0.2 --fedprox-mu 0.01 --cl-peer-mask-missing --peer-anchor-alpha 0.5 > "$OUT/step2m3_s123.log" 2>&1
python -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json --setting Setting1_M3_clean --run-dir "$OUT/step2m3_s123" --out "$OUT/step2m3_s123/_zs.json" --device cuda:1 --skip-motif --use-saved-protos > "$OUT/step2m3_s123/_zs.log" 2>&1
python -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json --setting Setting1_M3_clean --run-dir "$OUT/step2m3_s123" --out "$OUT/step2m3_s123/head_ft.json" --device cuda:1 --mode head --epochs 10 --lr 1e-3 --use-saved-protos > "$OUT/step2m3_s123/head_ft.log" 2>&1
echo "END step2m3_s123"
echo "START step2m3_s2025"
python -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M3_clean --rounds 100 --seed 2025 --device cuda:1 --out "$OUT/step2m3_s2025" --mode shared_only --cl-peer-weight 0.2 --fedprox-mu 0.01 --cl-peer-mask-missing --peer-anchor-alpha 0.5 > "$OUT/step2m3_s2025.log" 2>&1
python -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json --setting Setting1_M3_clean --run-dir "$OUT/step2m3_s2025" --out "$OUT/step2m3_s2025/_zs.json" --device cuda:1 --skip-motif --use-saved-protos > "$OUT/step2m3_s2025/_zs.log" 2>&1
python -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json --setting Setting1_M3_clean --run-dir "$OUT/step2m3_s2025" --out "$OUT/step2m3_s2025/head_ft.json" --device cuda:1 --mode head --epochs 10 --lr 1e-3 --use-saved-protos > "$OUT/step2m3_s2025/head_ft.log" 2>&1
echo "END step2m3_s2025"
echo step2m3_DONE
