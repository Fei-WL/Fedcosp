#!/bin/bash
set -uo pipefail
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean
echo "START parent_M_s2025"
python -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M_clean --rounds 100 --seed 2025 --device cuda:0 --out "$OUT/parent_M_s2025" --mode shared_only --cl-peer-weight 0.2 --fedprox-mu 0.01 --cl-peer-mask-missing --peer-anchor-alpha 0.5 --parent-loss-weight 0.1 > "$OUT/parent_M_s2025.log" 2>&1
python -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json --setting Setting1_M_clean --run-dir "$OUT/parent_M_s2025" --out "$OUT/parent_M_s2025/_zs.json" --device cuda:0 --skip-motif --use-saved-protos > "$OUT/parent_M_s2025/_zs.log" 2>&1
python -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json --setting Setting1_M_clean --run-dir "$OUT/parent_M_s2025" --out "$OUT/parent_M_s2025/head_ft.json" --device cuda:0 --mode head --epochs 10 --lr 1e-3 --use-saved-protos > "$OUT/parent_M_s2025/head_ft.log" 2>&1
echo "END parent_M_s2025"
echo parent_M_DONE
echo "START parent_M3_s1234"
python -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M3_clean --rounds 100 --seed 1234 --device cuda:0 --out "$OUT/parent_M3_s1234" --mode shared_only --cl-peer-weight 0.2 --fedprox-mu 0.01 --cl-peer-mask-missing --peer-anchor-alpha 0.5 --parent-loss-weight 0.1 > "$OUT/parent_M3_s1234.log" 2>&1
python -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json --setting Setting1_M3_clean --run-dir "$OUT/parent_M3_s1234" --out "$OUT/parent_M3_s1234/_zs.json" --device cuda:0 --skip-motif --use-saved-protos > "$OUT/parent_M3_s1234/_zs.log" 2>&1
python -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json --setting Setting1_M3_clean --run-dir "$OUT/parent_M3_s1234" --out "$OUT/parent_M3_s1234/head_ft.json" --device cuda:0 --mode head --epochs 10 --lr 1e-3 --use-saved-protos > "$OUT/parent_M3_s1234/head_ft.log" 2>&1
echo "END parent_M3_s1234"
echo "START parent_M3_s5678"
python -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M3_clean --rounds 100 --seed 5678 --device cuda:0 --out "$OUT/parent_M3_s5678" --mode shared_only --cl-peer-weight 0.2 --fedprox-mu 0.01 --cl-peer-mask-missing --peer-anchor-alpha 0.5 --parent-loss-weight 0.1 > "$OUT/parent_M3_s5678.log" 2>&1
python -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json --setting Setting1_M3_clean --run-dir "$OUT/parent_M3_s5678" --out "$OUT/parent_M3_s5678/_zs.json" --device cuda:0 --skip-motif --use-saved-protos > "$OUT/parent_M3_s5678/_zs.log" 2>&1
python -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json --setting Setting1_M3_clean --run-dir "$OUT/parent_M3_s5678" --out "$OUT/parent_M3_s5678/head_ft.json" --device cuda:0 --mode head --epochs 10 --lr 1e-3 --use-saved-protos > "$OUT/parent_M3_s5678/head_ft.log" 2>&1
echo "END parent_M3_s5678"
