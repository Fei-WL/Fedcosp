#!/bin/bash
set -uo pipefail
cd /home/fwl/Project/fedcosp
PY=$HOME/miniconda3/envs/qwen35/bin/python; export PY; export TMPDIR=$HOME/tmp; export FEDCOSP_DATA_ROOT=/home/fwl/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean
echo "START step2dev_s123"
$PY -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --rounds 100 --seed 123 --device cuda:3 --out "$OUT/step2dev_s123" --mode shared_only --cl-peer-weight 0.2 --fedprox-mu 0.01 --cl-peer-mask-missing --peer-anchor-alpha 0.5 > "$OUT/step2dev_s123.log" 2>&1
$PY -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --run-dir "$OUT/step2dev_s123" --out "$OUT/step2dev_s123/_zs.json" --device cuda:3 --skip-motif --use-saved-protos > "$OUT/step2dev_s123/_zs.log" 2>&1
$PY -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --run-dir "$OUT/step2dev_s123" --out "$OUT/step2dev_s123/head_ft.json" --device cuda:3 --mode head --epochs 10 --lr 1e-3 --use-saved-protos > "$OUT/step2dev_s123/head_ft.log" 2>&1
echo "END step2dev_s123"
echo "START step2dev_s2025"
$PY -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --rounds 100 --seed 2025 --device cuda:3 --out "$OUT/step2dev_s2025" --mode shared_only --cl-peer-weight 0.2 --fedprox-mu 0.01 --cl-peer-mask-missing --peer-anchor-alpha 0.5 > "$OUT/step2dev_s2025.log" 2>&1
$PY -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --run-dir "$OUT/step2dev_s2025" --out "$OUT/step2dev_s2025/_zs.json" --device cuda:3 --skip-motif --use-saved-protos > "$OUT/step2dev_s2025/_zs.log" 2>&1
$PY -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --run-dir "$OUT/step2dev_s2025" --out "$OUT/step2dev_s2025/head_ft.json" --device cuda:3 --mode head --epochs 10 --lr 1e-3 --use-saved-protos > "$OUT/step2dev_s2025/head_ft.log" 2>&1
echo "END step2dev_s2025"
echo step2dev_DONE
