#!/bin/bash
set -uo pipefail
cd /home/fwl/Project/fedcosp
PY=$HOME/miniconda3/envs/qwen35/bin/python; export PY; export TMPDIR=$HOME/tmp; export FEDCOSP_DATA_ROOT=/home/fwl/Project/dataset/RotateBearing
OUT=outputs/v2/setting1_m_clean
echo "START fedsc_faithful_Mdev_s1234"
$PY -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --rounds 100 --seed 1234 --device cuda:3 --out "$OUT/fedsc_faithful_Mdev_s1234" --mode shared_only --proto-baseline fedsc_faithful > "$OUT/fedsc_faithful_Mdev_s1234.log" 2>&1
$PY -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --run-dir "$OUT/fedsc_faithful_Mdev_s1234" --out "$OUT/fedsc_faithful_Mdev_s1234/_zs.json" --device cuda:3 --skip-motif --use-saved-protos > "$OUT/fedsc_faithful_Mdev_s1234/_zs.log" 2>&1
$PY -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --run-dir "$OUT/fedsc_faithful_Mdev_s1234" --out "$OUT/fedsc_faithful_Mdev_s1234/head_ft.json" --device cuda:3 --mode head --epochs 10 --lr 1e-3 --use-saved-protos > "$OUT/fedsc_faithful_Mdev_s1234/head_ft.log" 2>&1
echo "END fedsc_faithful_Mdev_s1234"
echo "START fedsc_faithful_Mdev_s5678"
$PY -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --rounds 100 --seed 5678 --device cuda:3 --out "$OUT/fedsc_faithful_Mdev_s5678" --mode shared_only --proto-baseline fedsc_faithful > "$OUT/fedsc_faithful_Mdev_s5678.log" 2>&1
$PY -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --run-dir "$OUT/fedsc_faithful_Mdev_s5678" --out "$OUT/fedsc_faithful_Mdev_s5678/_zs.json" --device cuda:3 --skip-motif --use-saved-protos > "$OUT/fedsc_faithful_Mdev_s5678/_zs.log" 2>&1
$PY -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --run-dir "$OUT/fedsc_faithful_Mdev_s5678" --out "$OUT/fedsc_faithful_Mdev_s5678/head_ft.json" --device cuda:3 --mode head --epochs 10 --lr 1e-3 --use-saved-protos > "$OUT/fedsc_faithful_Mdev_s5678/head_ft.log" 2>&1
echo "END fedsc_faithful_Mdev_s5678"
echo "START fedsc_faithful_Mdev_s9"
$PY -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --rounds 100 --seed 9 --device cuda:3 --out "$OUT/fedsc_faithful_Mdev_s9" --mode shared_only --proto-baseline fedsc_faithful > "$OUT/fedsc_faithful_Mdev_s9.log" 2>&1
$PY -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --run-dir "$OUT/fedsc_faithful_Mdev_s9" --out "$OUT/fedsc_faithful_Mdev_s9/_zs.json" --device cuda:3 --skip-motif --use-saved-protos > "$OUT/fedsc_faithful_Mdev_s9/_zs.log" 2>&1
$PY -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --run-dir "$OUT/fedsc_faithful_Mdev_s9" --out "$OUT/fedsc_faithful_Mdev_s9/head_ft.json" --device cuda:3 --mode head --epochs 10 --lr 1e-3 --use-saved-protos > "$OUT/fedsc_faithful_Mdev_s9/head_ft.log" 2>&1
echo "END fedsc_faithful_Mdev_s9"
echo "START fedsc_faithful_Mdev_s123"
$PY -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --rounds 100 --seed 123 --device cuda:3 --out "$OUT/fedsc_faithful_Mdev_s123" --mode shared_only --proto-baseline fedsc_faithful > "$OUT/fedsc_faithful_Mdev_s123.log" 2>&1
$PY -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --run-dir "$OUT/fedsc_faithful_Mdev_s123" --out "$OUT/fedsc_faithful_Mdev_s123/_zs.json" --device cuda:3 --skip-motif --use-saved-protos > "$OUT/fedsc_faithful_Mdev_s123/_zs.log" 2>&1
$PY -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --run-dir "$OUT/fedsc_faithful_Mdev_s123" --out "$OUT/fedsc_faithful_Mdev_s123/head_ft.json" --device cuda:3 --mode head --epochs 10 --lr 1e-3 --use-saved-protos > "$OUT/fedsc_faithful_Mdev_s123/head_ft.log" 2>&1
echo "END fedsc_faithful_Mdev_s123"
echo "START fedsc_faithful_Mdev_s2025"
$PY -m v2.pipeline --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --rounds 100 --seed 2025 --device cuda:3 --out "$OUT/fedsc_faithful_Mdev_s2025" --mode shared_only --proto-baseline fedsc_faithful > "$OUT/fedsc_faithful_Mdev_s2025.log" 2>&1
$PY -m scripts.analysis.eval_zeroshot_baselines --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --run-dir "$OUT/fedsc_faithful_Mdev_s2025" --out "$OUT/fedsc_faithful_Mdev_s2025/_zs.json" --device cuda:3 --skip-motif --use-saved-protos > "$OUT/fedsc_faithful_Mdev_s2025/_zs.log" 2>&1
$PY -m scripts.analysis.head_finetune --config configs/v2/setting1_local.json --setting Setting1_M_dev_clean --run-dir "$OUT/fedsc_faithful_Mdev_s2025" --out "$OUT/fedsc_faithful_Mdev_s2025/head_ft.json" --device cuda:3 --mode head --epochs 10 --lr 1e-3 --use-saved-protos > "$OUT/fedsc_faithful_Mdev_s2025/head_ft.log" 2>&1
echo "END fedsc_faithful_Mdev_s2025"
echo fedsc_faithful_Mdev_DONE
