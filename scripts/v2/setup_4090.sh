#!/bin/bash
set -e
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
BASE=/mnt/big_disk/wlfei/Project
cd "$BASE"
if [ ! -d fedcosp_v2 ]; then
  git clone git@gitee.com:feiwl/fedcosp.git fedcosp_v2
fi
cd fedcosp_v2
git pull --ff-only || true
echo "== commit =="
git log --oneline -1
echo "== data check =="
ls "$FEDCOSP_DATA_ROOT/00Base/Setting1" | head -3
echo "== gen Setting1_M =="
python -m scripts.data.make_moderate_protocol --setting-dir "$FEDCOSP_DATA_ROOT/00Base/Setting1" \
  --out-root "$FEDCOSP_DATA_ROOT/00Base" --out-name Setting1_M --seed 3407 2>&1 | tail -3
echo "== gen Setting1_M_dev =="
python -m scripts.data.make_moderate_protocol --setting-dir "$FEDCOSP_DATA_ROOT/00Base/Setting1" \
  --out-root "$FEDCOSP_DATA_ROOT/00Base" --out-name Setting1_M_dev --seed 2025 2>&1 | tail -3
echo "== gen Setting1_M1S =="
python -m scripts.data.make_oneshot_support --setting-dir "$FEDCOSP_DATA_ROOT/00Base/Setting1" \
  --protocol-dir "$FEDCOSP_DATA_ROOT/00Base/Setting1_M" \
  --out-root "$FEDCOSP_DATA_ROOT/00Base" --out-name Setting1_M1S --shots 1 --seed 3407 2>&1 | tail -3
echo "== manifests sha =="
sha256sum "$FEDCOSP_DATA_ROOT/00Base/Setting1_M/MANIFEST.json" \
          "$FEDCOSP_DATA_ROOT/00Base/Setting1_M_dev/MANIFEST.json" \
          "$FEDCOSP_DATA_ROOT/00Base/Setting1_M1S/MANIFEST_SUPPORT.json" 2>/dev/null | cut -c1-20
echo SETUP_DONE
