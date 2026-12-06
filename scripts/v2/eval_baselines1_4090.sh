#!/bin/bash
set -euo pipefail
export PATH=/mnt/big_disk/wlfei/anaconda3/envs/torch/bin:$PATH
export FEDCOSP_DATA_ROOT=/mnt/big_disk/wlfei/Project/dataset/RotateBearing
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
CFG=configs/v2/setting1_local.json
for f in M_bl_shared M_bl_fedprox M_bl_fedproto M_bl_fedtgp M_bl_fedgp M_bl_fedsc M_base_local; do
  echo "=== $f ==="
  python -m scripts.analysis.eval_zeroshot_baselines --config $CFG --setting Setting1_M \
    --run-dir outputs/v2/setting1_m/$f \
    --out outputs/v2/setting1_m/${f}_zs.json \
    --device cuda:3 --skip-motif --use-saved-protos 2>&1 | tail -7
done
echo "=== M_cl_peer_w03 hybrid ==="
python -m scripts.analysis.eval_zeroshot_baselines --config $CFG --setting Setting1_M \
  --run-dir outputs/v2/setting1_m/M_cl_peer_w03 \
  --out outputs/v2/setting1_m/M_cl_peer_w03_zs_hybrid.json --device cuda:3 2>&1 | tail -7
echo "=== M_cl_peer_w03 donor-only ==="
python -m scripts.analysis.eval_zeroshot_baselines --config $CFG --setting Setting1_M \
  --run-dir outputs/v2/setting1_m/M_cl_peer_w03 \
  --out outputs/v2/setting1_m/M_cl_peer_w03_zs_donor.json --device cuda:3 --skip-motif 2>&1 | tail -7
echo EVAL_DONE
