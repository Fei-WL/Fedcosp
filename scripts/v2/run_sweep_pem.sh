#!/usr/bin/env bash
# 第二轮迭代：coarse 基线跑到收敛 + 原型项的两个方向（降权重 / 降槽位数）
#
# 背景（首轮，TRAIN 均衡 + VAL/TEST 自然，FedBN 默认，seed 3407）：
#   local_only 0.9657 | shared_only 0.9050 | coarse_only 0.9104 (best round 99，还没收敛)
#                                                    | full 0.9004（原型项 -0.010）
# 因此本轮三件事：把 coarse 基线给足轮次；原型项权重减半；M=3。
set -euo pipefail

cd "$(dirname "$0")/../.."
export PY="${PY:-python}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export FEDCOSP_DATA_ROOT="${FEDCOSP_DATA_ROOT:-/home/fwl/Project/dataset/RotateBearing}"
mkdir -p "$TMPDIR" outputs/v2/suite2

CONFIG="${CONFIG:-configs/v2/balancedtrain_setting2.json}"
SEED="${SEED:-3407}"
DEVICE="${DEVICE:-cuda:0}"
ROUNDS="${ROUNDS:-200}"

run_one() {
  local name="$1"; shift
  echo ""
  echo "################ ${name} → outputs/v2/suite2/${name}"
  "$PY" -m v2.pipeline --config "$CONFIG" --rounds "$ROUNDS" --seed "$SEED" \
        --device "$DEVICE" --patience 30 --out "outputs/v2/suite2/${name}" "$@" \
        2>&1 | grep -E "^\[r|TEST（|bank:" | tail -8 || true
  echo "---- ${name} done"
}

# 1) coarse 基线给足轮次（首轮 best round 99 = 撞上限）
run_one coarse_r200 --mode full --no-pem
# 2) 原型项权重减半（align/sep 0.05、balance 0.02）
run_one full_lowlam_r200 --mode full --align 0.05 --sep 0.05 --balance 0.02
# 3) 槽位数 3（K_f=3/4 的更保守选择）
run_one full_m3_r200 --mode full --slots 3

echo ""
echo "################ 汇总（suite2）"
"$PY" - <<'PY' || true
import glob, json, os
rows = []
for path in sorted(glob.glob("outputs/v2/suite2/*/summary.json")):
    payload = json.load(open(path, encoding="utf-8"))
    s, c = payload["test_summary"], payload["test_coarse_summary"]
    rows.append((os.path.basename(os.path.dirname(path)), payload["best_round"],
                 s["client_macro_f1"], s["worst_client_f1"], c["client_macro_f1"]))
print("%-22s %6s %10s %10s %10s" % ("run", "best", "fine", "worst", "coarse"))
for name, best, fine, worst, coarse in rows:
    print("%-22s %6s %10.4f %10.4f %10.4f" % (name, best, fine, worst, coarse))
PY
echo "SWEEP2_DONE"
