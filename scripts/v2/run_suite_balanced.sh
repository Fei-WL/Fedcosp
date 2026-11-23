#!/usr/bin/env bash
# v2 全套对照实验（均衡派生 Setting2，01Balanced）
#
# 四个 run 覆盖"共享 / coarse / 原型"三段贡献：
#   local_only  本地训练（无聚合、无 coarse、无原型）
#   shared_only 只聚合共享主干（无 coarse、无原型）
#   coarse_only 聚合 + coarse 损失（关闭原型项）
#   full        聚合 + coarse + 原型对比项
#
# 用法（A6000）：
#   cd ~/Project/fedcosp
#   export PY=$HOME/miniconda3/envs/qwen35/bin/python
#   bash scripts/v2/run_suite_balanced.sh
# 可用环境变量覆盖：SEED / ROUNDS / DEVICE / CONFIG / ONLY（逗号分隔 run 名）
set -euo pipefail

cd "$(dirname "$0")/../.."
export PY="${PY:-python}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export FEDCOSP_DATA_ROOT="${FEDCOSP_DATA_ROOT:-/home/fwl/Project/dataset/RotateBearing}"
mkdir -p "$TMPDIR" outputs/v2/suite

CONFIG="${CONFIG:-configs/v2/balanced_setting2.json}"
SEED="${SEED:-3407}"
ROUNDS="${ROUNDS:-100}"
DEVICE="${DEVICE:-cuda:0}"
ONLY="${ONLY:-local_only,shared_only,coarse_only,full}"

run_one() {
  local name="$1"; shift
  local mode="$1"; shift
  if [[ ",${ONLY}," != *",${name},"* ]]; then return 0; fi
  local out="outputs/v2/suite/${name}_seed${SEED}"
  echo ""
  echo "################ ${name}（mode=${mode} $*）→ ${out}"
  "$PY" -m v2.pipeline --config "$CONFIG" --mode "$mode" --rounds "$ROUNDS" \
        --seed "$SEED" --device "$DEVICE" --out "$out" "$@" || echo "!!! FAILED: ${name}"
}

run_one local_only  local_only
run_one shared_only shared_only
run_one coarse_only full --no-pem
run_one full        full

echo ""
echo "################ 汇总"
"$PY" - <<'PY' || true
import glob, json, os
rows = []
for path in sorted(glob.glob("outputs/v2/suite/*/summary.json")):
    payload = json.load(open(path, encoding="utf-8"))
    summary = payload.get("test_summary", {})
    coarse = payload.get("test_coarse_summary", {})
    rows.append((os.path.basename(os.path.dirname(path)), payload.get("mode"),
                 payload.get("best_round"), summary.get("client_macro_f1"),
                 summary.get("worst_client_f1"), coarse.get("client_macro_f1")))
print("%-26s %-12s %6s %10s %10s %10s" % ("run", "mode", "best", "fine_f1", "worst", "coarse"))
for name, mode, best, fine, worst, coarse_f1 in rows:
    print("%-26s %-12s %6s %10.4f %10.4f %10.4f"
          % (name, mode, best, fine, worst, coarse_f1))
PY
echo "SUITE_DONE"
