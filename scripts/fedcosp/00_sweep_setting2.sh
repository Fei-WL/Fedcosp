#!/usr/bin/env bash
# FedCoSP 超参筛选（S 阶段）。全量 Setting2、50 轮、patience=0（等预算比较）、seed 3407。
# 每一批最多 4 个 run，各占一张 GPU；同一批并行，批次之间串行。
#
# 用法：bash scripts/fedcosp/00_sweep_setting2.sh <批次号>
#   1 = base + 三个"关掉一项"的消融点（最关键，先跑）
#   2 = M 与 tau
#   3 = 权重上调方向
#   4 = 维度 + F0b
#
# 注意：S 阶段的产物**不是结果**，只用于按 VAL 选超参（见 FEDCOSP_HYPERPARAMETER_PLAN.md §2）。

set -u
cd "$(dirname "$0")/../.."

PY="${PY:-$HOME/miniconda3/envs/qwen35/bin/python}"
CONFIG="${CONFIG:-configs/fedcosp/rotatebearing_fedcosp_setting2.json}"
ROUNDS="${ROUNDS:-50}"
SEED="${SEED:-3407}"
BATCH="${1:-1}"
OUTROOT="outputs/sweep"
LOGDIR="outputs/logs/fedcosp_sweep"
mkdir -p "$OUTROOT" "$LOGDIR"

launch() {   # launch <gpu> <name> [额外参数...]
  local gpu="$1"
  local name="$2"
  shift 2
  CUDA_VISIBLE_DEVICES="$gpu" TMPDIR=/home/fwl/tmp PYTHONIOENCODING=utf-8 \
    "$PY" -u run_fedcosp.py \
      --config "$CONFIG" \
      --rounds "$ROUNDS" \
      --seed "$SEED" \
      --set evaluation.patience=0 \
      --output-dir "$OUTROOT/$name" \
      "$@" > "$LOGDIR/$name.log" 2>&1 &
  echo "[$(date +%H:%M:%S)] 启动 $name  gpu=$gpu  pid=$!"
}

case "$BATCH" in
  1)
    launch 0 base
    launch 1 f0b_none \
      --set fedcosp.loss_weights.coarse=0 \
      --set fedcosp.loss_weights.match=0 \
      --set fedcosp.loss_weights.hierarchy=0 \
      --set fedcosp.loss_weights.residual=0 \
      --set fedcosp.loss_weights.topology=0
    launch 2 no_match --set fedcosp.loss_weights.match=0
    launch 3 no_residual --set fedcosp.loss_weights.residual=0
    ;;
  2)
    launch 0 m2 --set fedcosp.fault_prototypes=2
    launch 1 m6 --set fedcosp.fault_prototypes=6
    launch 2 tau005 --set fedcosp.prototype_temperature=0.05
    launch 3 tau02 --set fedcosp.prototype_temperature=0.2
    ;;
  3)
    launch 0 coarse1 --set fedcosp.loss_weights.coarse=1.0
    launch 1 match05 --set fedcosp.loss_weights.match=0.5
    launch 2 hier05 --set fedcosp.loss_weights.hierarchy=0.5
    launch 3 res02 --set fedcosp.loss_weights.residual=0.2
    ;;
  4)
    launch 0 shared256 --set model.params.shared_dim=256
    launch 1 no_hierarchy --set fedcosp.loss_weights.hierarchy=0
    launch 2 no_topology --set fedcosp.loss_weights.topology=0
    launch 3 warmup0 --set fedcosp.prototype_warmup_rounds=0
    ;;
  *)
    echo "未知批次：$BATCH" >&2
    exit 1
    ;;
esac

wait
echo "[$(date +%H:%M:%S)] 批次 $BATCH 全部结束"
"$PY" - "$BATCH" <<'PYEOF'
import glob
import json
import os
import sys

batch = sys.argv[1]
print("%-14s %10s %10s %8s" % ("run", "best_VAL", "TEST_F1", "rounds"))
for path in sorted(glob.glob(os.path.join("outputs", "sweep", "*", "summary.json"))):
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        continue
    print("%-14s %10.4f %10.4f %4d/%d"
          % (os.path.basename(os.path.dirname(path)),
             data["best"]["metric"], data["test_summary"]["client_macro_f1"],
             data["rounds_run"], data["rounds"]))
PYEOF
