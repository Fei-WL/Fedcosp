#!/usr/bin/env bash
# FedCoSP 超参筛选（S 阶段）。全量 Setting2、50 轮、patience=0（等预算比较）、seed 3407。
# 每批最多 4 个 run，各占一张 GPU；同批并行，批次之间串行。
#
# 用法：
#   bash scripts/fedcosp/00_sweep_setting2.sh 1          # 只跑第 1 批
#   bash scripts/fedcosp/00_sweep_setting2.sh all        # 1→2→3→4 自动接续
#   bash scripts/fedcosp/00_sweep_setting2.sh all 2      # 从第 2 批开始接续到 4
#
# 任务分配：
#   1 = base + 三个"关掉一项"的消融点（最关键，先跑）
#   2 = M 与 tau
#   3 = 权重上调方向
#   4 = 维度 + M3 子项 + warm-up 规则
#
# 注意：S 阶段的产物**不是结果**，只用于按 VAL 选超参（见 FEDCOSP_HYPERPARAMETER_PLAN.md §2）。

set -u
cd "$(dirname "$0")/../.."

PY="${PY:-$HOME/miniconda3/envs/qwen35/bin/python}"
CONFIG="${CONFIG:-configs/fedcosp/rotatebearing_fedcosp_setting2.json}"
ROUNDS="${ROUNDS:-50}"
SEED="${SEED:-3407}"
OUTROOT="outputs/sweep"
LOGDIR="outputs/logs/fedcosp_sweep"
mkdir -p "$OUTROOT" "$LOGDIR"

stamp() { date +%H:%M:%S; }
say()   { echo "[$(stamp)] $*"; }

wait_for_idle() {
  # 等所有 run_fedcosp 进程退出（用于批次收尾，也用于接入已在跑的批次）
  local waited=0
  while pgrep -f "[r]un_fedcosp.py" > /dev/null 2>&1; do
    if [ "$waited" -eq 0 ]; then say "等待在跑的 run 结束…"; fi
    sleep 60
    waited=$((waited + 60))
  done
  if [ "$waited" -gt 0 ]; then say "已空闲（等待 ${waited}s）"; fi
}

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
  say "启动 $name  gpu=$gpu  pid=$!"
}

summarize() {
  "$PY" - <<'PYEOF'
import glob
import json
import os

rows = []
for path in sorted(glob.glob(os.path.join("outputs", "sweep", "*", "summary.json"))):
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        continue
    rows.append((os.path.basename(os.path.dirname(path)),
                 data["best"]["metric"],
                 data["test_summary"]["client_macro_f1"],
                 data["test_summary"].get("client_macro_roc_auc"),
                 data["rounds_run"], data["rounds"]))
if not rows:
    print("（还没有可汇总的 run）")
else:
    rows.sort(key=lambda row: -row[1])
    print("%-14s %10s %10s %8s %8s" % ("run", "best_VAL", "TEST_F1", "TEST_AUC", "轮数"))
    for name, val, test_f1, auc, seen, total in rows:
        print("%-14s %10.4f %10.4f %8.4f %4d/%d"
              % (name, val, test_f1, -1.0 if auc is None else auc, seen, total))
PYEOF
}

run_batch() {   # run_batch <批次号>
  local batch="$1"
  say "======== 批次 $batch 开始 ========"
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader || true
  case "$batch" in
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
      echo "未知批次：$batch" >&2
      return 1
      ;;
  esac
  wait
  say "======== 批次 $batch 结束 ========"
  summarize
}

main() {
  local mode="${1:-1}"
  if [ "$mode" = "all" ]; then
    local start="${2:-1}"
    for batch in $(seq "$start" 4); do
      wait_for_idle
      run_batch "$batch"
    done
    say "全部批次完成（start=$start）"
    say "======== 累计汇总 ========"
    summarize
  else
    run_batch "$mode"
  fi
}

main "$@"
