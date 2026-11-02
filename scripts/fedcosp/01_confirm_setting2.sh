#!/usr/bin/env bash
# C 阶段确认：Setting2 全量 14 客户端、100 轮、seed 3407，用配置里的 patience=15 /
# min_rounds=20 / stop_metric=client_macro_roc_auc。
#
# 三个 run 回答三个不同的问题（三者架构完全相同，只有"是否联邦聚合"与"辅助损失"不同）：
#
#   f0a_prime : algorithm=local_only、全部 lambda=0
#               = 同架构但不聚合 -> 与 F0b 的差值就是"联邦共享"的净效果
#   f0b_fed   : fedavg、全部 lambda=0
#               = 只共享投影（FedRep 风格），与 f0a_prime 配对使用
#   base_fed  : fedavg、完整 FedCoSP（M1+M2+M3 全开）
#
# 三者与已有的 F0a（单线性头、本地独立训练、100 轮、TEST 0.7302）一起构成
#   F0a -> f0a_prime  : 容量效应
#   f0a_prime -> f0b_fed : 共享效应
#   f0b_fed -> base_fed  : 方法模块效应
#
# 用法：bash scripts/fedcosp/01_confirm_setting2.sh

set -u
cd "$(dirname "$0")/../.."

PY="${PY:-$HOME/miniconda3/envs/qwen35/bin/python}"
CONFIG="${CONFIG:-configs/fedcosp/rotatebearing_fedcosp_setting2.json}"
ROUNDS="${ROUNDS:-100}"
SEED="${SEED:-3407}"
# 机器相关路径全部可用环境变量覆盖（见 configs/fedcosp/host_4090.env）
BASE_DIR="${FEDCOSP_BASE_DIR:-}"
DATA_ROOT="${FEDCOSP_DATA_ROOT:-}"
MODEL_PATH="${FEDCOSP_MODEL_PATH:-}"
OUTROOT="${OUTROOT:-outputs/confirm}"
LOGDIR="${LOGDIR:-outputs/logs/fedcosp_confirm}"
TMP_ROOT="${TMPDIR:-/tmp}"
mkdir -p "$OUTROOT" "$LOGDIR" "$TMP_ROOT"

stamp() { date +%H:%M:%S; }
say()   { echo "[$(stamp)] $*"; }

ZERO_LOSSES=(
  --set fedcosp.loss_weights.coarse=0
  --set fedcosp.loss_weights.match=0
  --set fedcosp.loss_weights.hierarchy=0
  --set fedcosp.loss_weights.residual=0
  --set fedcosp.loss_weights.topology=0
  --set fedcosp.topology_anchor=none
)

launch() {   # launch <gpu> <name> [额外参数...]
  local gpu="$1"
  local name="$2"
  shift 2
  local extra=()
  if [ -n "$DATA_ROOT" ]; then extra+=(--root "$DATA_ROOT"); fi
  if [ -n "$BASE_DIR" ]; then extra+=(--base-dir "$BASE_DIR"); fi
  if [ -n "$MODEL_PATH" ]; then extra+=(--set "model.path=$MODEL_PATH"); fi
  CUDA_VISIBLE_DEVICES="$gpu" TMPDIR="$TMP_ROOT" PYTHONIOENCODING=utf-8 \
    "$PY" -u run_fedcosp.py \
      --config "$CONFIG" \
      --rounds "$ROUNDS" \
      --seed "$SEED" \
      --output-dir "$OUTROOT/$name" \
      "${extra[@]}" \
      "$@" > "$LOGDIR/$name.log" 2>&1 &
  say "启动 $name  gpu=$gpu  pid=$!"
}

say "======== C 阶段确认开始（100 轮，seed $SEED）========"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader || true

launch 0 f0a_prime --set federated.algorithm=local_only "${ZERO_LOSSES[@]}"
launch 1 f0b_fed "${ZERO_LOSSES[@]}"
launch 2 base_fed

wait
say "======== C 阶段确认结束 ========"
"$PY" - <<'PYEOF'
import glob
import json
import os

print("%-12s %9s %5s %9s %9s %9s %8s" %
      ("run", "best_VAL", "bR", "TEST_F1", "balAcc", "TEST_AUC", "轮数"))
for path in sorted(glob.glob(os.path.join("outputs", "confirm", "*", "summary.json"))):
    name = os.path.basename(os.path.dirname(path))
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    test = data["test_summary"]
    best = data.get("best") or {}
    print("%-12s %9.4f %5s %9.4f %9.4f %9.4f %8s"
          % (name, best.get("val_client_macro_f1", float("nan")),
             best.get("round"), test["client_macro_f1"],
             test["client_macro_balanced_accuracy"], test["client_macro_roc_auc"],
             "%s/%s" % (data.get("rounds_run"), data.get("rounds"))))
PYEOF
