#!/usr/bin/env bash
# FedCoSP 正式实验 §6 第 1 项：每客户端 local-only 二分类基线（Setting2，MOMENT-1-base）
# 用法：bash scripts/federated/01_local_only.sh <GPU_ID> [额外参数...]
#
# local_only 不做聚合：所有客户端从同一个初始状态出发，各自本地训练 rounds × local_epochs 个 epoch，
# 最后用各自的最佳 checkpoint 在各客户端 TEST 上评估。

export CUDA_VISIBLE_DEVICES=${1:-2}
shift 2>/dev/null || true

# ---------------------------------------------------------------- 运行环境
DEFAULT_PY=$HOME/miniconda3/envs/qwen35/bin/python
PYTHON=${PYTHON:-$([ -x "$DEFAULT_PY" ] && echo "$DEFAULT_PY" || echo python)}
export TMPDIR=${TMPDIR:-$HOME/tmp}
mkdir -p "$TMPDIR"

# ---------------------------------------------------------------- 数据
# 两个 setting 共用同一份正式协议配置，只有 --setting 不同；
# 也可以在外部用 SETTING=Setting1 bash ... 覆盖。
CONFIG=${CONFIG:-configs/fedcosp/rotatebearing_setting2.json}
SETTING=${SETTING:-Setting2}

# ---------------------------------------------------------------- 联邦协议
# ROUNDS 是**上限预算**：连续 PATIENCE 轮 VAL 客户端宏平均 macro-F1 没有提升就提前停。
# local_only 另外按同一指标逐个客户端保留各自最佳轮次（等价于每个客户端单独 early stopping）。
ROUNDS=20
LOCAL_EPOCHS=1
PATIENCE=5
MIN_ROUNDS=2
PARTICIPATION=1.0
BATCH_SIZE=64
OPTIMIZER=radam
LR=0.001
SEED=3407
ALGORITHM=local_only

# ---------------------------------------------------------------- 模型
MODEL=MOMENT
MODEL_PATH=$HOME/Project/fedcosp/pretrained/MOMENT-1-base

# ---------------------------------------------------------------- 产物
OUTPUT_DIR=outputs/${SETTING}_local_only_moment_seed${SEED}

cd "$(dirname "$0")/../.." || exit 1

$PYTHON -u run_federated.py \
    --config $CONFIG \
    --setting $SETTING \
    --algorithm $ALGORITHM \
    --rounds $ROUNDS \
    --local-epochs $LOCAL_EPOCHS \
    --patience $PATIENCE \
    --min-rounds $MIN_ROUNDS \
    --participation $PARTICIPATION \
    --batch-size $BATCH_SIZE \
    --optimizer $OPTIMIZER \
    --learning-rate $LR \
    --seed $SEED \
    --model $MODEL \
    --model-path $MODEL_PATH \
    --output-dir $OUTPUT_DIR \
    "$@"
