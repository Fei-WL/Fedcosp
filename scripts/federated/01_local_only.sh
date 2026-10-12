#!/usr/bin/env bash
# FedCoSP 正式实验 §6 第 1 项：每客户端 local-only **多分类**基线（MOMENT-1-base）
# 用法：bash scripts/federated/01_local_only.sh <GPU_ID> [额外参数...]
#
# 任务口径 = local：每个客户端用**自己的** 4/5 类标签空间训一个私有诊断头
# （CWRU 4 类、PU/SEU 5 类），类别数取自各自 desc.json。不做跨数据源的类别合并。
# local_only 不聚合：各客户端从自己的初始化出发，各自本地训练 rounds × local_epochs 个 epoch，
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
# 任务口径：local = 每客户端自己的 4/5 类私有多分类头；shared = 共享 normal/fault 二分类
TARGET=local

# ---------------------------------------------------------------- 联邦协议
# ROUNDS 是**上限预算**；早停判据是“全部客户端都各自停滞”（每个客户端保留自己的最佳轮次）。
ROUNDS=100
LOCAL_EPOCHS=1
PATIENCE=10
MIN_ROUNDS=5
PARTICIPATION=1.0
BATCH_SIZE=64
NUM_WORKERS=4
OPTIMIZER=radam
LR=0.001
SEED=3407
ALGORITHM=local_only

# ---------------------------------------------------------------- 模型
MODEL=MOMENT
MODEL_PATH=$HOME/Project/fedcosp/pretrained/MOMENT-1-base

# ---------------------------------------------------------------- 产物
OUTPUT_DIR=outputs/${SETTING}_local_only_multiclass_moment_seed${SEED}

cd "$(dirname "$0")/../.." || exit 1

$PYTHON -u run_federated.py \
    --config $CONFIG \
    --setting $SETTING \
    --target $TARGET \
    --algorithm $ALGORITHM \
    --rounds $ROUNDS \
    --local-epochs $LOCAL_EPOCHS \
    --patience $PATIENCE \
    --min-rounds $MIN_ROUNDS \
    --participation $PARTICIPATION \
    --batch-size $BATCH_SIZE \
    --num-workers $NUM_WORKERS \
    --optimizer $OPTIMIZER \
    --learning-rate $LR \
    --seed $SEED \
    --model $MODEL \
    --model-path $MODEL_PATH \
    --output-dir $OUTPUT_DIR \
    "$@"
