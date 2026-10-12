#!/usr/bin/env bash
# FedCoSP 正式实验 §6 第 2 项：MOMENT-1-base + FedAvg 二分类基线（完整 Setting2，14 客户端）
# 用法：bash scripts/federated/02_fedavg_moment.sh <GPU_ID> [额外参数...]
#
# 骨干冻结在 embedding 模式，服务器只聚合线性头（每客户端 1,538 个参数）。

export CUDA_VISIBLE_DEVICES=${1:-2}
shift 2>/dev/null || true

# ---------------------------------------------------------------- 运行环境
DEFAULT_PY=$HOME/miniconda3/envs/qwen35/bin/python
PYTHON=${PYTHON:-$([ -x "$DEFAULT_PY" ] && echo "$DEFAULT_PY" || echo python)}
export TMPDIR=${TMPDIR:-$HOME/tmp}
mkdir -p "$TMPDIR"

# ---------------------------------------------------------------- 数据
# 两个 setting 共用同一份正式协议配置，只有 --setting 不同；
# 也可以在外部用 SETTING=Setting1 bash ... 覆盖（驱动脚本就是这么分卡的）。
CONFIG=${CONFIG:-configs/fedcosp/rotatebearing_setting2.json}
SETTING=${SETTING:-Setting2}
# 任务口径：shared = 共享 normal/fault 二分类（联邦聚合目前只支持这一种）。
# 多分类要走“共享语义头 + 客户端私有 4/5 类头”，共享–私有模块尚未实现（方案 §7）。
TARGET=shared

# ---------------------------------------------------------------- 联邦协议
# ROUNDS 是**上限预算**：连续 PATIENCE 轮 VAL 客户端宏平均 macro-F1 没有提升就提前停。
ROUNDS=100
LOCAL_EPOCHS=1
PATIENCE=10
MIN_ROUNDS=5
PARTICIPATION=1.0
BATCH_SIZE=64
NUM_WORKERS=4
OPTIMIZER=radam
LR=0.001
WEIGHT_DECAY=0.0
SEED=3407
ALGORITHM=fedavg

# ---------------------------------------------------------------- 模型
MODEL=MOMENT
MODEL_PATH=$HOME/Project/fedcosp/pretrained/MOMENT-1-base

# ---------------------------------------------------------------- 产物
OUTPUT_DIR=outputs/${SETTING}_fedavg_moment_seed${SEED}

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
    --weight-decay $WEIGHT_DECAY \
    --seed $SEED \
    --model $MODEL \
    --model-path $MODEL_PATH \
    --output-dir $OUTPUT_DIR \
    "$@"
