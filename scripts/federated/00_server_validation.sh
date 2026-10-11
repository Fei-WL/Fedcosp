#!/usr/bin/env bash
# FedCoSP 方案 §3 步骤 3 的服务器一轮一 epoch 验证（代码门槛，不是实验结果）
# 用法：bash scripts/federated/00_server_validation.sh <GPU_ID> [额外参数...]
#   例：bash scripts/federated/00_server_validation.sh 2
#       bash scripts/federated/00_server_validation.sh 2 --clients Client1,Client2 --local-max-batches 2

export CUDA_VISIBLE_DEVICES=${1:-2}
shift 2>/dev/null || true

# ---------------------------------------------------------------- 运行环境
DEFAULT_PY=$HOME/miniconda3/envs/qwen35/bin/python
PYTHON=${PYTHON:-$([ -x "$DEFAULT_PY" ] && echo "$DEFAULT_PY" || echo python)}
export TMPDIR=${TMPDIR:-$HOME/tmp}
mkdir -p "$TMPDIR"

# ---------------------------------------------------------------- 数据
CONFIG=configs/fedcosp/server_validation_setting1.json
SETTING=Setting1

# ---------------------------------------------------------------- 联邦协议（§3：1 轮 1 epoch 全参与）
ALGORITHM=fedavg
ROUNDS=1
LOCAL_EPOCHS=1
PARTICIPATION=1.0
BATCH_SIZE=32
OPTIMIZER=radam
LR=0.001
SEED=3407

# ---------------------------------------------------------------- 模型（从零训练的对照）
MODEL=Transformer

# ---------------------------------------------------------------- 产物
OUTPUT_DIR=outputs/server_validation_setting1

cd "$(dirname "$0")/../.." || exit 1

$PYTHON -u run_federated.py \
    --config $CONFIG \
    --setting $SETTING \
    --algorithm $ALGORITHM \
    --rounds $ROUNDS \
    --local-epochs $LOCAL_EPOCHS \
    --participation $PARTICIPATION \
    --batch-size $BATCH_SIZE \
    --optimizer $OPTIMIZER \
    --learning-rate $LR \
    --seed $SEED \
    --model $MODEL \
    --output-dir $OUTPUT_DIR \
    "$@"
