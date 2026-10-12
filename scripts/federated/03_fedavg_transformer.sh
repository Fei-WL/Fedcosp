#!/usr/bin/env bash
# FedCoSP 正式实验 §6 第 3 项：Transformer 从零训练的 FedAvg 对照（完整 Setting2，14 客户端）
# 用法：bash scripts/federated/03_fedavg_transformer.sh <GPU_ID> [额外参数...]
#
# 超参数沿用上游分类脚本（scripts/classification/CWRU_HP0_1024/base/*.sh）里的取值。

export CUDA_VISIBLE_DEVICES=${1:-2}
shift 2>/dev/null || true

# ---------------------------------------------------------------- 运行环境
DEFAULT_PY=$HOME/miniconda3/envs/qwen35/bin/python
PYTHON=${PYTHON:-$([ -x "$DEFAULT_PY" ] && echo "$DEFAULT_PY" || echo python)}
export TMPDIR=${TMPDIR:-$HOME/tmp}
mkdir -p "$TMPDIR"

# ---------------------------------------------------------------- 数据
# 两个 setting 共用同一份正式协议配置，只有 --setting 不同；可在外部用 SETTING= 覆盖。
CONFIG=${CONFIG:-configs/fedcosp/rotatebearing_setting2.json}
SETTING=${SETTING:-Setting2}

# ---------------------------------------------------------------- 联邦协议
# ROUNDS 是**上限预算**：连续 PATIENCE 轮 VAL 客户端宏平均 macro-F1 没有提升就提前停。
ROUNDS=100
LOCAL_EPOCHS=1
PATIENCE=10
MIN_ROUNDS=5
PARTICIPATION=1.0
ALGORITHM=fedavg
BATCH_SIZE=32
NUM_WORKERS=4
OPTIMIZER=radam
LR=0.001
WEIGHT_DECAY=0.0
SEED=3407

# ---------------------------------------------------------------- 模型
MODEL=Transformer
D_MODEL=128
D_FF=512
E_LAYERS=3
N_HEADS=8
DROPOUT=0.1
EMBEDDING_POSITION=all

# ---------------------------------------------------------------- 产物
OUTPUT_DIR=outputs/${SETTING}_fedavg_transformer_seed${SEED}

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
    --num-workers $NUM_WORKERS \
    --optimizer $OPTIMIZER \
    --learning-rate $LR \
    --weight-decay $WEIGHT_DECAY \
    --seed $SEED \
    --model $MODEL \
    --d-model $D_MODEL \
    --d-ff $D_FF \
    --e-layers $E_LAYERS \
    --n-heads $N_HEADS \
    --dropout $DROPOUT \
    --embedding-position $EMBEDDING_POSITION \
    --output-dir $OUTPUT_DIR \
    "$@"
