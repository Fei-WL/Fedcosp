#!/usr/bin/env bash
# FedCoSP 正式实验 §6 第 4 项：FedProx（区分统计异质性与优化不稳定性），MOMENT-1-base + Setting2
# 用法：bash scripts/federated/04_fedprox_moment.sh <GPU_ID> [额外参数...]
#
# 与 02_fedavg_moment.sh 唯一的差别是算法与近端系数 MU；其余变量保持一致才可比。
# 注意：近端项在本地第一步恒为 0，MU 的影响从第二步开始体现。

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
ALGORITHM=fedprox
MU=0.01
BATCH_SIZE=64
NUM_WORKERS=4
OPTIMIZER=radam
LR=0.001
SEED=3407

# ---------------------------------------------------------------- 模型
MODEL=MOMENT
MODEL_PATH=$HOME/Project/fedcosp/pretrained/MOMENT-1-base

# ---------------------------------------------------------------- 产物
OUTPUT_DIR=outputs/${SETTING}_fedprox_mu${MU}_moment_seed${SEED}

cd "$(dirname "$0")/../.." || exit 1

$PYTHON -u run_federated.py \
    --config $CONFIG \
    --setting $SETTING \
    --algorithm $ALGORITHM \
    --fedprox-mu $MU \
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
