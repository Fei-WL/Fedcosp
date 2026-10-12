#!/usr/bin/env bash
# FedCoSP 基础实验批量驱动：01_local_only.sh + 02_fedavg_moment.sh
#
# 用法：
#   bash scripts/federated/run_baselines.sh              # 正式跑
#   bash scripts/federated/run_baselines.sh --dry-run    # 只打印将要执行的内容，不动 GPU、不占卡
#   mkdir -p outputs/logs && nohup bash scripts/federated/run_baselines.sh \
#       > outputs/logs/driver.log 2>&1 &                 # 断线也不停
#
# 行为：
#   1. 需要时先停掉 3 号卡上的占卡程序（默认走 /home/fwl/bytegpt_train/gpuctl.sh --id 3 stop），
#      并等显存真正释放；不会用 kill 直接杀 worker，否则 supervisor 会在 GRACE 秒后重新占卡；
#   2. 每张卡一个队列，队内**串行**执行，两个队列**并行**；
#   3. 每个实验的输出同时写入 outputs/logs/<实验名>_gpu<N>.log；
#   4. 结束打印汇总表（成功/失败/耗时/产物目录），全部成功退出码 0，否则 1。
#
# 队列分配可以按需改（见下面 GPU_*_QUEUE）。当前默认：一张卡跑一个实验，两张卡并行。

set -uo pipefail

cd "$(dirname "$0")/../.." || exit 1
ROOT=$(pwd)

# ------------------------------------------------------------------ 可调项
# 每张卡 = 一个数据集 + 一个实验队列。队内串行，两张卡并行。
# 换实验只改这两个队列，或用环境变量覆盖，例如：
#   GPU_A_QUEUE=01_local_only GPU_B_QUEUE=01_local_only bash scripts/federated/run_baselines.sh
GPU_A=${GPU_A:-2}
GPU_A_SETTING=${GPU_A_SETTING:-Setting2}
GPU_A_QUEUE=${GPU_A_QUEUE:-02_fedavg_moment}

GPU_B=${GPU_B:-3}
GPU_B_SETTING=${GPU_B_SETTING:-Setting1}
GPU_B_QUEUE=${GPU_B_QUEUE:-02_fedavg_moment}

# 队列里可以放多个实验，队内按顺序接着跑，例如：
#   GPU_A_QUEUE="01_local_only 02_fedavg_moment"
# 换种子用 SETTING/SEED 之类的外部变量，或直接改实验脚本顶部的变量。

STOP_OCCUPIER=${STOP_OCCUPIER:-1}                     # 1=先停占卡程序
OCCUPIER_CTL=${OCCUPIER_CTL:-$HOME/bytegpt_train/gpuctl.sh}
OCCUPIER_INSTANCE=${OCCUPIER_INSTANCE:-3}
RESTART_OCCUPIER_AFTER=${RESTART_OCCUPIER_AFTER:-0}   # 1=实验结束后重新占卡

LOG_DIR=${LOG_DIR:-outputs/logs}
MIN_FREE_MIB=${MIN_FREE_MIB:-8000}                    # 每个实验开始前要求的空闲显存
FREE_WAIT_SECONDS=${FREE_WAIT_SECONDS:-300}           # 等显存释放的最长时间

DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1

mkdir -p "$LOG_DIR"
# 队列跑在后台子 shell 里，变量改动传不回父进程，所以结果统一写文件再汇总
SUMMARY_FILE="${LOG_DIR}/run_baselines_summary.txt"
: > "$SUMMARY_FILE"

# ------------------------------------------------------------------ 工具函数
ts() { date '+%Y-%m-%d %H:%M:%S'; }

say() { echo "[$(ts)] $*"; }

record_result() {
    # 字段用 | 分隔，避免产物路径里的空格把汇总表拆错列
    echo "$1" >> "$SUMMARY_FILE"
}

gpu_free_mib() {
    nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | awk -F', *' -v want="$1" '$1 == want {print $2; exit}'
}

wait_gpu_free() {
    local gpu=$1 need=$2 waited=0 free
    while :; do
        free=$(gpu_free_mib "$gpu")
        if [ -n "$free" ] && [ "$free" -ge "$need" ]; then
            say "GPU $gpu 空闲显存 ${free} MiB，满足 ${need} MiB"
            return 0
        fi
        if [ "$waited" -ge "$FREE_WAIT_SECONDS" ]; then
            say "等待 GPU $gpu 显存释放超时（当前 ${free:-未知} MiB，需要 ${need} MiB）"
            return 1
        fi
        [ "$waited" = 0 ] && say "GPU $gpu 当前空闲 ${free:-未知} MiB，等待释放…"
        sleep 10
        waited=$((waited + 10))
    done
}

stop_occupier() {
    if [ "$STOP_OCCUPIER" != "1" ]; then
        say "STOP_OCCUPIER=0，跳过停占卡程序"
        return 0
    fi
    if [ ! -x "$OCCUPIER_CTL" ]; then
        say "找不到占卡控制脚本 $OCCUPIER_CTL，跳过（如仍需释放请手动处理）"
        return 0
    fi
    say "停止占卡实例 --id $OCCUPIER_INSTANCE：$OCCUPIER_CTL --id $OCCUPIER_INSTANCE stop"
    [ "$DRY_RUN" = "1" ] && return 0
    bash "$OCCUPIER_CTL" --id "$OCCUPIER_INSTANCE" stop || say "占卡脚本返回非零，继续尝试后续步骤"
    sleep 5
    bash "$OCCUPIER_CTL" status 2>/dev/null | sed 's/^/    /' || true
}

run_one() {
    local gpu=$1 setting=$2 name=$3
    local script="scripts/federated/${name}.sh"
    local log="${LOG_DIR}/${name}_${setting}_gpu${gpu}.log"
    local started ended status out_dir

    if [ ! -f "$script" ]; then
        say "跳过：找不到 $script"
        record_result "${name}|${setting}|gpu${gpu}|MISSING|0|-"
        return 1
    fi
    if [ "$DRY_RUN" = "1" ]; then
        say "[dry-run] SETTING=$setting bash $script $gpu   （日志将写到 $log）"
        record_result "${name}|${setting}|gpu${gpu}|DRYRUN|0|-"
        return 0
    fi
    if ! wait_gpu_free "$gpu" "$MIN_FREE_MIB"; then
        record_result "${name}|${setting}|gpu${gpu}|NOGPU|0|-"
        return 1
    fi

    started=$(date +%s)
    say "开始 $name（$setting，GPU $gpu）→ 日志 $log"

    {
        echo "================================================================"
        echo "[$(ts)] $name on GPU $gpu, setting $setting"
        echo "command: SETTING=$setting bash $script $gpu"
        echo "================================================================"
    } >> "$log"

    SETTING="$setting" bash "$script" "$gpu" >> "$log" 2>&1
    status=$?
    ended=$(date +%s)

    out_dir=$(grep -a '^产物 :' "$log" | tail -1 | sed 's/^产物 *: *//')
    if [ "$status" -eq 0 ]; then
        say "完成 $name（$setting，GPU $gpu），耗时 $((ended - started))s"
        record_result "${name}|${setting}|gpu${gpu}|OK|$((ended - started))|${out_dir:-未知}"
    else
        say "失败 $name（$setting，GPU $gpu），退出码 $status，耗时 $((ended - started))s，详见 $log"
        record_result "${name}|${setting}|gpu${gpu}|FAIL:${status}|$((ended - started))|${out_dir:-未知}"
    fi
    return "$status"
}

run_queue() {
    local gpu=$1 setting=$2
    shift 2
    if [ "$#" -eq 0 ]; then
        say "GPU $gpu（$setting）队列为空，跳过"
        return 0
    fi
    say "GPU $gpu（$setting）队列：$*"
    local failures=0 name
    for name in "$@"; do
        run_one "$gpu" "$setting" "$name" || failures=$((failures + 1))
    done
    return "$failures"
}

# ------------------------------------------------------------------ 主流程
say "仓库根目录：$ROOT"
say "Python：$(command -v python3 || true)；各实验脚本自行选择项目环境（qwen35）"
echo "----------------------------------------------------------------"
nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv
echo "----------------------------------------------------------------"

stop_occupier

say "启动两条队列（并行，队内串行）"
# shellcheck disable=SC2086
run_queue "$GPU_A" "$GPU_A_SETTING" $GPU_A_QUEUE &
PID_A=$!
# shellcheck disable=SC2086
run_queue "$GPU_B" "$GPU_B_SETTING" $GPU_B_QUEUE &
PID_B=$!

wait "$PID_A"; STATUS_A=$?
wait "$PID_B"; STATUS_B=$?

echo ""
echo "================ 汇总 ================"
printf "%-20s %-10s %-6s %-10s %9s  %s\n" "实验" "数据集" "GPU" "状态" "耗时(s)" "产物目录"
if [ -s "$SUMMARY_FILE" ]; then
    # 队列是并行的，两个子 shell 写文件的先后不确定，排序后输出才是稳定顺序
    sort "$SUMMARY_FILE" | while IFS='|' read -r name setting gpu status seconds out_dir; do
        printf "%-20s %-10s %-6s %-10s %9s  %s\n" "$name" "$setting" "$gpu" "$status" "$seconds" "$out_dir"
    done
else
    echo "(没有记录到任何实验)"
fi
echo "====================================="
say "队列退出状态：GPU $GPU_A($GPU_A_SETTING)=$STATUS_A，GPU $GPU_B($GPU_B_SETTING)=$STATUS_B"
say "汇总文件：$SUMMARY_FILE"

if [ "$RESTART_OCCUPIER_AFTER" = "1" ] && [ "$DRY_RUN" != "1" ] && [ -x "$OCCUPIER_CTL" ]; then
    say "重新占卡：$OCCUPIER_CTL --id $OCCUPIER_INSTANCE start"
    bash "$OCCUPIER_CTL" --id "$OCCUPIER_INSTANCE" start || true
fi

[ "$STATUS_A" -eq 0 ] && [ "$STATUS_B" -eq 0 ] && exit 0
exit 1
