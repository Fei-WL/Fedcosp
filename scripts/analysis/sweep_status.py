"""查看 S 阶段筛选的进度与（已完成 run 的）汇总。

用法::

    python scripts/analysis/sweep_status.py            # 进展 + 已完成汇总
    python scripts/analysis/sweep_status.py --tail 3   # 每个 run 多打印几行日志

只读：不启动任何任务。已完成（有 summary.json）的 run 才进汇总表。
"""

import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SUBDIR = "sweep"
LOG_DIR = os.path.join(ROOT, "outputs", "logs", "fedcosp_sweep")
OUT_DIR = os.path.join(ROOT, "outputs", SUBDIR)

ROUND_RE = re.compile(r"\[round (\d+)\]")


def read_summary(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def main():
    parser = argparse.ArgumentParser(description="S 阶段筛选进度")
    parser.add_argument("--tail", type=int, default=0, help="每个 run 额外打印的日志行数")
    parser.add_argument("--dir", default="sweep", help="outputs 下的子目录（sweep / confirm）")
    args = parser.parse_args()

    global LOG_DIR, OUT_DIR
    LOG_DIR = os.path.join(ROOT, "outputs", "logs", "fedcosp_" + args.dir)
    OUT_DIR = os.path.join(ROOT, "outputs", args.dir)
    logs = sorted(glob.glob(os.path.join(LOG_DIR, "*.log")))
    runs = [path for path in logs if os.path.basename(path) not in
            ("batch1_driver.log", "chain_driver.log", "driver.log")]
    print("时间：%s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("")
    print("%-14s %8s %10s %10s  %s" % ("run", "轮数", "train_loss", "VAL_f1", "状态"))
    finished = 0
    for path in runs:
        name = os.path.splitext(os.path.basename(path))[0]
        rounds = 0
        loss = "-"
        val = "-"
        try:
            with open(path, encoding="utf-8", errors="replace") as handle:
                lines = handle.readlines()
        except OSError:
            continue
        for line in lines:
            match = ROUND_RE.search(line)
            if not match:
                continue
            rounds = int(match.group(1)) + 1
            parts = re.search(r"train_loss ([\d.]+)\s+(\S+) ([\d.]+)", line)
            if parts:
                loss = parts.group(1)
                val = parts.group(3)
        summary = read_summary(os.path.join(OUT_DIR, name, "summary.json"))
        if summary:
            finished += 1
            status = "完成  best_VAL=%.4f  TEST_F1=%.4f" % (
                summary["best"].get("val_client_macro_f1", float("nan")),
                summary["test_summary"]["client_macro_f1"])
        elif "Traceback" in "".join(lines[-40:]):
            status = "失败（看日志）"
        else:
            status = "运行中"
        print("%-14s %8d %10s %10s  %s" % (name, rounds, loss, val, status))
        if args.tail:
            tail = [line.rstrip() for line in lines[-args.tail:] if line.strip()]
            for line in tail:
                print("      | %s" % line[:150])

    print("")
    print("已完成 %d / %d 个 run" % (finished, len(runs)))
    chain = os.path.join(LOG_DIR, "chain_driver.log")
    if os.path.exists(chain):
        print("")
        print("=== 驱动日志（最后 8 行）===")
        with open(chain, encoding="utf-8", errors="replace") as handle:
            for line in handle.readlines()[-8:]:
                print("  " + line.rstrip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
