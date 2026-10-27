"""S 阶段筛选的整理：VAL/TEST 主表、原型库机理指标、预声明规则的生效情况。

用法::

    python scripts/analysis/summarize_sweep.py                # 全部 run 的主表
    python scripts/analysis/summarize_sweep.py --detail base  # 单个 run 的逐客户端与逐类
    python scripts/analysis/summarize_sweep.py --curves       # 每个 run 的 VAL 曲线摘要

只读；不启动任何任务。S 阶段的数字**不是论文结果**（50 轮筛选、单 seed），只用于按 VAL 选参。
"""

import argparse
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SWEEP = os.path.join(ROOT, "outputs", "sweep")
LOG_DIR = os.path.join(ROOT, "outputs", "logs", "fedcosp_sweep")

F0A_TEST_F1 = 0.7302      # 本地独立训练（F0a），Setting2、100 轮、seed 3407
F0A_VAL = 0.748           # 同上，VAL 末轮

SKIP_RE = re.compile(r"本轮跳过（(\w+)）")
BANK_RE = re.compile(r"最大两两余弦 ([\d.]+|n/a)\s+slot_share ([\d.]+|n/a)")


def load(name):
    path = os.path.join(SWEEP, name, "summary.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def scan_log(name):
    """从 run.log 统计 warm-up / 坍塌守卫跳过的轮数，以及最后一轮的槽位指标。"""
    path = os.path.join(LOG_DIR, "%s.log" % name)
    info = {"warmup_skips": 0, "guard_skips": 0, "last_max_cos": None, "last_slot_share": None}
    if not os.path.exists(path):
        return info
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = SKIP_RE.search(line)
            if match:
                if match.group(1).startswith("warmup"):
                    info["warmup_skips"] += 1
                elif "guard" in match.group(1):
                    info["guard_skips"] += 1
            bank = BANK_RE.search(line)
            if bank:
                if bank.group(1) != "n/a":
                    info["last_max_cos"] = float(bank.group(1))
                if bank.group(2) != "n/a":
                    info["last_slot_share"] = float(bank.group(2))
    return info


def collect():
    rows = []
    for path in sorted(glob.glob(os.path.join(SWEEP, "*", "summary.json"))):
        name = os.path.basename(os.path.dirname(path))
        data = load(name)
        if data is None:
            continue
        test = data["test_summary"]
        values = [item["value"] for item in (data.get("val_scores") or [])]
        bank = ((data.get("prototypes") or {}).get("prototypes") or {}).get("diagnostics") or {}
        info = scan_log(name)
        rows.append({
            "name": name,
            "best_val": max(values) if values else float("nan"),
            "best_round": (data.get("best") or {}).get("round"),
            "final_val": values[-1] if values else float("nan"),
            "test_f1": test["client_macro_f1"],
            "test_balacc": test["client_macro_balanced_accuracy"],
            "test_auc": test["client_macro_roc_auc"],
            "worst_id": test["worst_client_id_f1"],
            "worst_f1": test["worst_client_f1"],
            "slots": bank.get("initialized_slots"),
            "slot_share": bank.get("slot_share"),
            "max_cos": bank.get("max_pairwise_cosine"),
            "warmup_skips": info["warmup_skips"],
            "guard_skips": info["guard_skips"],
            "rounds_run": data.get("rounds_run"),
            "rounds": data.get("rounds"),
            "elapsed": data.get("elapsed_seconds"),
        })
    rows.sort(key=lambda row: -row["best_val"])
    return rows


def main():
    parser = argparse.ArgumentParser(description="S 阶段筛选整理")
    parser.add_argument("--detail", default=None)
    parser.add_argument("--curves", action="store_true")
    args = parser.parse_args()

    if args.detail:
        data = load(args.detail)
        if data is None:
            raise SystemExit("找不到 run：%s" % args.detail)
        per = data["test_per_client"]
        print("=== %s：逐客户端 TEST ===" % args.detail)
        print("%-10s %6s %8s %8s %8s" % ("client", "n", "acc", "macroF1", "balAcc"))
        order = sorted(per, key=lambda key: int("".join(ch for ch in key if ch.isdigit()) or 0))
        for cid in order:
            item = per[cid]
            print("%-10s %6d %8.4f %8.4f %8.4f"
                  % (cid, item["samples"], item["accuracy"], item["macro_f1"],
                     item["balanced_accuracy"]))
        classes = []
        for cid, item in per.items():
            for class_name, value in item["per_class_f1"].items():
                classes.append((value, class_name, cid))
        print("")
        print("逐类 F1 最差 12 项：")
        for value, class_name, cid in sorted(classes)[:12]:
            print("  %-10s %-12s %.4f" % (cid, class_name, value))
        print("")
        print("coarse（辅助任务）TEST：fine 主表之外的 sanity check")
        coarse = data["test_coarse_summary"]
        print("  coarse macro-F1 = %.4f，balanced acc = %.4f，AUC = %.4f"
              % (coarse["client_macro_f1"], coarse["client_macro_balanced_accuracy"],
                 coarse["client_macro_roc_auc"]))
        return 0

    rows = collect()
    if args.curves:
        print("%-14s %s" % ("run", "VAL 曲线（每 5 轮）"))
        for row in rows:
            data = load(row["name"])
            values = [item["value"] for item in data["val_scores"]]
            picks = [round(values[index], 3) for index in range(0, len(values), 5)]
            print("%-14s %s" % (row["name"], " ".join("%.3f" % value for value in picks)))
        return 0

    print("S 阶段筛选整理：Setting2 全量、50 轮、seed 3407、%d 个 run" % len(rows))
    print("参照：F0a（本地独立训练、100 轮）TEST macro-F1 = %.4f，VAL 末轮 = %.3f"
          % (F0A_TEST_F1, F0A_VAL))
    print("")
    head = ("%-14s %8s %5s %8s %8s %8s %8s %7s %6s %5s %5s"
            % ("run", "bestVAL", "bR", "TEST_F1", "balAcc", "TEST_AUC", "最差F1",
               "slotShr", "maxCos", "warm", "guard"))
    print(head)
    print("-" * len(head))
    for row in rows:
        print("%-14s %8.4f %5s %8.4f %8.4f %8.4f %8.4f %7s %6s %5d %5d"
              % (row["name"], row["best_val"],
                 "-" if row["best_round"] is None else row["best_round"],
                 row["test_f1"], row["test_balacc"], row["test_auc"], row["worst_f1"],
                 "n/a" if row["slot_share"] is None else "%.3f" % row["slot_share"],
                 "n/a" if row["max_cos"] is None else "%.3f" % row["max_cos"],
                 row["warmup_skips"], row["guard_skips"]))
    print("")
    print("列说明：bestVAL = VAL fine client_macro_f1 的最大值（选参依据）；bR = 取得该值的轮次；")
    print("        slotShr = 单个 slot 占总权重的最大比例（1.0 表示全部压在一个 slot）；")
    print("        maxCos = 原型方向最大两两余弦（>0.999 视为方向坍塌）；")
    print("        warm/guard = 因 warm-up 规则 / 坍塌守卫跳过的更新次数。")
    print("")
    total = sum(row["elapsed"] or 0 for row in rows) / 3600.0
    print("总耗时（各 run 相加）= %.1f GPU·小时" % total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
