"""C 阶段确认的三个 run 的整理：四段归因链 + 逐客户端 + 机理指标。

用法（在跑实验的机器上、仓库根目录）::

    python scripts/analysis/summarize_confirm.py
    python scripts/analysis/summarize_confirm.py --dir confirm

三个 run 的架构完全相同，只差"是否联邦聚合"与"辅助损失"：
    f0a_prime : local_only + 全部 λ=0   -> 同架构不聚合（容量参照）
    f0b_fed   : fedavg    + 全部 λ=0   -> 只共享投影（FedRep 风格）
    base_fed  : fedavg    + 完整方法   -> M1+M2+M3

四段归因链（F0a 来自 2026-10-12 的 Setting2 local-only 基线，100 轮、seed 3407）：
    F0a --容量--> f0a_prime --联邦共享--> f0b_fed --方法模块--> base_fed
"""

import argparse
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

F0A_SUMMARY = os.path.join(ROOT, "outputs", "Setting2_local_only_multiclass_moment_seed3407",
                           "summary.json")
F0A_LABEL = "F0a(本地线性头)"
SKIP_RE = re.compile(r"本轮跳过（(\w+)）")


def load_summary(directory, name):
    path = os.path.join(directory, name, "summary.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def binary_macro_f1(per_client):
    """把每个客户端的故障类合并，算 normal/fault 二分类的 macro-F1（客户端宏平均）。

    这是"本地 fine 决策隐含的父语义判断"的可比口径——比独立 coarse head 更公平，
    因为 fine head 实际上已经做了 normal/fault 的区分。
    """
    scores = []
    for item in per_client.values():
        matrix = item.get("confusion_matrix")
        if not matrix:
            continue
        size = len(matrix)
        normal = item["classes_evaluated"].index(next(
            name for name in item["classes_evaluated"]
            if name.strip().lower() in ("normal", "healthy", "health")))
        tp = matrix[normal][normal]
        fn = sum(matrix[normal]) - tp
        fp = sum(matrix[row][normal] for row in range(size)) - tp
        tn = sum(sum(row) for row in matrix) - tp - fn - fp
        precision_n = tp / (tp + fp) if tp + fp else 0.0
        recall_n = tp / (tp + fn) if tp + fn else 0.0
        precision_f = tn / (tn + fn) if tn + fn else 0.0
        recall_f = tn / (tn + fp) if tn + fp else 0.0
        f1_n = (2 * precision_n * recall_n / (precision_n + recall_n)) if (precision_n + recall_n) else 0.0
        f1_f = (2 * precision_f * recall_f / (precision_f + recall_f)) if (precision_f + recall_f) else 0.0
        scores.append((f1_n + f1_f) / 2.0)
    return sum(scores) / len(scores) if scores else float("nan")


def scan_log(path):
    info = {"warmup_skips": 0, "guard_skips": 0}
    if not os.path.exists(path):
        return info
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = SKIP_RE.search(line)
            if not match:
                continue
            if match.group(1).startswith("warmup"):
                info["warmup_skips"] += 1
            elif "guard" in match.group(1):
                info["guard_skips"] += 1
    return info


def main():
    parser = argparse.ArgumentParser(description="C 阶段确认结果整理")
    parser.add_argument("--dir", default="confirm", help="outputs 下的子目录（默认 confirm）")
    args = parser.parse_args()
    directory = os.path.join(ROOT, "outputs", args.dir)
    logdir = os.path.join(ROOT, "outputs", "logs", "fedcosp_" + args.dir)

    runs = ["f0a_prime", "f0b_fed", "base_fed"]
    data = dict((name, load_summary(directory, name)) for name in runs)
    missing = [name for name, value in data.items() if value is None]
    if missing:
        print("！缺少这些 run 的结果（跳过）：%s" % missing)
    runs = [name for name in runs if data[name] is not None]
    if not runs:
        return 1

    f0a = None
    if os.path.exists(F0A_SUMMARY):
        with open(F0A_SUMMARY, encoding="utf-8") as handle:
            f0a = json.load(handle)

    print("=" * 96)
    print("C 阶段确认：Setting2 全量 14 客户端、100 轮、seed 3407")
    print("=" * 96)
    header = ("%-11s %9s %5s %9s %9s %9s %7s %9s %9s %6s"
              % ("run", "bestVAL", "bR", "TEST_F1", "balAcc", "TEST_AUC", "最差F1",
                 "coarseF1", "binF1", "轮数"))
    print(header)
    print("-" * len(header))

    if f0a is not None:
        test = f0a["test_summary"]
        values = [item["value"] for item in f0a["val_scores"]]
        print("%-11s %9.4f %5s %9.4f %9.4f %9.4f %7.4f %9s %9.4f %6s"
              % ("F0a", max(values), f0a.get("best", {}).get("round"),
                 test["client_macro_f1"], test["client_macro_balanced_accuracy"],
                 test["client_macro_roc_auc"], test["worst_client_f1"],
                 "-", binary_macro_f1(f0a["test_per_client"]),
                 "%s/%s" % (f0a.get("rounds_run"), f0a.get("rounds"))))

    for name in runs:
        record = data[name]
        test = record["test_summary"]
        coarse = record["test_coarse_summary"]
        values = [item["value"] for item in record["val_scores"]]
        best = record.get("best") or {}
        print("%-11s %9.4f %5s %9.4f %9.4f %9.4f %7.4f %9.4f %9.4f %6s"
              % (name, max(values), best.get("round"),
                 test["client_macro_f1"], test["client_macro_balanced_accuracy"],
                 test["client_macro_roc_auc"], test["worst_client_f1"],
                 coarse["client_macro_f1"], binary_macro_f1(record["test_per_client"]),
                 "%s/%s%s" % (record.get("rounds_run"), record.get("rounds"),
                              "(早停)" if record.get("stopped_early") else "")))

    print("")
    print("四段归因链（TEST fine macro-F1，客户端宏平均）")
    chain = []
    if f0a is not None:
        chain.append(("F0a 本地线性头", f0a["test_summary"]["client_macro_f1"]))
    for name, label in (("f0a_prime", "f0a_prime 同架构不聚合"), ("f0b_fed", "f0b_fed 只共享投影"),
                        ("base_fed", "base_fed 完整方法")):
        if data.get(name) is not None:
            chain.append((label, data[name]["test_summary"]["client_macro_f1"]))
    for index, (label, value) in enumerate(chain):
        if index == 0:
            print("  %-28s %.4f" % (label, value))
        else:
            delta = value - chain[index - 1][1]
            print("  %-28s %.4f   (相对上一步 %+.4f)" % (label, value, delta))

    print("")
    print("逐客户端 TEST fine macro-F1")
    reference = data.get("base_fed") or data.get("f0b_fed") or data[runs[-1]]
    clients = sorted(reference["test_per_client"],
                     key=lambda key: int("".join(ch for ch in key if ch.isdigit()) or 0))
    header2 = "%-9s %4s %9s %9s %9s %11s %11s" % (
        "client", "K", "F0a", "f0a_prime", "f0b_fed", "base_fed", "共享+方法")
    print(header2)
    print("-" * len(header2))
    for client_id in clients:
        k = len(reference["test_per_client"][client_id]["per_class_f1"])
        f0a_value = (f0a["test_per_client"][client_id]["macro_f1"]
                     if f0a and client_id in f0a.get("test_per_client", {}) else float("nan"))
        values = {}
        for name in ("f0a_prime", "f0b_fed", "base_fed"):
            item = data.get(name)
            values[name] = (item["test_per_client"][client_id]["macro_f1"]
                            if item and client_id in item["test_per_client"] else float("nan"))
        print("%-9s %4d %9.4f %9.4f %9.4f %9.4f %+11.4f"
              % (client_id, k, f0a_value, values["f0a_prime"], values["f0b_fed"],
                 values["base_fed"], values["base_fed"] - values["f0a_prime"]))

    print("")
    print("机理指标（仅 base_fed 有意义：M2 原型库与预声明规则）")
    record = data.get("base_fed") or {}
    diagnostics = ((record.get("prototypes") or {}).get("prototypes") or {}).get("diagnostics") or {}
    log_info = scan_log(os.path.join(logdir, "base_fed.log"))
    print("  slot_share            = %s" % diagnostics.get("slot_share"))
    print("  max_pairwise_cosine   = %s" % diagnostics.get("max_pairwise_cosine"))
    print("  initialized_slots     = %s" % diagnostics.get("initialized_slots"))
    print("  fault_slot_weights    = %s"
          % [round(value, 1) for value in diagnostics.get("fault_slot_weights", [])])
    print("  warm-up 跳过更新次数  = %d" % log_info["warmup_skips"])
    print("  守卫拒绝更新次数      = %d" % log_info["guard_skips"])

    print("")
    print("local_only 的逐客户端最佳轮次（f0a_prime，修复后的口径）")
    rounds = (data.get("f0a_prime") or {}).get("client_best_rounds") or {}
    if rounds:
        ordered = sorted(rounds.values())
        print("  覆盖 %d 个客户端，轮次 %d–%d，中位 %d"
              % (len(rounds), ordered[0], ordered[-1], ordered[len(ordered) // 2]))
        print("  逐客户端：%s" % ", ".join("%s@r%d" % (key, rounds[key])
                                          for key in sorted(rounds,
                                                            key=lambda key: int(
                                                                "".join(ch for ch in key
                                                                        if ch.isdigit()) or 0))))
    else:
        print("  ！没有 client_best_rounds —— 这条 local_only 结果不能用")
    return 0


if __name__ == "__main__":
    sys.exit(main())
