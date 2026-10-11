#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""FedCoSP 联邦训练唯一入口。

用法::

    # 方案 §3 步骤 3 的服务器一轮一 epoch 验证
    python run_federated.py --config configs/fedcosp/server_validation_setting1.json

    # 正式实验（需要正式配置里已填入 rounds / local_epochs）
    python run_federated.py --config configs/fedcosp/rotatebearing_setting2.json

    # 本地代码门槛自检：限批次、跑 CPU
    python run_federated.py --config configs/fedcosp/server_validation_setting1.json \
        --device cpu --local-max-batches 2 --output-dir outputs/smoke

命令行参数覆盖配置文件里的同名字段，便于在不改配置的情况下做验证。
"""

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data_provider.federated_data import load_config  # noqa: E402
from exp.exp_federated import run_federated  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="FedCoSP 联邦训练入口")
    parser.add_argument("--config", required=True, help="联邦配置 JSON")
    parser.add_argument("--root", default=None, help="数据根目录，覆盖配置与环境变量")
    parser.add_argument("--base-dir", default=None, help="数据根下的中间目录，默认 00Base")
    parser.add_argument("--setting", default=None, help="Setting1 / Setting2")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")
    parser.add_argument("--rounds", type=int, default=None, help="覆盖 federated.rounds")
    parser.add_argument("--local-epochs", type=int, default=None, help="覆盖 federated.local_epochs")
    parser.add_argument("--participation", type=float, default=None,
                        help="覆盖 federated.participation")
    parser.add_argument("--algorithm", default=None, help="local_only | fedavg | fedprox")
    parser.add_argument("--model", default=None,
                        help="覆盖 model.name（同一协议下换模型做对照，例如 CNNLSTM / GraphformerTFCE）")
    parser.add_argument("--batch-size", type=int, default=None, help="覆盖 dataloader.batch_size")
    parser.add_argument("--clients", default=None, help="逗号分隔的客户端子集，例如 Client1,Client2")
    parser.add_argument("--output-dir", default=None, help="产物目录，覆盖配置里的 output_dir")
    parser.add_argument("--local-max-batches", type=int, default=None,
                        help="仅用于代码门槛自检：限制每轮每客户端的批次数，正式实验必须为 0")
    return parser.parse_args()


def print_test_report(summary):
    per_client = summary["test_per_client"]
    header = "%-10s %8s %8s %8s %8s %8s %7s" % (
        "client", "acc", "macroF1", "balAcc", "faultF1", "AUC", "n")
    print("")
    print("=" * len(header))
    print("最终 TEST（用最佳 checkpoint，只在训练结束后评估一次）")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for client_id in sorted(per_client, key=lambda name: int("".join(
            ch for ch in name if ch.isdigit()) or 0)):
        metrics = per_client[client_id]
        print("%-10s %8.4f %8.4f %8.4f %8.4f %8.4f %7d" % (
            client_id, metrics["accuracy"], metrics["macro_f1"],
            metrics["balanced_accuracy"], metrics["fault_f1"],
            metrics["roc_auc"], metrics["samples"]))
    print("-" * len(header))
    aggregated = summary["test_summary"]
    print("客户端宏平均 : macro-F1 %.4f   balanced-acc %.4f   fault-F1 %.4f   AUC %.4f"
          % (aggregated["client_macro_f1"], aggregated["client_macro_balanced_accuracy"],
             aggregated["client_macro_fault_f1"], aggregated["client_macro_roc_auc"]))
    print("最差客户端   : %s (macro-F1 %.4f)"
          % (aggregated["worst_client_id_f1"], aggregated["worst_client_f1"]))
    print("总样本       : %d（normal %d / fault %d）"
          % (aggregated["samples"], aggregated["normal_support"], aggregated["fault_support"]))


def main():
    args = parse_args()
    cfg = load_config(args.config)

    federated_overrides = {}
    for key, value in (("rounds", args.rounds), ("local_epochs", args.local_epochs),
                       ("participation", args.participation), ("algorithm", args.algorithm),
                       ("local_max_batches", args.local_max_batches)):
        if value is not None:
            federated_overrides[key] = value
    overrides = {"federated": federated_overrides}
    if args.batch_size is not None:
        overrides["dataloader"] = {"batch_size": args.batch_size}
    if args.model is not None:
        overrides["model"] = {"name": args.model}

    clients = [name.strip() for name in args.clients.split(",")] if args.clients else None

    summary, meta = run_federated(
        cfg, root=args.root, base_dir=args.base_dir, setting=args.setting,
        device_spec=args.device, clients=clients, overrides=overrides,
        output_dir=args.output_dir)

    print_test_report(summary)
    directory = args.output_dir or cfg.get("output_dir") or os.path.join("outputs", "federated")
    print("")
    print("产物 : %s" % os.path.abspath(directory))
    for name in ("summary.json", "rounds.json", "run.log", "best.pt", "config_effective.json"):
        path = os.path.join(directory, name)
        print("       %-13s %s" % (name, "已写出" if os.path.exists(path) else "缺失"))
    print("git  : %s" % meta["environment"].get("git_commit"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
