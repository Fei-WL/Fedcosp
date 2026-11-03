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


# 模型超参数：命令行名 -> configs 属性名。
# 上游分类脚本里那些 `--d_model 128 --e_layers 3` 之类的写法在这里一一对应，
# 方便把参数直接写在 bash 脚本里。
MODEL_PARAM_FLAGS = [
    ("--d-model", "d_model", int),
    ("--d-ff", "d_ff", int),
    ("--d-layers", "d_layers", int),
    ("--e-layers", "e_layers", int),
    ("--n-heads", "n_heads", int),
    ("--factor", "factor", int),
    ("--top-k", "top_k", int),
    ("--dropout", "dropout", float),
    ("--embedding-position", "embedding_position", str),
    ("--activation", "activation", str),
    ("--moment-train-backbone", "moment_train_backbone", str),
]


def parse_args():
    parser = argparse.ArgumentParser(description="FedCoSP 联邦训练入口")
    parser.add_argument("--config", required=True, help="联邦配置 JSON（其余参数覆盖其中的同名字段）")
    # 数据
    parser.add_argument("--root", default=None, help="数据根目录，覆盖配置与环境变量")
    parser.add_argument("--base-dir", default=None, help="数据根下的中间目录，默认 00Base")
    parser.add_argument("--setting", default=None, help="Setting1 / Setting2")
    parser.add_argument("--clients", default=None, help="逗号分隔的客户端子集，例如 Client1,Client2")
    parser.add_argument("--target", default=None,
                        help="任务口径：shared = 共享 normal/fault 二分类（默认）；"
                             "local = 每客户端自己的 4/5 类私有多分类头")
    # 设备与随机种子
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")
    parser.add_argument("--seed", type=int, default=None, help="覆盖顶层 seed")
    # 联邦算法
    parser.add_argument("--algorithm", default=None, help="local_only | fedavg | fedprox")
    parser.add_argument("--rounds", type=int, default=None, help="覆盖 federated.rounds")
    parser.add_argument("--local-epochs", type=int, default=None, help="覆盖 federated.local_epochs")
    parser.add_argument("--participation", type=float, default=None,
                        help="覆盖 federated.participation")
    parser.add_argument("--fedprox-mu", type=float, default=None, help="覆盖 federated.fedprox_mu")
    parser.add_argument("--optimizer", default=None, help="radam | adam | adamw | sgd")
    parser.add_argument("--learning-rate", type=float, default=None, help="覆盖 federated.learning_rate")
    parser.add_argument("--weight-decay", type=float, default=None, help="覆盖 federated.weight_decay")
    parser.add_argument("--local-max-batches", type=int, default=None,
                        help="仅用于代码门槛自检：限制每轮每客户端的批次数，正式实验必须为 0")
    # 早停（rounds 是上限预算，连续 patience 轮选择指标没提升就停；0 = 不早停）
    parser.add_argument("--patience", type=int, default=None, help="覆盖 evaluation.patience")
    parser.add_argument("--min-rounds", type=int, default=None, help="覆盖 evaluation.min_rounds")
    parser.add_argument("--stop-metric", default=None,
                        help="覆盖 evaluation.stop_metric（判停指标，默认等于 selection_metric；"
                             "不平衡任务可用 client_macro_roc_auc 这类阈值无关指标）")
    # 模型
    parser.add_argument("--model", default=None, help="覆盖 model.name，例如 MOMENT / Transformer")
    parser.add_argument("--model-path", default=None, help="覆盖 model.path（MOMENT 权重目录）")
    parser.add_argument("--model-param", action="append", default=None, metavar="KEY=VALUE",
                        help="任意模型参数，可重复，例如 --model-param graph_k=32")
    # DataLoader
    parser.add_argument("--batch-size", type=int, default=None, help="覆盖 dataloader.batch_size")
    parser.add_argument("--num-workers", type=int, default=None, help="覆盖 dataloader.num_workers")
    # 产物
    parser.add_argument("--output-dir", default=None, help="产物目录，覆盖配置里的 output_dir")
    parser.add_argument("--resume", default=None, metavar="PATH",
                        help="断点文件（latest.pt）；存在则接着跑，否则从头开始")
    parser.add_argument("--checkpoint-every", type=int, default=5,
                        help="每多少轮写一次断点（默认 5）")

    for flag, _name, value_type in MODEL_PARAM_FLAGS:
        parser.add_argument(flag, type=value_type, default=None)
    return parser.parse_args()


def _parse_scalar(text):
    """把 --model-param 的值解析成 int / float / bool / str。"""
    lowered = text.strip().lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            continue
    return text


def build_overrides(args):
    """把命令行参数整理成 build_experiment 需要的覆盖字典（只带真正给出的项）。"""
    federated = {}
    for key, value in (("algorithm", args.algorithm), ("rounds", args.rounds),
                       ("local_epochs", args.local_epochs), ("participation", args.participation),
                       ("fedprox_mu", args.fedprox_mu), ("optimizer", args.optimizer),
                       ("learning_rate", args.learning_rate),
                       ("weight_decay", args.weight_decay),
                       ("local_max_batches", args.local_max_batches)):
        if value is not None:
            federated[key] = value

    model = {}
    if args.model is not None:
        model["name"] = args.model
    if args.model_path is not None:
        model["path"] = args.model_path
    params = {}
    for flag, name, _value_type in MODEL_PARAM_FLAGS:
        value = getattr(args, flag[2:].replace("-", "_"))
        if value is not None:
            params[name] = value
    for item in args.model_param or []:
        if "=" not in item:
            raise SystemExit("--model-param 需要 KEY=VALUE 形式，收到 %r" % item)
        key, value = item.split("=", 1)
        params[key.strip()] = _parse_scalar(value)
    if params:
        model["params"] = params

    overrides = {"federated": federated}
    if args.target is not None:
        overrides["task"] = {"target": args.target}
    evaluation = {}
    if args.patience is not None:
        evaluation["patience"] = args.patience
    if args.min_rounds is not None:
        evaluation["min_rounds"] = args.min_rounds
    if args.stop_metric is not None:
        evaluation["stop_metric"] = args.stop_metric
    if evaluation:
        overrides["evaluation"] = evaluation
    if model:
        overrides["model"] = model
    if args.batch_size is not None or args.num_workers is not None:
        loader = {}
        if args.batch_size is not None:
            loader["batch_size"] = args.batch_size
        if args.num_workers is not None:
            loader["num_workers"] = args.num_workers
        overrides["dataloader"] = loader
    return overrides


def print_test_report(summary, meta=None):
    per_client = summary["test_per_client"]
    multiclass = (meta or {}).get("task_target") == "local"
    header = "%-10s %8s %8s %8s %8s %8s %7s" % (
        "client", "acc", "macroF1", "balAcc", "worstF1", "AUC", "n")
    print("")
    print("=" * len(header))
    print("最终 TEST（用最佳 checkpoint，只在训练结束后评估一次）")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for client_id in sorted(per_client, key=lambda name: int("".join(
            ch for ch in name if ch.isdigit()) or 0)):
        metrics = per_client[client_id]
        # 多分类时这一列是最差类的 F1（并标注类名），二分类时是 fault F1
        if multiclass:
            worst = "%s=%.4f" % (metrics.get("worst_class_name_f1", "?"),
                                 metrics.get("worst_class_f1", float("nan")))
        else:
            worst = "%.4f" % metrics["fault_f1"]
        print("%-10s %8.4f %8.4f %8.4f %8s %8.4f %7d" % (
            client_id, metrics["accuracy"], metrics["macro_f1"],
            metrics["balanced_accuracy"], worst,
            metrics["roc_auc"], metrics["samples"]))
    print("-" * len(header))
    aggregated = summary["test_summary"]
    if multiclass:
        print("客户端宏平均 : macro-F1 %.4f   balanced-acc %.4f   accuracy %.4f   AUC %.4f"
              % (aggregated["client_macro_f1"], aggregated["client_macro_balanced_accuracy"],
                 aggregated["client_macro_accuracy"], aggregated["client_macro_roc_auc"]))
        print("最差客户端   : %s (macro-F1 %.4f)"
              % (aggregated["worst_client_id_f1"], aggregated["worst_client_f1"]))
        supports = aggregated.get("class_support") or {}
        print("总样本       : %d；各类支持数 %s"
              % (aggregated["samples"],
                 ", ".join("%s=%d" % (name, count) for name, count in sorted(supports.items()))
                 if supports else "（无）"))
        worst_class = None
        for client_id, metrics in per_client.items():
            entry = (metrics.get("worst_class_f1"), client_id, metrics.get("worst_class_name_f1"))
            if worst_class is None or entry[0] < worst_class[0]:
                worst_class = entry
        if worst_class is not None:
            print("全局最差类   : %s@%s (F1 %.4f)"
                  % (worst_class[2], worst_class[1], worst_class[0]))
    else:
        print("客户端宏平均 : macro-F1 %.4f   balanced-acc %.4f   fault-F1 %.4f   AUC %.4f"
              % (aggregated["client_macro_f1"], aggregated["client_macro_balanced_accuracy"],
                 aggregated["client_macro_fault_f1"], aggregated["client_macro_roc_auc"]))
        print("最差客户端   : %s (macro-F1 %.4f)"
              % (aggregated["worst_client_id_f1"], aggregated["worst_client_f1"]))
        print("总样本       : %d（normal %d / fault %d）"
              % (aggregated["samples"], aggregated["normal_support"], aggregated["fault_support"]))
    print("任务口径     : %s（%s）"
          % ("每客户端私有 4/5 类多分类" if multiclass else "共享 normal/fault 二分类",
             "local" if multiclass else "shared"))
    print("轮次         : 跑满 %d/%d 轮%s，最佳第 %d 轮（VAL %s = %.4f）"
          % (summary["rounds_run"], summary["rounds"],
             "（早停触发）" if summary["stopped_early"] else "",
             summary["best"]["round"], summary["selection_metric"],
             summary["best"]["val_%s" % summary["selection_metric"]]))
    if summary.get("stop_metric") and summary["stop_metric"] != summary["selection_metric"]:
        print("判停指标     : %s（与选择指标不同）" % summary["stop_metric"])
    if summary.get("client_best_rounds"):
        print("各客户端最佳轮次 : %s"
              % ", ".join("%s@%d" % (client_id, round_idx)
                          for client_id, round_idx in sorted(summary["client_best_rounds"].items())))


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    overrides = build_overrides(args)
    clients = [name.strip() for name in args.clients.split(",") if name.strip()] if args.clients else None

    summary, meta = run_federated(
        cfg, root=args.root, base_dir=args.base_dir, setting=args.setting,
        device_spec=args.device, clients=clients, overrides=overrides,
        output_dir=args.output_dir, resume=args.resume,
        checkpoint_every=args.checkpoint_every)

    print_test_report(summary, meta)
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
