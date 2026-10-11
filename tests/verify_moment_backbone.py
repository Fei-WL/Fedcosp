#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MOMENT 骨干接入自检。

检查 `MOMENT_BACKBONE_DECISION.md` 里定下的接入边界是否真的成立：

  1. 模型能按配置里的 ``model.path`` 加载（本地权重目录，不走网络）；
  2. 骨干被冻结：``requires_grad`` 全为假，且**不进入联邦聚合状态**；
  3. 分类前向 ``[B, 1024, 1] -> [B, K]``；
  4. 共享状态只包含线性头，通信量与骨干规模无关；
  5. 可选：用 MOMENT 跑一轮最小联邦（限批次），确认整条链路可用。

本脚本需要装有 ``momentfm`` 的环境（A6000 上是 conda env ``qwen35``）。
它是工程自检，不产生实验结果。

用法::

    python tests/verify_moment_backbone.py --config configs/fedcosp/rotatebearing_setting2.json
    python tests/verify_moment_backbone.py --model-path /path/to/MOMENT-1-base --skip-federated
"""

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402

import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data_provider.federated_data import load_config  # noqa: E402
from exp.exp_federated import build_experiment, run_federated  # noqa: E402
from federated.aggregation import get_trainable_state  # noqa: E402
from federated.model_io import build_model, forward_classification  # noqa: E402

CHECKS = []


def record(name, passed, detail=""):
    CHECKS.append(bool(passed))
    print("  [%s] %-44s %s" % ("PASS" if passed else "FAIL", name, detail))
    return passed


def main():
    parser = argparse.ArgumentParser(description="MOMENT 骨干接入自检")
    parser.add_argument("--config", default=os.path.join(ROOT, "configs", "fedcosp",
                                                         "rotatebearing_setting2.json"))
    parser.add_argument("--model-path", default=None, help="覆盖配置里的 model.path")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--clients", default="Client1,Client2")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--local-max-batches", type=int, default=2)
    parser.add_argument("--skip-federated", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_cfg = dict(cfg.get("model", {}))
    if args.model_path:
        model_cfg["path"] = args.model_path
    print("=" * 72)
    print("MOMENT 骨干接入自检")
    print("=" * 72)
    print("config     :", args.config)
    print("model      :", model_cfg.get("name"))
    print("weights    :", model_cfg.get("path"))
    print("revision   :", model_cfg.get("revision"))

    if model_cfg.get("name") != "MOMENT":
        print("!! 配置里的模型不是 MOMENT，先改 model.name")
        return 1
    weights = model_cfg.get("path")
    record("权重目录存在", bool(weights) and os.path.isdir(weights), str(weights))
    if not os.path.isdir(str(weights)):
        return 1
    record("存在 model.safetensors 或 pytorch_model.bin",
           any(os.path.exists(os.path.join(weights, name))
               for name in ("model.safetensors", "pytorch_model.bin")),
           ", ".join(sorted(os.listdir(weights))[:5]))

    # ---- 1/2. 加载与冻结 ----
    print("\n1. 加载与冻结")
    model, configs, unknown = build_model(model_cfg, 1024, 1, 2)
    if unknown:
        print("  (配置里这些参数没有默认值：%s)" % unknown)
    backbone_parameters = list(model.backbone.parameters())
    record("骨干参数非空", len(backbone_parameters) > 0,
           "%d 个张量，%.1fM 参数" % (len(backbone_parameters),
                                     sum(p.numel() for p in backbone_parameters) / 1e6))
    record("骨干全部冻结", all(not p.requires_grad for p in backbone_parameters))
    head_parameters = [p for p in model.parameters() if p.requires_grad]
    record("只有线性头可训练", len(head_parameters) == 2,      # weight + bias
           "可训练张量 %d 个，%d 个参数" % (len(head_parameters),
                                           sum(p.numel() for p in head_parameters)))
    record("训练模式下骨干仍是 eval", not model.train().backbone.training)

    # ---- 3. 前向 ----
    print("\n2. 分类前向")
    device = torch.device("cuda:0" if (args.device != "cpu" and torch.cuda.is_available())
                          else "cpu")
    model = model.to(device).eval()
    with torch.no_grad():
        x = torch.randn(4, 1024, 1, device=device)
        logits = forward_classification(model, x, torch.ones(4, 1024, device=device))
    record("logits 形状 [4, 2]", tuple(logits.shape) == (4, 2), str(tuple(logits.shape)))
    record("logits 为有限值", bool(torch.isfinite(logits).all()))

    # ---- 4. 聚合范围 ----
    print("\n3. 联邦聚合范围")
    state = get_trainable_state(model)
    outside = sorted(key for key in state if not key.startswith("head."))
    record("共享状态只含线性头", not outside, "额外键：%s" % (outside or "无"))
    total = sum(tensor.numel() for tensor in state.values())
    record("通信量远小于骨干", total < 10000, "%d 个参数" % total)

    # ---- 4. 多客户端共享冻结骨干 ----
    exit_code = 0
    if not args.skip_federated:
        print("\n4. 多客户端共享冻结骨干")
        client_ids = [name.strip() for name in args.clients.split(",") if name.strip()]
        round_overrides = {
            "federated": {"rounds": 1, "local_epochs": 1, "participation": 1.0,
                          "local_max_batches": args.local_max_batches},
            "dataloader": {"batch_size": args.batch_size},
        }
        if args.model_path:
            round_overrides["model"] = {"path": args.model_path}

        server, _meta = build_experiment(cfg, device_spec=args.device, clients=client_ids,
                                         overrides=round_overrides)
        models = [server.clients[client_id].model for client_id in sorted(server.clients)]
        record("至少 2 个客户端可供比较", len(models) >= 2, "%d 个" % len(models))

        backbones = [model.backbone for model in models]
        record("所有客户端共享同一个骨干对象",
               all(backbone is backbones[0] for backbone in backbones))
        first = next(backbones[0].parameters())
        record("骨干权重只有一份存储",
               all(next(model.backbone.parameters()).data_ptr() == first.data_ptr()
                   for model in models),
               "%d 个参数，data_ptr=%d" % (sum(p.numel() for p in backbones[0].parameters()),
                                           first.data_ptr()))

        heads = [model.head for model in models]
        record("各客户端 head 是独立对象", len(set(id(head) for head in heads)) == len(heads))
        record("各客户端 head 权重是独立存储",
               len(set(head.weight.data_ptr() for head in heads)) == len(heads))

        states = [get_trainable_state(model) for model in models]
        record("每个客户端的联邦状态只含 head",
               all(all(key.startswith("head.") for key in state) for state in states))
        record("聚合张量数与客户端数无关",
               all(len(state) == 2 for state in states),
               "每个客户端 %d 个张量（head.weight / head.bias）" % len(states[0]))
        record("server 不再持有模型实例", not hasattr(server, "global_model"))
        if torch.cuda.is_available():
            print("  显存：已分配 %.2f GiB，预留 %.2f GiB（%d 个客户端共享同一份骨干）"
                  % (torch.cuda.memory_allocated() / 2 ** 30,
                     torch.cuda.memory_reserved() / 2 ** 30, len(models)))

        del server, models, backbones, heads, states

    # ---- 5. 一轮最小联邦 ----
    if not args.skip_federated:
        print("\n5. 最小联邦轮次（限批次，仅代码门槛）")
        overrides = {
            "federated": {"rounds": 1, "local_epochs": 1, "participation": 1.0,
                          "local_max_batches": args.local_max_batches},
            "dataloader": {"batch_size": args.batch_size},
        }
        if args.model_path:
            overrides["model"] = {"path": args.model_path}
        base = os.path.join(ROOT, "outputs")
        if not os.path.isdir(base):
            os.makedirs(base)
        workdir = tempfile.mkdtemp(prefix=".moment_tmp_", dir=base)
        try:
            summary, meta = run_federated(
                cfg, device_spec=args.device,
                clients=[name.strip() for name in args.clients.split(",") if name.strip()],
                overrides=overrides, output_dir=workdir)
            record("联邦轮次跑通", len(summary["val_scores"]) == 1)
            checkpoint = torch.load(os.path.join(workdir, "best.pt"), map_location="cpu")
            keys = sorted(checkpoint["global_state"])
            record("checkpoint 只含线性头", all(key.startswith("head.") for key in keys),
                   str(keys))
            record("meta 记录模型名", meta["model_name"] == "MOMENT", str(meta["model_name"]))
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    failed = CHECKS.count(False)
    print("\n" + "=" * 72)
    print("结论：%d 项检查，%d 项通过，%d 项失败" % (len(CHECKS), len(CHECKS) - failed, failed))
    print("VERDICT:", "FAIL" if failed else "PASS")
    print("（工程自检，不是实验结果）")
    return 1 if failed else exit_code


if __name__ == "__main__":
    sys.exit(main())
