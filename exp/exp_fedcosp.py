"""FedCoSP 的装配与运行入口（spec §6：入口脚本只负责构造模型/客户端/服务器）。

与 ``exp/exp_federated.py`` 并列：后者跑基础联邦基线（单头），本文件跑共享–私有方法。

装配顺序：

1. 建各客户端 DataLoader，取窗口形状与**每客户端自己的** $K_i$；
2. 每个客户端一份 :class:`FedCoSPModel`（私有 adapter/fine head 形状随 $K_i$ 不同）；
3. 冻结的 MOMENT 骨干在所有客户端之间共享同一实例（deepcopy memo），避免 14 份权重；
4. 共享状态取第一个客户端的共享侧（所有客户端的共享侧形状一致，这是能聚合的前提）；
5. 原型库 :class:`PrototypeBank` 建在共享投影的维度上，由服务器持有并逐轮更新。
"""

import copy
import json
import os
import subprocess
import sys
import time

import torch

from data_provider.federated_data import build_client_loaders, resolve_setting_dir
from exp.exp_federated import environment_info, resolve_device, set_seed
from federated.client_fedcosp import FedCoSPClient
from federated.server_fedcosp import FedCoSPServer, default_bank
from federated.state_partition import load_private_state, shared_state
from models.fedcosp_modules import build_projections, fedcosp_loss  # noqa: F401  导出给测试
from models.moment_fedcosp import FedCoSPModel, build_fedcosp_model


def _shared_frozen_children(model):
    """整体冻结的子模块（MOMENT 骨干）在同组客户端之间共享同一实例。"""
    shared_modules = {}
    for _name, module in model.named_children():
        if not any(parameter.requires_grad for parameter in module.parameters()):
            module.eval()
            shared_modules[id(module)] = module
    return shared_modules


def build_fedcosp_experiment(cfg, root=None, base_dir=None, setting=None, device_spec="auto",
                             clients=None, overrides=None):
    """装配 :class:`FedCoSPServer`，返回 ``(server, meta)``。"""
    cfg = copy.deepcopy(cfg)
    if overrides:
        for section, values in overrides.items():
            target = cfg.setdefault(section, {})
            if not isinstance(target, dict):
                raise ValueError("配置段 %r 不是字典，无法用 --set 覆盖" % section)
            _deep_update(target, values)

    setting_dir = resolve_setting_dir(cfg, root=root, base_dir=base_dir, setting=setting)
    loaders = build_client_loaders(cfg, root=root, base_dir=base_dir, setting=setting,
                                   clients=clients)
    projections = build_projections(loaders)
    first = loaders[sorted(loaders)[0]]["train"].dataset
    seq_len = first.sequence_length
    channels = first.num_features
    for client_id, per_split in loaders.items():
        dataset = per_split["train"].dataset
        if dataset.sequence_length != seq_len or dataset.num_features != channels:
            raise ValueError("%s 的窗口形状与其它客户端不一致" % client_id)

    device = resolve_device(device_spec)
    set_seed(cfg.get("seed"))
    model_cfg = cfg.get("model", {})
    params = dict(model_cfg.get("params", {}))
    shared_dim = int(float(params.get("shared_dim")))
    private_dim = int(float(params.get("private_dim", shared_dim)))

    # 先建一个原型模型拿到骨干（MOMENT 只加载一次），再按每个客户端自己的 K_i 复制
    prototype = build_fedcosp_model(model_cfg, seq_len,
                                    fine_classes=projections[sorted(projections)[0]].num_classes)
    shared_modules = _shared_frozen_children(prototype)
    backbone_dim = prototype.backbone_dim

    clients_map = {}
    for client_id in sorted(loaders):
        projection = projections[client_id]
        model = copy.deepcopy(prototype, dict(shared_modules))
        # 私有 fine head 的输出维度随 K_i 变化：这里按客户端重建 fine head，
        # 保证 4 类与 5 类客户端各自的私有头形状正确。
        model.fine_head = torch.nn.Linear(shared_dim + private_dim, projection.num_classes)
        clients_map[client_id] = FedCoSPClient(client_id, model, loaders[client_id], cfg,
                                              device, projection, None)
    initial_shared = shared_state(clients_map[sorted(clients_map)[0]].model)
    del prototype, shared_modules

    bank = default_bank(cfg, shared_dim)
    for client in clients_map.values():
        client.bank = bank                      # 同一个原型库实例，服务器更新、客户端只读
    server = FedCoSPServer(clients_map, cfg, bank, projections, initial_shared=initial_shared)

    meta = {
        "method": "fedcosp",
        "setting_dir": setting_dir,
        "setting": os.path.basename(setting_dir),
        "model_name": model_cfg.get("name"),
        "model_params": params,
        "backbone_dim": int(backbone_dim),
        "shared_dim": int(shared_dim),
        "private_dim": int(private_dim),
        "seq_len": seq_len,
        "channels": channels,
        "device": str(device),
        "clients": sorted(loaders),
        "client_fine_classes": dict((client_id, projections[client_id].num_classes)
                                    for client_id in sorted(projections)),
        "client_train_samples": dict((cid, clients_map[cid].num_examples)
                                     for cid in sorted(clients_map)),
        "shared_keys": server.partition["shared_keys"],
        "private_keys": server.partition["private_keys"],
        "shared_params": server.partition["shared_params"],
        "private_params": server.partition["private_params"],
        "seed": cfg.get("seed"),
        "environment": environment_info(device),
        "effective_config": cfg,
    }
    return server, meta


def run_fedcosp(cfg, root=None, base_dir=None, setting=None, device_spec="auto", clients=None,
                overrides=None, output_dir=None, resume=None, checkpoint_every=5):
    """跑完 FedCoSP 训练并写出产物，返回 ``(summary, meta)``。"""
    started = time.time()
    server, meta = build_fedcosp_experiment(cfg, root=root, base_dir=base_dir, setting=setting,
                                            device_spec=device_spec, clients=clients,
                                            overrides=overrides)
    directory = output_dir or cfg.get("output_dir") or os.path.join("outputs", "fedcosp")
    if not os.path.isdir(directory):
        os.makedirs(directory)

    if resume:
        server.resume_path = resume
        server.checkpoint_every = int(checkpoint_every)
        if os.path.exists(resume):
            server.load_resume_state(resume)
        else:
            server.log("[resume] 断点 %s 不存在，从头开始" % resume)
    summary = server.fit()
    summary["meta"] = dict((key, value) for key, value in meta.items()
                           if key != "effective_config")
    summary["elapsed_seconds"] = round(time.time() - started, 2)

    with open(os.path.join(directory, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    with open(os.path.join(directory, "config_effective.json"), "w", encoding="utf-8") as handle:
        json.dump(meta["effective_config"], handle, ensure_ascii=False, indent=2)
    server.save_history(os.path.join(directory, "rounds.json"))
    checkpoint = server.save_checkpoint(os.path.join(directory, "best.pt"),
                                        extra={"setting": meta["setting"],
                                               "model_name": meta["model_name"]})
    server.log("产物目录        : %s" % os.path.abspath(directory))
    server.log("最佳 checkpoint : %s" % os.path.abspath(checkpoint))
    server.log("总耗时          : %.2fs" % summary["elapsed_seconds"])
    with open(os.path.join(directory, "run.log"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(server.log_lines) + "\n")
    return summary, meta


def main(argv=None):  # pragma: no cover - 入口只做参数解析与转发
    import argparse

    parser = argparse.ArgumentParser(description="FedCoSP 共享–私有方法训练入口")
    parser.add_argument("--config", required=True)
    parser.add_argument("--root", default=None)
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--setting", default=None)
    parser.add_argument("--clients", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--algorithm", default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--local-epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume", default=None, metavar="PATH",
                        help="断点文件（latest.pt）；存在则接着跑，否则从头开始")
    parser.add_argument("--checkpoint-every", type=int, default=5,
                        help="每多少轮写一次断点（默认 5）")
    parser.add_argument("--set", action="append", default=None, metavar="KEY=VALUE",
                        help="覆盖任意配置项（点号路径），例如 --set fedcosp.fault_prototypes=6")
    args = parser.parse_args(argv)

    from data_provider.federated_data import load_config
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    overrides = {}
    for item in args.set or []:
        if "=" not in item:
            raise SystemExit("--set 需要 KEY=VALUE 形式，收到 %r" % item)
        key, value = item.split("=", 1)
        _apply_override(overrides, key.strip(), _parse_scalar(value))
    if args.algorithm:
        overrides.setdefault("federated", {})["algorithm"] = args.algorithm
    if args.rounds is not None:
        overrides.setdefault("federated", {})["rounds"] = args.rounds
    if args.local_epochs is not None:
        overrides.setdefault("federated", {})["local_epochs"] = args.local_epochs

    clients = [name.strip() for name in args.clients.split(",")] if args.clients else None
    summary, meta = run_fedcosp(cfg, root=args.root, base_dir=args.base_dir,
                                setting=args.setting, device_spec=args.device, clients=clients,
                                overrides=overrides, output_dir=args.output_dir,
                                resume=args.resume, checkpoint_every=args.checkpoint_every)
    aggregated = summary["test_summary"]
    coarse = summary["test_coarse_summary"]
    print("")
    print("FedCoSP TEST（fine 主任务 / coarse 辅助任务）")
    print("客户端宏平均 : fine macro-F1 %.4f   coarse macro-F1 %.4f"
          % (aggregated["client_macro_f1"], coarse["client_macro_f1"]))
    print("最差客户端   : %s (fine macro-F1 %.4f)"
          % (aggregated["worst_client_id_f1"], aggregated["worst_client_f1"]))
    print("轮次         : 跑满 %d/%d 轮%s，最佳第 %d 轮"
          % (summary["rounds_run"], summary["rounds"], "（早停）" if summary["stopped_early"]
             else "", summary["best"]["round"]))
    print("产物 : %s" % os.path.abspath(args.output_dir or cfg.get("output_dir", "outputs")))
    return 0


def _deep_update(target, values):
    """递归合并覆盖值：``--set fedcosp.loss_weights.residual=0`` 只改一个键，不整段替换。"""
    for key, value in values.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = value


def _apply_override(overrides, key, value):
    """把点号路径写进 overrides：``fedcosp.loss_weights.match=0.2`` 之类可以嵌套任意层。

    层层创建字典，末层赋值。这样单个损失权重可以在命令行上单独改，不必复制整份配置。
    """
    parts = [chunk for chunk in str(key).split(".") if chunk]
    if len(parts) < 2:
        raise SystemExit("--set 的键至少要有一层分组（例如 federated.rounds），收到 %r" % key)
    node = overrides
    for chunk in parts[:-1]:
        current = node.get(chunk)
        if not isinstance(current, dict):
            current = {}
            node[chunk] = current
        node = current
    node[parts[-1]] = value


def _parse_scalar(text):
    lowered = str(text).strip().lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    if lowered in ("none", "null"):
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
