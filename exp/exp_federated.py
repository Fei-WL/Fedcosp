"""从配置创建模型、数据、客户端和服务器，并跑完一次联邦训练。

这是第三步唯一负责“把零件装配起来”的文件：

* 数据：:func:`data_provider.federated_data.build_client_loaders` 建 14/5 个客户端的
  TRAIN / VAL / TEST DataLoader；
* 模型：按 ``model.name`` 从 ``models/`` 取分类模型，形状由数据决定（``seq_len``、
  通道数、类别数）；每个客户端一份独立副本；
* 训练：:class:`federated.client.FederatedClient` + :class:`federated.server.FederatedServer`；
* 产物：``summary.json``、``rounds.json``、``run.log`` 和最佳 checkpoint ``best.pt``
  （``*.pt`` 已被 .gitignore 排除）。

任务口径由 ``task.target`` 决定：

* ``shared``：所有客户端共用 normal/fault 二分类语义头（类别数固定 2），初始状态一致，
  可以做 FedAvg 聚合；
* ``local``：每个客户端用自己的 4/5 类**私有**诊断头（类别数来自各自 ``desc.json``），
  头形状不同则没有共同的初始状态、也不能聚合——方案 §7 的“共享语义头 + 客户端私有
  多分类头”需要先实现共享–私有模块，当前只支持 ``local_only``。
"""

import copy
import json
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch

from data_provider.federated_data import build_client_loaders, resolve_setting_dir
from federated.aggregation import get_trainable_state
from federated.client import FederatedClient
from federated.model_io import build_model
from federated.server import FederatedServer

SHARED_TASKS = {"normal_fault": 2}


def set_seed(seed):
    """固定 python / numpy / torch 的随机源，保证同一配置可复现。"""
    if seed is None:
        return
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(spec):
    """``auto`` 选显存最空闲的 GPU；没有 CUDA 时退回 CPU。"""
    if spec == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    if spec and spec != "auto":
        return torch.device(spec)
    best = max(range(torch.cuda.device_count()),
               key=lambda index: torch.cuda.mem_get_info(index)[0])
    return torch.device("cuda:%d" % best)


def environment_info(device):
    """记录运行环境，便于事后核对。"""
    info = {
        "python": ".".join(str(part) for part in sys.version_info[:3]),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": str(device),
    }
    if device.type == "cuda":
        info["device_name"] = torch.cuda.get_device_name(device)
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001  非 git 环境下只是少一条信息
        info["git_commit"] = None
    return info


def build_experiment(cfg, root=None, base_dir=None, setting=None, device_spec="auto",
                     clients=None, overrides=None):
    """按配置装配 ``FederatedServer``，返回 ``(server, meta)``。"""
    cfg = copy.deepcopy(cfg)
    if overrides:
        for section, values in overrides.items():
            cfg.setdefault(section, {}).update(values)

    setting_dir = resolve_setting_dir(cfg, root=root, base_dir=base_dir, setting=setting)
    task_cfg = cfg.get("task", {})
    target = str(task_cfg.get("target", "shared")).lower()
    if target not in ("shared", "local"):
        raise ValueError("不支持的 task.target %r，可选 shared / local" % target)

    shared_task = str(task_cfg.get("shared", "normal_fault"))
    if shared_task not in SHARED_TASKS:
        raise ValueError("不支持的共享任务 %r，当前支持：%s" % (shared_task, sorted(SHARED_TASKS)))
    num_class = SHARED_TASKS[shared_task]

    loaders = build_client_loaders(cfg, root=root, base_dir=base_dir, setting=setting, clients=clients)
    first = loaders[sorted(loaders)[0]]["train"].dataset
    seq_len = first.sequence_length
    channels = first.num_features
    for client_id, per_split in loaders.items():
        dataset = per_split["train"].dataset
        if dataset.sequence_length != seq_len or dataset.num_features != channels:
            raise ValueError("%s 的窗口形状与其它客户端不一致：%d/%d"
                             % (client_id, dataset.sequence_length, dataset.num_features))

    # 每个客户端的类别数：共享语义任务固定 2；私有诊断头用各自的 4/5 类。
    if target == "local":
        client_num_class = dict((client_id, loaders[client_id]["train"].dataset.num_classes)
                                for client_id in sorted(loaders))
    else:
        client_num_class = dict((client_id, num_class) for client_id in sorted(loaders))

    device = resolve_device(device_spec)
    set_seed(cfg.get("seed"))
    model_cfg = cfg.get("model", {})

    # 按类别数分组构建原型：类别数相同的客户端共用一份原型，不同类别数必须是不同的头，
    # 没法共用（CWRU 4 类、PU/SEU 5 类 → 两份原型、两份冻结骨干）。
    prototypes = {}
    unknown_params = []
    for client_num in sorted(set(client_num_class.values())):
        prototype, _configs, unknown_params = build_model(model_cfg, seq_len, channels,
                                                         client_num)
        prototypes[client_num] = prototype

    # 整体冻结的子模块（例如 MOMENT 骨干）在同一类别数分组内共享同一个实例：
    # 把 id 预先塞进 deepcopy 的 memo 里，复制时直接复用对象而不是再复制一份权重。
    # 前提是该子模块整体冻结；只要里面还有可训练参数，就仍然按客户端各复制一份。
    federated_clients = {}
    for client_num, prototype in prototypes.items():
        shared_modules = {}
        for _name, module in prototype.named_children():
            if not any(parameter.requires_grad for parameter in module.parameters()):
                module.eval()
                shared_modules[id(module)] = module
        members = [client_id for client_id in sorted(loaders)
                   if client_num_class[client_id] == client_num]
        for client_id in members:
            model = copy.deepcopy(prototype, dict(shared_modules))
            federated_clients[client_id] = FederatedClient(client_id, model, loaders[client_id],
                                                           cfg, device)
        del shared_modules

    # 初始状态：只有所有客户端的头形状一致时才存在“共同的起点”。
    # 私有头类别数不同（4 与 5）时没有共同状态，交给 FederatedServer 判定能否聚合。
    if len(set(client_num_class.values())) == 1:
        initial_state = get_trainable_state(next(iter(prototypes.values())))
    else:
        initial_state = None
    del prototypes

    server = FederatedServer(initial_state, federated_clients, cfg)

    meta = {
        "setting_dir": setting_dir,
        "setting": os.path.basename(setting_dir),
        "task_target": target,
        "shared_task": shared_task,
        "num_class": num_class,
        "client_num_class": client_num_class,
        "shared_initial_state": initial_state is not None,
        "seq_len": seq_len,
        "channels": channels,
        "model_name": model_cfg.get("name"),
        "model_params": dict(model_cfg.get("params", {})),
        "unknown_model_params": unknown_params,
        "device": str(device),
        "clients": sorted(loaders),
        "client_train_samples": dict((cid, federated_clients[cid].num_examples)
                                     for cid in sorted(loaders)),
        "algorithm": server.algorithm,
        "rounds": server.rounds,
        "local_epochs": int(cfg.get("federated", {}).get("local_epochs", 1)),
        "participation": server.participation,
        "seed": cfg.get("seed"),
        "environment": environment_info(device),
        # 生效配置（含命令行覆盖），由 run_federated 单独写成 config_effective.json
        "effective_config": cfg,
    }
    return server, meta


def run_federated(cfg, root=None, base_dir=None, setting=None, device_spec="auto",
                  clients=None, overrides=None, output_dir=None, resume=None, checkpoint_every=5):
    """跑完整个联邦训练并写出产物，返回 ``(summary, meta)``。"""
    started = time.time()
    server, meta = build_experiment(cfg, root=root, base_dir=base_dir, setting=setting,
                                    device_spec=device_spec, clients=clients, overrides=overrides)
    directory = output_dir or cfg.get("output_dir") or os.path.join("outputs", "federated")
    if not os.path.isdir(directory):
        os.makedirs(directory)

    server.log("=" * 72)
    server.log("FedCoSP 联邦训练：%s" % meta["setting"])
    server.log("=" * 72)
    for key in ("setting_dir", "clients", "task_target", "shared_task", "num_class",
                "model_name", "seq_len", "channels",
                "algorithm", "rounds", "local_epochs", "participation", "seed", "device"):
        server.log("%-16s: %s" % (key, meta[key]))
    if meta["task_target"] == "local":
        counts = {}
        for value in meta["client_num_class"].values():
            counts[value] = counts.get(value, 0) + 1
        server.log("%-16s: %s（每客户端私有头，不聚合）"
                   % ("客户端类别数", ", ".join("%d 类 x%d 个客户端" % (num, count)
                                                for num, count in sorted(counts.items()))))
    server.log("模型参数覆盖    : %s" % (meta["model_params"] or "（使用默认值）"))
    if meta["unknown_model_params"]:
        server.log("!! 配置里这些模型参数没有默认值，可能拼错：%s" % meta["unknown_model_params"])

    if resume:
        server.resume_path = resume
        server.checkpoint_every = int(checkpoint_every)
        if os.path.exists(resume):
            server.load_resume_state(resume)
        else:
            server.log("[resume] 断点 %s 不存在，从头开始" % resume)
    summary = server.fit()
    # summary.json 里不重复塞整份配置，配置单独写 config_effective.json
    summary["meta"] = dict((key, value) for key, value in meta.items()
                           if key != "effective_config")
    summary["elapsed_seconds"] = round(time.time() - started, 2)

    with open(os.path.join(directory, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    with open(os.path.join(directory, "config_effective.json"), "w", encoding="utf-8") as handle:
        json.dump(meta.get("effective_config", {}), handle, ensure_ascii=False, indent=2)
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
