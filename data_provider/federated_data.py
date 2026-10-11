"""联邦数据读取：解析 Setting 目录，为每个客户端建立 TRAIN / VAL / TEST DataLoader。

与单机入口的关系：``data_provider.data_factory.data_provider()`` 保持不变，联邦读取只走
本模块的 ``build_client_loaders()``。数据目录始终以只读方式打开，不写回任何 ``.npy``。

配置里与数据有关的字段::

    "dataset": {
      "root":     "/home/fwl/Project/dataset/RotateBearing",   # 也可用 FEDCOSP_DATA_ROOT 覆盖
      "base_dir": "00Base",
      "setting":  "Setting2",
      "mmap":     true
    },
    "task":    {"normal_local_index": 0, "semantic_map": {...}},   # semantic_map 可选，仅用于校验
    "dataloader": {"batch_size": 64, "num_workers": 0, "pin_memory": false, "drop_last": false}

Setting 目录按 ``<root>/<base_dir>/<setting>`` 解析；``base_dir`` 为空时退回 ``<root>/<setting>``。
"""

import json
import os
import re

import numpy as np
from torch.utils.data import DataLoader

from data_provider.federated_dataset import (
    SPLITS,
    FederatedNpyDataset,
    check_semantic_map,
    federated_collate,
    load_client_desc,
    local_label_map,
    semantic_label_map,
)

DEFAULT_BASE_DIR = "00Base"
ROOT_ENV_VAR = "FEDCOSP_DATA_ROOT"
CLIENT_PATTERN = re.compile(r"^Client(\d+)$")
LOADER_KEYS = {"TRAIN": "train", "VAL": "val", "TEST": "test"}


def load_config(path):
    """读取联邦 JSON 配置。"""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def resolve_data_root(cfg, root=None):
    """数据根目录优先级：显式参数 > 环境变量 > 配置文件。"""
    if root:
        return root
    env_root = os.environ.get(ROOT_ENV_VAR)
    if env_root:
        return env_root
    dataset = cfg.get("dataset", {})
    if not dataset.get("root"):
        raise ValueError("配置缺少 dataset.root，且未提供 root 参数或 %s" % ROOT_ENV_VAR)
    return dataset["root"]


def resolve_setting_dir(cfg, root=None, base_dir=None, setting=None):
    """定位 ``<root>/<base_dir>/<setting>``，退回 ``<root>/<setting>``。"""
    dataset = cfg.get("dataset", {})
    data_root = resolve_data_root(cfg, root)
    base = dataset.get("base_dir", DEFAULT_BASE_DIR) if base_dir is None else base_dir
    name = setting or dataset.get("setting")
    if not name:
        raise ValueError("配置缺少 dataset.setting，且未提供 setting 参数")

    candidates = []
    if base:
        candidates.append(os.path.join(data_root, base, name))
    candidates.append(os.path.join(data_root, name))
    for candidate in candidates:
        if os.path.isdir(candidate):
            return candidate
    raise FileNotFoundError("找不到 Setting 目录，已尝试：%s" % " ; ".join(candidates))


def list_clients(setting_dir):
    """列出 Setting 下的客户端目录，按编号排序（Client2 排在 Client10 前面）。"""
    numbered = []
    for name in os.listdir(setting_dir):
        match = CLIENT_PATTERN.match(name)
        if match and os.path.isdir(os.path.join(setting_dir, name)):
            numbered.append((int(match.group(1)), name))
    if not numbered:
        raise FileNotFoundError("%s 下没有 ClientN 目录" % setting_dir)
    return [name for _index, name in sorted(numbered)]


def client_label_maps(client_dir, normal_local_index=0, semantic_map=None):
    """返回 ``(desc, local_map, semantic_map)``；配置里给了 semantic_map 就顺带校验。"""
    desc = load_client_desc(client_dir)
    local_map = local_label_map(desc)
    derived = semantic_label_map(local_map, normal_local_index)
    if semantic_map:
        check_semantic_map(semantic_map, derived)
    return desc, local_map, derived


def build_client_datasets(cfg, root=None, base_dir=None, setting=None, clients=None, splits=SPLITS):
    """返回 ``{client_id: {"train"/"val"/"test": FederatedNpyDataset}}``。"""
    setting_dir = resolve_setting_dir(cfg, root=root, base_dir=base_dir, setting=setting)
    task = cfg.get("task", {})
    normal_local_index = int(task.get("normal_local_index", 0))
    semantic_map = task.get("semantic_map")
    mmap = bool(cfg.get("dataset", {}).get("mmap", True))

    names = list(clients) if clients else list_clients(setting_dir)
    result = {}
    for name in names:
        client_dir = os.path.join(setting_dir, name)
        _desc, local_map, derived = client_label_maps(client_dir, normal_local_index, semantic_map)
        result[name] = {}
        for split in splits:
            dataset = FederatedNpyDataset(client_dir, split, local_map, derived, mmap=mmap)
            result[name][LOADER_KEYS[split]] = dataset
    return result


def build_client_loaders(cfg, root=None, base_dir=None, setting=None, clients=None, splits=SPLITS):
    """返回 ``{client_id: {"train"/"val"/"test": DataLoader}}``。

    TRAIN 允许 shuffle；VAL 与 TEST 固定顺序（shuffle=False）。所有 split 共用
    ``federated_collate``，输出 ``x[B,L,C]``、``local_y[B,1]``、``semantic_y[B,1]``、``padding_mask[B,L]``。
    """
    datasets = build_client_datasets(cfg, root=root, base_dir=base_dir, setting=setting,
                                     clients=clients, splits=splits)
    options = cfg.get("dataloader", {})
    batch_size = int(options.get("batch_size", 64))
    num_workers = int(options.get("num_workers", 0))
    pin_memory = bool(options.get("pin_memory", False))
    drop_last = bool(options.get("drop_last", False))

    loaders = {}
    for client_id, per_split in datasets.items():
        loaders[client_id] = {}
        for split, dataset in per_split.items():
            loaders[client_id][split] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=(split == "train"),
                num_workers=num_workers,
                pin_memory=pin_memory,
                drop_last=drop_last,
                collate_fn=federated_collate,
            )
    return loaders


def describe_clients(cfg, root=None, base_dir=None, setting=None):
    """只读描述：每个客户端的来源、类别名与三个 split 的样本数，供审计和日志使用。"""
    setting_dir = resolve_setting_dir(cfg, root=root, base_dir=base_dir, setting=setting)
    task = cfg.get("task", {})
    normal_local_index = int(task.get("normal_local_index", 0))
    rows = []
    for name in list_clients(setting_dir):
        client_dir = os.path.join(setting_dir, name)
        desc, local_map, derived = client_label_maps(client_dir, normal_local_index,
                                                     task.get("semantic_map"))
        row = {
            "client_id": name,
            "client_dir": client_dir,
            "name": desc.get("name"),
            "source": desc.get("dataset"),
            "class_names": [local_map[key] for key in sorted(local_map)],
            "semantic_map": derived,
            "split_mode": (desc.get("split") or {}).get("mode"),
        }
        for split in SPLITS:
            path = os.path.join(client_dir, "%s_labels.npy" % split)
            row[LOADER_KEYS[split]] = int(len(np.load(path))) if os.path.isfile(path) else None
        rows.append(row)
    return {"setting_dir": setting_dir, "clients": rows}
