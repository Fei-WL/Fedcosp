"""联邦客户端数据集：把一个客户端目录的 ``.npy`` 数据读成 ``(x, local_y, semantic_y)``。

数据布局（只读，不修改任何数据文件）::

    <data_root>/<base_dir>/<Setting>/<ClientN>/
        desc.json                                   # 客户端元信息：class_names / seq_len / num_features
        TRAIN_inputs.npy  TRAIN_labels.npy  TRAIN_ids.npy
        VAL_inputs.npy    VAL_labels.npy    VAL_ids.npy
        TEST_inputs.npy   TEST_labels.npy   TEST_ids.npy

约定（与 DATASET_AUDIT_ROTATEBEARING.md 一致）：

* 本地标签沿用客户端原有的 4/5 分类编号，``0`` 号是健康状态；
* 共享语义标签把本地 ``0`` 映射成 ``normal = 0``，其余本地标签全部折叠成 ``fault = 1``；
* 输入统一转 ``float32``（CWRU/PU 原始为 ``float64``），标签统一转 ``int64``（原始为 ``int32``）；
* ``*_ids.npy`` 只作来源追踪，既不作为窗口唯一 ID，也不进入 ``__getitem__`` 的返回值。

本模块不 import 单机 ``data_provider()``，也不改动它；联邦读取只经
``federated_data.build_client_loaders()``。
"""

import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

SPLITS = ("TRAIN", "VAL", "TEST")
DESC_NAME = "desc.json"


def load_client_desc(client_dir):
    """读取客户端 ``desc.json``；缺失时直接报错，不做兜底猜测。"""
    path = os.path.join(client_dir, DESC_NAME)
    if not os.path.isfile(path):
        raise FileNotFoundError("客户端缺少 %s: %s" % (DESC_NAME, path))
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def local_label_map(desc):
    """本地细粒度标签映射：``{标签编号: 类别名}``，编号即 ``class_names`` 下标。"""
    names = desc.get("class_names")
    if not names:
        raise ValueError("desc.json 缺少 class_names，无法建立本地标签映射")
    return dict((index, str(name)) for index, name in enumerate(names))


def semantic_label_map(local_map, normal_local_index=0):
    """共享语义映射：``normal_local_index`` 为 normal，其余全部为 fault。"""
    if normal_local_index not in local_map:
        raise ValueError("normal_local_index=%s 不在本地标签集合 %s 中"
                         % (normal_local_index, sorted(local_map)))
    return dict((index, 0 if index == normal_local_index else 1)
                for index in local_map)


def check_semantic_map(semantic_map, expected):
    """配置里写了 semantic_map 时，校验它覆盖该客户端的全部本地标签且取值一致。

    配置文件面向 14 个客户端写全 5 类（0-4），而 CWRU 客户端只有 4 类（0-3），
    因此只比对 ``expected`` 中出现的标签，多出来的键属于其它客户端，忽略即可。
    """
    actual = dict((int(key), int(value)) for key, value in semantic_map.items())
    missing = sorted(key for key in expected if key not in actual)
    if missing:
        raise ValueError("配置的 semantic_map 未覆盖本地标签 %s" % missing)
    mismatched = sorted((key, actual[key], expected[key])
                        for key in expected if actual[key] != expected[key])
    if mismatched:
        raise ValueError("配置的 semantic_map 与 normal_local_index 推导结果不一致：%s"
                         % ["标签%s 配置=%s 推导=%s" % item for item in mismatched])


class FederatedNpyDataset(Dataset):
    """单个客户端单个 split 的数据集。

    ``__getitem__`` 返回 ``(x, local_y, semantic_y)``：
    ``x`` 为 ``[L, C]`` 的 ``float32``，``local_y`` 与 ``semantic_y`` 为 ``[1]`` 的 ``int64``。
    """

    def __init__(self, client_dir, split, local_map, semantic_map, mmap=True,
                 normal_local_index=0):
        self.client_dir = client_dir
        self.client_id = os.path.basename(os.path.normpath(client_dir))
        self.split = str(split).upper()
        # 父语义里谁是 normal 由配置显式给出，供方法层（语义投影）交叉校验，
        # 不能让上层默认"本地下标 0 一定是 normal"。
        self.normal_local_index = int(normal_local_index)
        if self.split not in SPLITS:
            raise ValueError("split 必须是 %s 之一，收到 %r" % (SPLITS, split))
        self.local_map = dict((int(key), value) for key, value in local_map.items())
        self.semantic_map = dict((int(key), int(value)) for key, value in semantic_map.items())
        self.desc = load_client_desc(client_dir)

        prefix = os.path.join(client_dir, self.split)
        self.inputs_path = prefix + "_inputs.npy"
        self.labels_path = prefix + "_labels.npy"
        self.ids_path = prefix + "_ids.npy"
        for path in (self.inputs_path, self.labels_path):
            if not os.path.isfile(path):
                raise FileNotFoundError("缺少数据文件: %s" % path)

        # 输入用 mmap 只读打开，避免把整个客户端读进内存；标签与 id 很小，直接读入。
        self.inputs = np.load(self.inputs_path, mmap_mode="r" if mmap else None)
        self.labels = np.load(self.labels_path)
        self.ids = np.load(self.ids_path) if os.path.isfile(self.ids_path) else None

        self._validate()

    def _validate(self):
        if self.inputs.ndim != 3:
            raise ValueError("%s 的输入维度应为 3（[N, L, C]），实际 %s"
                             % (self.client_id, self.inputs.shape))
        if len(self.labels) != len(self.inputs):
            raise ValueError("%s/%s 的样本数与标签数不一致：%d vs %d"
                             % (self.client_id, self.split, len(self.inputs), len(self.labels)))
        if self.ids is not None and len(self.ids) != len(self.inputs):
            raise ValueError("%s/%s 的样本数与 ids 数不一致：%d vs %d"
                             % (self.client_id, self.split, len(self.inputs), len(self.ids)))
        if not np.issubdtype(self.labels.dtype, np.integer):
            raise ValueError("%s/%s 的标签不是整数类型：%s"
                             % (self.client_id, self.split, self.labels.dtype))

        desc_len = self.desc.get("seq_len")
        desc_feat = self.desc.get("num_features")
        if desc_len is not None and int(desc_len) != int(self.inputs.shape[1]):
            raise ValueError("%s 的 seq_len 与 desc.json 不一致：%d vs %s"
                             % (self.client_id, self.inputs.shape[1], desc_len))
        if desc_feat is not None and int(desc_feat) != int(self.inputs.shape[2]):
            raise ValueError("%s 的 num_features 与 desc.json 不一致：%d vs %s"
                             % (self.client_id, self.inputs.shape[2], desc_feat))

        unique = np.unique(self.labels)
        unknown_local = [int(v) for v in unique if int(v) not in self.local_map]
        if unknown_local:
            raise ValueError("%s/%s 出现本地映射外的标签 %s"
                             % (self.client_id, self.split, unknown_local))
        unknown_semantic = [int(v) for v in unique if int(v) not in self.semantic_map]
        if unknown_semantic:
            raise ValueError("%s/%s 出现语义映射外的标签 %s"
                             % (self.client_id, self.split, unknown_semantic))

    def __len__(self):
        return int(self.inputs.shape[0])

    def __getitem__(self, index):
        # np.array(..., dtype=float32) 一定产生可写副本，避免 torch 拿到 mmap 只读视图。
        x = torch.from_numpy(np.array(self.inputs[index], dtype=np.float32))
        local = int(self.labels[index])
        local_y = torch.tensor([local], dtype=torch.int64)
        semantic_y = torch.tensor([self.semantic_map[local]], dtype=torch.int64)
        return x, local_y, semantic_y

    # ---- 只读查询接口，供审计与测试使用，不参与训练 ----
    @property
    def sequence_length(self):
        return int(self.inputs.shape[1])

    @property
    def num_features(self):
        return int(self.inputs.shape[2])

    @property
    def class_names(self):
        return [self.local_map[key] for key in sorted(self.local_map)]

    @property
    def num_classes(self):
        """本客户端**本地**类别数（CWRU 4、PU/SEU 5）。多分类私有头用这个数。"""
        return len(self.local_map)

    def label_counts(self):
        """返回 ``(本地标签计数, 语义标签计数)``，键为标签编号。"""
        local_values, local_counts = np.unique(self.labels, return_counts=True)
        local = dict((int(v), int(c)) for v, c in zip(local_values, local_counts))
        semantic = {}
        for value, count in local.items():
            key = self.semantic_map[value]
            semantic[key] = semantic.get(key, 0) + count
        return local, semantic


def federated_collate(batch):
    """把 ``(x, local_y, semantic_y)`` 列表拼成 batch。

    返回 ``x[B,L,C]``、``local_y[B,1]``、``semantic_y[B,1]``、``padding_mask[B,L]``。
    窗口长度固定，因此 padding_mask 全为 True；它对应上游分类协议的
    ``model(x, padding_mask, None, None)`` 第二个入参。
    """
    xs, local_ys, semantic_ys = zip(*batch)
    x = torch.stack(xs, dim=0)
    local_y = torch.stack(local_ys, dim=0)
    semantic_y = torch.stack(semantic_ys, dim=0)
    padding_mask = torch.ones(x.shape[0], x.shape[1], dtype=torch.bool)
    return x, local_y, semantic_y, padding_mask
