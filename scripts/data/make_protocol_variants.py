"""从 Setting1 生成信息缺失协议变体（B 缺类 / A 低标注）。

用法（在服务器数据目录旁执行）：
  python -m scripts.data.make_protocol_variants \
      --setting-dir /home/fwl/Project/dataset/RotateBearing/00Base/Setting1 \
      --out-root    /home/fwl/Project/dataset/RotateBearing/00Base \
      --protocols B A --ratios 0.05 0.10 0.20 --seed 3407

产物：
  Setting1_B/       训练/验证只保留"可见类"，TEST 保留全 K 类（头仍为 K 类）
  Setting1_A05/     训练集每类保留 5% 标签，VAL/TEST 不变
  Setting1_A10/ A20/

设计（B）：
  - 每个组按 class_names 识别；Normal（类 0）恒可见；
  - CWRU(4 类)：每客户端隐藏 1 个故障类（循环）；
  - SEU(5 类)：两个客户端各隐藏 2 个故障类；
  - SDUST(10 类)：三个客户端各隐藏一类故障族（内/外/滚动体各 3 档）；
  - HUST(9 类)：5 个客户端各隐藏 4 个故障类，保证每个故障类至少 2 个客户端可见。
"""

import argparse
import json
import os
import shutil

import numpy as np

SPLITS = ("TRAIN", "VAL", "TEST")


def load_desc(client_dir):
    with open(os.path.join(client_dir, "desc.json"), encoding="utf-8") as handle:
        return json.load(handle)


def group_clients(setting_dir):
    groups = {}
    for name in sorted(os.listdir(setting_dir), key=lambda x: int(x.replace("Client", "")) if x.startswith("Client") else 10**9):
        path = os.path.join(setting_dir, name)
        if not os.path.isdir(path) or not name.startswith("Client"):
            continue
        desc = load_desc(path)
        key = tuple(desc["class_names"])
        groups.setdefault(key, []).append(name)
    return groups


def visible_sets(class_names, clients):
    """按组的类别数返回 {client: 可见类下标列表}；类 0（Normal）恒可见。"""
    k = len(class_names)
    if k == 4:      # CWRU: 3 个故障类，4 客户端各隐藏 1 个
        hide = [[1], [2], [3], [1]]
    elif k == 5:    # SEU: 4 个故障类，2 客户端各隐藏 2 个
        hide = [[1, 2], [3, 4]]
    elif k == 10:   # SDUST: 9 个故障类（内/外/滚动体各 3 档），3 客户端各隐藏一个族
        hide = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    elif k == 9:    # HUST: 8 个故障类，5 客户端各隐藏 4 个（每类可见 2-3 次）
        hide = [[1, 2, 3, 4], [3, 4, 5, 6], [5, 6, 7, 8], [1, 2, 7, 8], [1, 3, 5, 7]]
    else:
        raise ValueError("未知类别数 %d，需要先补 hide 设计" % k)
    if len(hide) != len(clients):
        raise ValueError("组内客户端数 %d 与 hide 设计 %d 不一致" % (len(clients), len(hide)))
    out = {}
    for client, hidden in zip(clients, hide):
        out[client] = [c for c in range(k) if c not in hidden]
    return out


def write_client(src_dir, dst_dir, keep_mask=None, desc_extra=None):
    os.makedirs(dst_dir, exist_ok=True)
    desc = load_desc(src_dir)
    for split in SPLITS:
        inputs = np.load(os.path.join(src_dir, "%s_inputs.npy" % split), mmap_mode="r")
        labels = np.load(os.path.join(src_dir, "%s_labels.npy" % split))
        ids = np.load(os.path.join(src_dir, "%s_ids.npy" % split))
        if keep_mask is not None and split in keep_mask:
            idx = keep_mask[split]
            np.save(os.path.join(dst_dir, "%s_inputs.npy" % split), np.asarray(inputs[idx]))
            np.save(os.path.join(dst_dir, "%s_labels.npy" % split), labels[idx])
            np.save(os.path.join(dst_dir, "%s_ids.npy" % split), ids[idx])
        else:
            shutil.copy2(os.path.join(src_dir, "%s_inputs.npy" % split),
                         os.path.join(dst_dir, "%s_inputs.npy" % split))
            np.save(os.path.join(dst_dir, "%s_labels.npy" % split), labels)
            np.save(os.path.join(dst_dir, "%s_ids.npy" % split), ids)
    if desc_extra:
        desc.update(desc_extra)
    with open(os.path.join(dst_dir, "desc.json"), "w", encoding="utf-8") as handle:
        json.dump(desc, handle, indent=4, ensure_ascii=False)


def build_b(setting_dir, out_root, seed):
    out_dir = os.path.join(out_root, "Setting1_B")
    groups = group_clients(setting_dir)
    for class_names, clients in groups.items():
        vis = visible_sets(class_names, clients)
        for client in clients:
            src = os.path.join(setting_dir, client)
            visible = vis[client]
            mask = {}
            for split in ("TRAIN", "VAL"):
                labels = np.load(os.path.join(src, "%s_labels.npy" % split))
                mask[split] = np.flatnonzero(np.isin(labels, visible))
            write_client(src, os.path.join(out_dir, client), keep_mask=mask,
                         desc_extra={"protocol": "B_missing_classes",
                                     "seen_class_ids": visible})
            print("B %-10s 可见类=%s" % (client, visible))
    print("-> %s" % out_dir)


def build_a(setting_dir, out_root, ratio, seed):
    tag = int(round(ratio * 100))
    out_dir = os.path.join(out_root, "Setting1_A%02d" % tag)
    rng = np.random.default_rng(seed)
    for client in sorted(os.listdir(setting_dir), key=lambda x: int(x.replace("Client", "")) if x.startswith("Client") else 10**9):
        src = os.path.join(setting_dir, client)
        if not os.path.isdir(src) or not client.startswith("Client"):
            continue
        labels = np.load(os.path.join(src, "TRAIN_labels.npy"))
        keep = []
        for c in np.unique(labels):
            pos = np.flatnonzero(labels == c)
            n = max(1, int(round(len(pos) * ratio)))
            keep.append(np.sort(rng.choice(pos, size=n, replace=False)))
        idx = np.sort(np.concatenate(keep))
        write_client(src, os.path.join(out_dir, client), keep_mask={"TRAIN": idx},
                     desc_extra={"protocol": "A_label_fraction",
                                 "label_fraction": ratio,
                                 "labeled_train": int(idx.size)})
        print("A%02d %-10s TRAIN %d -> %d" % (tag, client, labels.size, idx.size))
    print("-> %s" % out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成信息缺失协议变体（B/A）")
    parser.add_argument("--setting-dir", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--protocols", nargs="+", default=["B", "A"], choices=["B", "A"])
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.05, 0.10, 0.20])
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()
    if "B" in args.protocols:
        build_b(args.setting_dir, args.out_root, args.seed)
    if "A" in args.protocols:
        for ratio in args.ratios:
            build_a(args.setting_dir, args.out_root, ratio, args.seed)
