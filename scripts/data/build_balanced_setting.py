"""构造"类内均衡"的派生数据 setting（只读源数据，写新的 base_dir）。

背景
----
现有数据只有 `00Base/Setting1`（5 客户端，按数据源合并）与 `00Base/Setting2`
（14 客户端，按工况拆分），**两者都不是类内均衡的**：Setting2 里 SEU 的 4 个客户端恰好
每类 559（完全均衡），而 CWRU 的 8 个客户端 max/min 达 1.67–3.49，PU 为 2.0。
`docs/FedCoSP_论文阅读与研究思考整理_20261123.docx` 也要求"均衡口径必须显式写进配置与
统计表，不能由 Normal/Fault 合并比例推断"。

本脚本按两种口径生成派生设置（**只裁 TRAIN，VAL/TEST 原样复制**，符合
`DATASET_AUDIT_ROTATEBEARING.md` 的"不要重采样验证/测试数据"）：

* ``per_client``（推荐，默认）：每个客户端每类裁到**该客户端自己的最小类计数**。
  类内均衡，但客户端总量仍随 $K_i$ 与数据量自然不同（$K=4$ 与 $K=5$ 不可能等大）。
* ``global``：所有客户端所有类统一裁到**全局最小类计数**（更严格，但 SEU 会损失 ~50% 数据）。

安全约束（写死在代码里）：

1. 源目录只以 ``mmap_mode="r"`` 打开，绝不写入；
2. 输出必须落在**新的 base_dir**（不能等于源 base_dir），且目标目录已存在时默认拒绝；
3. 每个客户端的抽样索引由固定 seed 生成、排序后保持时间顺序；
4. 落盘 ``manifest.json`` 记录源/目标路径、抽样规则、seed、逐客户端逐类计数与输出 SHA-256。

用法::

    # 只看统计，不写盘（默认）
    python scripts/data/build_balanced_setting.py --root E:/Code/RotateBearing --setting Setting2

    # 确认后落盘
    python scripts/data/build_balanced_setting.py --root E:/Code/RotateBearing \
        --setting Setting2 --output-base-dir 01Balanced --write
"""

import argparse
import hashlib
import json
import os
import shutil
import sys

import numpy as np

SPLITS = ("TRAIN", "VAL", "TEST")
DESC = "desc.json"


def client_dirs(setting_dir):
    names = [name for name in os.listdir(setting_dir)
             if os.path.isdir(os.path.join(setting_dir, name))]
    return sorted(names, key=lambda name: int("".join(ch for ch in name if ch.isdigit()) or 0))


def count_classes(labels, num_classes):
    return [int((labels == index).sum()) for index in range(num_classes)]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def plan_caps(info, mode):
    """计算每个客户端每类的裁剪上限。``info``: {client: {"counts": [...]}}。"""
    if mode == "global":
        global_min = min(min(entry["counts"]) for entry in info.values())
        return dict((client, [global_min] * len(entry["counts"]))
                    for client, entry in info.items()), global_min
    caps = {}
    for client, entry in info.items():
        local_min = min(entry["counts"])
        caps[client] = [local_min] * len(entry["counts"])
    return caps, None


def subsample_indices(labels, cap, seed, client_index):
    """每类按 cap 抽样，返回**排序后**的索引（保持时间顺序）。"""
    generator = np.random.default_rng(int(seed) + 1000 * int(client_index))
    chosen = []
    for label in range(len(cap)):
        index = np.nonzero(labels == label)[0]
        if index.size > cap[label]:
            index = np.sort(generator.choice(index, size=cap[label], replace=False))
        chosen.append(index)
    return np.sort(np.concatenate(chosen)).astype(np.int64)


def main(argv=None):
    parser = argparse.ArgumentParser(description="构造类内均衡的派生 setting（只读源数据）")
    parser.add_argument("--root", required=True, help="数据集根，例如 E:/Code/RotateBearing")
    parser.add_argument("--source-base-dir", default="00Base")
    parser.add_argument("--setting", default="Setting2")
    parser.add_argument("--mode", choices=("per_client", "global"), default="per_client")
    parser.add_argument("--output-base-dir", default="01Balanced")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--write", action="store_true", help="真正落盘；默认只打印统计")
    args = parser.parse_args(argv)

    source = os.path.join(args.root, args.source_base_dir, args.setting)
    if not os.path.isdir(source):
        raise SystemExit("源 setting 不存在：%s" % source)
    target = os.path.join(args.root, args.output_base_dir, args.setting)
    if os.path.abspath(target).startswith(os.path.abspath(source) + os.sep) \
            or os.path.abspath(source) == os.path.abspath(target):
        raise SystemExit("拒绝写入源目录：%s" % target)
    if args.write and os.path.exists(target):
        raise SystemExit("目标已存在，拒绝覆盖：%s（先手动删除或换 --output-base-dir）" % target)

    clients = client_dirs(source)
    info = {}
    for client in clients:
        directory = os.path.join(source, client)
        with open(os.path.join(directory, DESC), encoding="utf-8") as handle:
            desc = json.load(handle)
        names = desc.get("class_names") or []
        labels = np.load(os.path.join(directory, "TRAIN_labels.npy"))
        counts = count_classes(labels, len(names))
        info[client] = {"path": directory, "desc": desc, "names": names, "counts": counts,
                        "train_total": int(labels.size)}

    caps, global_min = plan_caps(info, args.mode)
    print("=" * 96)
    print("构造类内均衡派生设置：%s/%s  →  %s/%s   口径=%s  seed=%d"
          % (args.source_base_dir, args.setting, args.output_base_dir, args.setting,
             args.mode, args.seed))
    print("=" * 96)
    if args.mode == "global":
        print("全局最小类计数 = %d" % global_min)
    print("%-10s %3s  %-44s %s" % ("client", "K", "源 TRAIN 逐类计数", "裁剪后"))
    print("-" * 96)
    planned = {}
    for position, client in enumerate(clients):
        entry = info[client]
        labels = np.load(os.path.join(entry["path"], "TRAIN_labels.npy"))
        index = subsample_indices(labels, caps[client], args.seed, position)
        after = count_classes(labels[index], len(entry["names"]))
        planned[client] = {"index": index, "counts_after": after}
        print("%-10s %3d  %-44s %s  (%d → %d)"
              % (client, len(entry["names"]), entry["counts"], after,
                 entry["train_total"], int(sum(after))))
    total_before = sum(entry["train_total"] for entry in info.values())
    total_after = sum(sum(item["counts_after"]) for item in planned.values())
    print("-" * 96)
    print("TRAIN 总量：%d → %d（保留 %.1f%%）；VAL/TEST 保持不变"
          % (total_before, total_after, 100.0 * total_after / max(1, total_before)))
    normal_fault = []
    for client in clients:
        after = planned[client]["counts_after"]
        normal_fault.append((client, int(after[0]), int(sum(after) - after[0])))
    print("裁剪后 Normal:Fault 比例：%s"
          % ", ".join("%s=%d:%d" % item for item in normal_fault))

    manifest = {
        "kind": "balanced_setting_derivation",
        "source": os.path.abspath(source),
        "target": os.path.abspath(target),
        "mode": args.mode,
        "seed": int(args.seed),
        "splits_resampled": ["TRAIN"],
        "splits_copied": ["VAL", "TEST"],
        "rule": ("per_client: 每客户端每类裁到该客户端最小类计数"
                 if args.mode == "per_client" else
                 "global: 所有客户端每类统一裁到全局最小类计数"),
        "global_min": global_min,
        "clients": dict((client, {"class_names": info[client]["names"],
                                  "source_counts": info[client]["counts"],
                                  "kept_counts": planned[client]["counts_after"],
                                  "source_train_total": info[client]["train_total"],
                                  "kept_train_total": int(sum(planned[client]["counts_after"]))})
                        for client in clients),
        "train_total_before": int(total_before),
        "train_total_after": int(total_after),
    }

    if not args.write:
        print("\n[dry-run] 未写盘。确认口径后加 --write 落盘。")
        return 0

    os.makedirs(target)
    for client in clients:
        source_dir = info[client]["path"]
        target_dir = os.path.join(target, client)
        os.makedirs(target_dir)
        shutil.copy2(os.path.join(source_dir, DESC), os.path.join(target_dir, DESC))
        index = planned[client]["index"]
        for split in SPLITS:
            for kind in ("inputs", "labels", "ids"):
                name = "%s_%s.npy" % (split, kind)
                path = os.path.join(source_dir, name)
                if not os.path.isfile(path):
                    continue
                if split == "TRAIN":
                    array = np.load(path, mmap_mode="r")
                    np.save(os.path.join(target_dir, name), np.ascontiguousarray(array[index]))
                else:
                    shutil.copy2(path, os.path.join(target_dir, name))
        for split in SPLITS:
            label_path = os.path.join(target_dir, "%s_labels.npy" % split)
            if os.path.isfile(label_path):
                manifest["clients"][client]["%s_labels_sha256" % split] = sha256_file(label_path)
        print("已写出 %s" % target_dir)

    with open(os.path.join(target, "balance_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print("\n完成：%s" % os.path.abspath(target))
    print("清单：%s" % os.path.abspath(os.path.join(target, "balance_manifest.json")))
    print("提示：config 里把 dataset.base_dir 改成 %r 即可指向这个派生设置；"
          "源 %s 未被修改。" % (args.output_base_dir, args.source_base_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
