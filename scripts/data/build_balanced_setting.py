"""构造"理想情况"的派生数据 setting：类内均衡 + 客户端间均衡（只读源数据）。

为什么需要它
------------
``00Base/Setting1`` 与 ``00Base/Setting2`` 都不是类内均衡的：Setting2 里 SEU 四个客户端恰好
每类 559，而 CWRU 的 8 个客户端 max/min 达 1.67–3.49（``Client1 = 276/548/548/962``），
PU 为 2.0。做机制实验时先用"理想数据"（每客户端每类等量、各客户端总量也相等）把方法本身
看清楚，再回到不均衡分布上检验迁移。

三种口径
--------
* ``symmetric``（默认，推荐）：**类内均衡 + 客户端间均衡**。
  每个 split 独立求
      N = 不超过 min_i( K_i × min_k c_{i,k} ) 的、lcm(K_i) 的最大倍数，
  然后每个客户端每类取 N/K_i 条。于是同一 split 内每个客户端总量都是 N，
  每类样本数也相同（K=4 的客户端每类 N/4，K=5 的客户端每类 N/5）。
  $K_i$ 不同时"总量相等"与"每类相等"无法同时满足（$K=4$ 与 $K=5$ 的 lcm 才可行），
  这个口径取的是"总量相等、类内均衡"，每类具体条数随 $K_i$ 略不同。
* ``per_client``：每客户端每类裁到该客户端自己的最小类计数（类内均衡，客户端总量不齐）。
* ``global``：所有客户端所有类统一裁到全局最小（最严格的数据损失）。

只读约束（写死在代码里）：源目录以 ``mmap_mode="r"`` 打开；输出必须落在新的 base_dir；
目标目录已存在时默认拒绝；固定 seed；落盘 ``balance_manifest.json`` 与 ``balance_report.txt``
（逐客户端逐类前后计数、seed、输出 SHA-256）。

用法::

    # 先看统计（默认 dry-run）
    python scripts/data/build_balanced_setting.py --root E:/Code/RotateBearing --setting Setting2

    # 确认后落盘（VAL/TEST 也一起均衡）
    python scripts/data/build_balanced_setting.py --root E:/Code/RotateBearing \
        --setting Setting2 --output-base-dir 01Balanced --write

    # 只均衡 TRAIN，VAL/TEST 保持自然分布（后续做"真实分布"对照时用）
    python scripts/data/build_balanced_setting.py ... --splits train --write
"""

import argparse
import hashlib
import json
import math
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


def _lcm(values):
    multiple = 1
    for value in values:
        multiple = multiple * int(value) // math.gcd(multiple, int(value))
    return multiple


def plan_symmetric(per_client_counts):
    """``per_client_counts``: {client: [类计数]} → (N, caps{client: [cap]*K})。"""
    client_ids = list(per_client_counts)
    bound = min(len(per_client_counts[c]) * min(per_client_counts[c]) for c in client_ids)
    step = _lcm([len(per_client_counts[c]) for c in client_ids])
    if bound < step:
        raise ValueError("可行上界 %d 小于 lcm(K)=%d，无法同时做类内与客户端间均衡"
                         "（考虑减少客户端或改用 per_client 口径）" % (bound, step))
    total = (bound // step) * step
    caps = dict((c, [total // len(per_client_counts[c])] * len(per_client_counts[c]))
                for c in client_ids)
    return int(total), caps


def plan_per_client(per_client_counts):
    return dict((c, [min(counts)] * len(counts)) for c, counts in per_client_counts.items())


def plan_global(per_client_counts):
    global_min = min(min(counts) for counts in per_client_counts.values())
    return dict((c, [global_min] * len(counts)) for c, counts in per_client_counts.items())


def subsample_indices(labels, caps, seed):
    """每类按 cap 抽样，返回**排序后**的索引（保持时间顺序）。"""
    generator = np.random.default_rng(int(seed))
    chosen = []
    for label, cap in enumerate(caps):
        index = np.nonzero(labels == label)[0]
        if index.size > cap:
            index = np.sort(generator.choice(index, size=cap, replace=False))
        chosen.append(index)
    return np.sort(np.concatenate(chosen)).astype(np.int64)


def main(argv=None):
    parser = argparse.ArgumentParser(description="构造类内+客户端间均衡的派生 setting（只读源数据）")
    parser.add_argument("--root", required=True, help="数据集根，例如 E:/Code/RotateBearing")
    parser.add_argument("--source-base-dir", default="00Base")
    parser.add_argument("--setting", default="Setting2")
    parser.add_argument("--mode", choices=("symmetric", "per_client", "global"), default="symmetric")
    parser.add_argument("--splits", choices=("all", "train"), default="all",
                        help="all=三个 split 都均衡（理想情况）；train=只均衡 TRAIN，VAL/TEST 原样复制")
    parser.add_argument("--output-base-dir", default="01Balanced")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--write", action="store_true", help="真正落盘；默认只打印统计")
    args = parser.parse_args(argv)

    source = os.path.join(args.root, args.source_base_dir, args.setting)
    if not os.path.isdir(source):
        raise SystemExit("源 setting 不存在：%s" % source)
    target = os.path.join(args.root, args.output_base_dir, args.setting)
    if os.path.abspath(target) == os.path.abspath(source):
        raise SystemExit("拒绝写入源目录：%s" % target)
    if args.write and os.path.exists(target):
        raise SystemExit("目标已存在，拒绝覆盖：%s（先删除或换 --output-base-dir）" % target)

    clients = client_dirs(source)
    meta = {}
    for client in clients:
        directory = os.path.join(source, client)
        with open(os.path.join(directory, DESC), encoding="utf-8") as handle:
            desc = json.load(handle)
        meta[client] = {"path": directory, "desc": desc,
                        "names": desc.get("class_names") or []}

    balanced_splits = SPLITS if args.splits == "all" else ("TRAIN",)
    report_lines = ["=" * 100,
                    "派生设置：%s/%s → %s/%s   口径=%s  splits=%s  seed=%d"
                    % (args.source_base_dir, args.setting, args.output_base_dir,
                       args.setting, args.mode, args.splits, args.seed),
                    "=" * 100]
    manifest = {"kind": "balanced_setting_derivation",
                "source": os.path.abspath(source), "target": os.path.abspath(target),
                "mode": args.mode, "splits_balanced": list(balanced_splits),
                "splits_copied": [s for s in SPLITS if s not in balanced_splits],
                "seed": int(args.seed), "per_split": {}}
    plans = {}

    for split in SPLITS:
        per_client_counts = {}
        labels_cache = {}
        for client in clients:
            path = os.path.join(meta[client]["path"], "%s_labels.npy" % split)
            labels = np.load(path)
            labels_cache[client] = labels
            per_client_counts[client] = count_classes(labels, len(meta[client]["names"]))

        if split not in balanced_splits:
            plans[split] = None
            report_lines.append("\n[%s] 原样复制（不均衡） 总量=%d"
                                % (split, sum(sum(v) for v in per_client_counts.values())))
            continue

        if args.mode == "symmetric":
            total, caps = plan_symmetric(per_client_counts)
        elif args.mode == "per_client":
            total, caps = None, plan_per_client(per_client_counts)
        else:
            total, caps = None, plan_global(per_client_counts)

        report_lines.append("\n[%s] 口径=%s%s" % (
            split, args.mode, "" if total is None else "  对称总量 N=%d/客户端" % total))
        report_lines.append("%-10s %3s  %-46s %s" % ("client", "K", "源逐类计数", "裁剪后"))
        report_lines.append("-" * 100)
        split_plan = {}
        for client in clients:
            labels = labels_cache[client]
            index = subsample_indices(labels, caps[client], args.seed)
            after = count_classes(labels[index], len(meta[client]["names"]))
            split_plan[client] = {"index": index, "counts_after": after}
            report_lines.append("%-10s %3d  %-46s %s  (%d → %d)"
                                % (client, len(meta[client]["names"]),
                                   per_client_counts[client], after,
                                   int(labels.size), int(after and sum(after))))
        before_total = sum(int(v.size) for v in labels_cache.values())
        after_total = sum(sum(item["counts_after"]) for item in split_plan.values())
        report_lines.append("-" * 100)
        report_lines.append("总量：%d → %d（保留 %.1f%%）"
                            % (before_total, after_total,
                               100.0 * after_total / max(1, before_total)))
        normal_fault = ["%s=%d:%d" % (client,
                                      split_plan[client]["counts_after"][0],
                                      sum(split_plan[client]["counts_after"])
                                      - split_plan[client]["counts_after"][0])
                        for client in clients]
        report_lines.append("Normal:Fault（合并后）：%s" % ", ".join(normal_fault))
        plans[split] = split_plan
        manifest["per_split"][split] = {
            "mode": args.mode, "symmetric_total": total,
            "caps": dict((c, caps[c]) for c in clients),
            "before_total": before_total, "after_total": after_total,
            "clients": dict((c, {"class_names": meta[c]["names"],
                                 "source_counts": per_client_counts[c],
                                 "kept_counts": split_plan[c]["counts_after"]})
                            for c in clients),
        }

    text = "\n".join(report_lines)
    print(text)

    if not args.write:
        print("\n[dry-run] 未写盘。确认口径后加 --write 落盘。")
        return 0

    os.makedirs(target)
    with open(os.path.join(target, "balance_report.txt"), "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    for client in clients:
        source_dir = meta[client]["path"]
        target_dir = os.path.join(target, client)
        os.makedirs(target_dir)
        shutil.copy2(os.path.join(source_dir, DESC), os.path.join(target_dir, DESC))
        for split in SPLITS:
            for kind in ("inputs", "labels", "ids"):
                name = "%s_%s.npy" % (split, kind)
                path = os.path.join(source_dir, name)
                if not os.path.isfile(path):
                    continue
                if plans[split] is None:
                    shutil.copy2(path, os.path.join(target_dir, name))
                else:
                    array = np.load(path, mmap_mode="r")
                    np.save(os.path.join(target_dir, name),
                            np.ascontiguousarray(array[plans[split][client]["index"]]))
        for split in SPLITS:
            label_path = os.path.join(target_dir, "%s_labels.npy" % split)
            if os.path.isfile(label_path):
                manifest["per_split"].setdefault(split, {}).setdefault("sha256", {})[client] = \
                    sha256_file(label_path)
    with open(os.path.join(target, "balance_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print("\n完成：%s" % os.path.abspath(target))
    print("清单：%s（逐客户端逐类计数、caps、seed、SHA-256）"
          % os.path.abspath(os.path.join(target, "balance_manifest.json")))
    print("提示：配置里把 dataset.base_dir 改成 %r 即可指向；源 %s 未被修改。"
          % (args.output_base_dir, args.source_base_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
