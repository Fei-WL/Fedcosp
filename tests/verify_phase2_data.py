#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""第二阶段（联邦数据读取）验收脚本。

检查 IMPLEMENTATION_PLAN.md §4「第二步：增加联邦数据读取」的接口与约定：

  1. 每个客户端都能建出独立的 TRAIN / VAL / TEST DataLoader，返回结构为
     ``{client_id: {"train": ..., "val": ..., "test": ...}}``；
  2. ``__getitem__`` 契约：``x[L, C] float32``、``local_y[1] int64``、``semantic_y[1] int64``；
     ``federated_collate`` 输出 ``x[B,L,C]``、``local_y[B,1]``、``semantic_y[B,1]``、``padding_mask[B,L]``；
  3. 共享语义标签与本地标签一致：``semantic_y == (local_y != normal_local_index)``；
  4. TRAIN 可 shuffle，VAL / TEST 固定顺序（连续两次遍历顺序一致）；
  5. 样本数与 DATASET_AUDIT_ROTATEBEARING.md 记录的数字一致；
  6. 整个读取过程不修改数据目录（前后比对文件大小与 mtime）。

本脚本只读数据、不训练、不产生实验结果。

用法::

    python tests/verify_phase2_data.py --config configs/fedcosp/rotatebearing_setting2.json
    python tests/verify_phase2_data.py --config configs/fedcosp/rotatebearing_setting2.json \\
        --root E:/Code/RotateBearing --setting Setting2
    python tests/verify_phase2_data.py --config ... --max-batches 2      # 快速冒烟
"""

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data_provider.dataset_audit import EXPECTED_SETTINGS, audit_setting  # noqa: E402
from data_provider.federated_data import (  # noqa: E402
    build_client_loaders,
    list_clients,
    load_config,
    resolve_setting_dir,
)

SPLITS = ("train", "val", "test")


def snapshot_tree(directory):
    """记录目录下所有文件的 (大小, mtime_ns)，用于证明读取过程没有写数据。"""
    snapshot = {}
    for base, _dirs, names in os.walk(directory):
        for name in names:
            path = os.path.join(base, name)
            info = os.stat(path)
            snapshot[path] = (info.st_size, info.st_mtime_ns)
    return snapshot


def check_batch(batch, split, client_id, normal_index, errors):
    """校验一个 batch 的形状、dtype 与语义一致性。返回 (样本数, 本地标签计数, 语义计数)。"""
    if not isinstance(batch, (tuple, list)) or len(batch) != 4:
        errors.append("%s/%s: collate 返回值不是 4 元组" % (client_id, split))
        return 0, {}, {}
    x, local_y, semantic_y, padding_mask = batch
    if x.dim() != 3 or x.dtype != torch.float32:
        errors.append("%s/%s: x 应为 [B,L,C] float32，实际 %s %s"
                      % (client_id, split, tuple(x.shape), x.dtype))
    if local_y.dim() != 2 or local_y.shape[1] != 1 or local_y.dtype != torch.int64:
        errors.append("%s/%s: local_y 应为 [B,1] int64，实际 %s %s"
                      % (client_id, split, tuple(local_y.shape), local_y.dtype))
    if semantic_y.shape != local_y.shape or semantic_y.dtype != torch.int64:
        errors.append("%s/%s: semantic_y 应为 %s int64，实际 %s %s"
                      % (client_id, split, tuple(local_y.shape), tuple(semantic_y.shape),
                         semantic_y.dtype))
    if padding_mask.shape != (x.shape[0], x.shape[1]):
        errors.append("%s/%s: padding_mask 应为 [B,L]=%s，实际 %s"
                      % (client_id, split, (x.shape[0], x.shape[1]), tuple(padding_mask.shape)))
    elif not bool(padding_mask.all()):
        errors.append("%s/%s: 定长窗口的 padding_mask 应全为 True" % (client_id, split))

    expected_semantic = (local_y != normal_index).to(torch.int64)
    if not torch.equal(semantic_y, expected_semantic):
        bad = int((semantic_y != expected_semantic).sum().item())
        errors.append("%s/%s: semantic_y 与本地标签不一致，%d 个样本不同"
                      % (client_id, split, bad))
    if padding_mask.dtype != torch.bool:
        errors.append("%s/%s: padding_mask 应为 bool，实际 %s" % (client_id, split, padding_mask.dtype))

    values, counts = torch.unique(local_y, return_counts=True)
    local_counts = dict((int(v), int(c)) for v, c in zip(values.tolist(), counts.tolist()))
    normal = int((local_y == normal_index).sum().item())
    return int(local_y.shape[0]), local_counts, {"normal": normal, "fault": int(local_y.shape[0]) - normal}


def iterate(loader, split, client_id, normal_index, errors, max_batches=0):
    """完整遍历一个 loader，做形状与语义校验并汇总标签计数。"""
    samples = 0
    local_counts = {}
    semantic_counts = {"normal": 0, "fault": 0}
    order = []
    for index, batch in enumerate(loader):
        if max_batches and index >= max_batches:
            break
        count, per_local, per_semantic = check_batch(batch, split, client_id, normal_index, errors)
        samples += count
        for key, value in per_local.items():
            local_counts[key] = local_counts.get(key, 0) + value
        semantic_counts["normal"] += per_semantic["normal"]
        semantic_counts["fault"] += per_semantic["fault"]
        order.append(batch[1].clone())
    return {"samples": samples, "local_counts": local_counts,
            "semantic_counts": semantic_counts, "order": order}


def main():
    parser = argparse.ArgumentParser(description="FedCoSP 第二阶段联邦数据读取验收")
    parser.add_argument("--config", default=os.path.join(ROOT, "configs", "fedcosp",
                                                         "rotatebearing_setting2.json"))
    parser.add_argument("--root", default=None)
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--setting", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=0, help="每个 split 最多遍历的 batch 数，0 表示全部")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.batch_size:
        cfg.setdefault("dataloader", {})["batch_size"] = args.batch_size

    setting_dir = resolve_setting_dir(cfg, root=args.root, base_dir=args.base_dir,
                                      setting=args.setting)
    setting = os.path.basename(setting_dir)
    normal_index = int(cfg.get("task", {}).get("normal_local_index", 0))
    batch_size = int(cfg.get("dataloader", {}).get("batch_size", 64))

    print("=" * 72)
    print("第二阶段联邦数据读取验收")
    print("=" * 72)
    print("config      :", args.config)
    print("setting dir :", setting_dir)
    print("setting     :", setting)
    print("batch size  :", batch_size)
    print("normal index:", normal_index)
    print("max batches :", args.max_batches or "全部")

    errors = []
    before = snapshot_tree(setting_dir)

    # ---- 1. 只读审计 ----
    print("\n" + "-" * 72)
    print("1. 只读审计 audit_setting()")
    audit = audit_setting(os.path.dirname(setting_dir), setting)
    checks = audit["checks"].get("documented_totals")
    print("   errors=%d warnings=%d" % (len(audit["errors"]), len(audit["warnings"])))
    if isinstance(checks, dict):
        for key, value in checks.items():
            print("   %-16s expected=%-7s actual=%-7s %s"
                  % (key, value["expected"], value["actual"], "ok" if value["ok"] else "MISMATCH"))
            if not value["ok"]:
                errors.append("审计比对不一致：%s" % key)
    else:
        print("   %s" % checks)
    for message in audit["errors"]:
        errors.append("审计错误：%s" % message)

    # ---- 2. 构建 loaders ----
    print("\n" + "-" * 72)
    print("2. build_client_loaders()")
    started = time.time()
    loaders = build_client_loaders(cfg, root=args.root, base_dir=args.base_dir, setting=args.setting)
    print("   客户端数: %d（%s）" % (len(loaders), ", ".join(sorted(
        loaders, key=lambda n: int(n.replace("Client", ""))))))
    for client_id, per_split in loaders.items():
        if sorted(per_split) != sorted(SPLITS):
            errors.append("%s: loader 键应为 %s，实际 %s" % (client_id, sorted(SPLITS), sorted(per_split)))
    print("   构建耗时: %.2fs" % (time.time() - started))

    # ---- 3. 逐客户端遍历 ----
    print("\n" + "-" * 72)
    print("3. 逐客户端遍历 TRAIN/VAL/TEST")
    totals = dict((split, {"samples": 0, "normal": 0, "fault": 0}) for split in SPLITS)
    header = "%-9s %8s %8s %8s %8s %8s %8s" % ("client", "train", "val", "test",
                                               "normal", "fault", "fault%")
    print("   " + header)
    print("   " + "-" * len(header))
    for client_id in sorted(loaders, key=lambda n: int(n.replace("Client", ""))):
        stats = {}
        for split in SPLITS:
            stats[split] = iterate(loaders[client_id][split], split, client_id, normal_index,
                                   errors, args.max_batches)
            totals[split]["samples"] += stats[split]["samples"]
            totals[split]["normal"] += stats[split]["semantic_counts"]["normal"]
            totals[split]["fault"] += stats[split]["semantic_counts"]["fault"]

        # 数据集自身的标签计数应与遍历结果一致
        dataset = loaders[client_id]["train"].dataset
        dataset_local, dataset_semantic = dataset.label_counts()
        if not args.max_batches and dataset_local != stats["train"]["local_counts"]:
            errors.append("%s: TRAIN 遍历计数与 dataset.label_counts() 不一致" % client_id)

        train = stats["train"]
        normal = train["semantic_counts"]["normal"]
        fault = train["semantic_counts"]["fault"]
        rate = round(fault / float(normal + fault), 3) if (normal + fault) else 0.0
        print("   %-9s %8d %8d %8d %8d %8d %8s"
              % (client_id, train["samples"], stats["val"]["samples"], stats["test"]["samples"],
                 normal, fault, rate))

        # VAL / TEST 固定顺序：再遍历一次应得到完全相同的标签序列
        if not args.max_batches:
            for split in ("val", "test"):
                again = iterate(loaders[client_id][split], split, client_id, normal_index, errors)
                same = len(again["order"]) == len(stats[split]["order"]) and all(
                    torch.equal(a, b) for a, b in zip(again["order"], stats[split]["order"]))
                if not same:
                    errors.append("%s/%s: 两次遍历顺序不一致（VAL/TEST 必须固定顺序）"
                                  % (client_id, split))

    # ---- 4. 汇总比对 ----
    print("\n" + "-" * 72)
    print("4. 汇总")
    for split in SPLITS:
        print("   %-6s samples=%6d normal=%6d fault=%6d"
              % (split, totals[split]["samples"], totals[split]["normal"], totals[split]["fault"]))
    expected = EXPECTED_SETTINGS.get(setting)
    if expected and not args.max_batches:
        for split, want in expected["samples"].items():
            got = totals[split]["samples"]
            if got != want:
                errors.append("%s 的 %s 样本数 %d 与文档记录的 %d 不一致" % (setting, split, got, want))
        if "train_normal" in expected and totals["train"]["normal"] != expected["train_normal"]:
            errors.append("TRAIN normal=%d 与文档记录的 %d 不一致"
                          % (totals["train"]["normal"], expected["train_normal"]))
        if "train_fault" in expected and totals["train"]["fault"] != expected["train_fault"]:
            errors.append("TRAIN fault=%d 与文档记录的 %d 不一致"
                          % (totals["train"]["fault"], expected["train_fault"]))

    # ---- 5. 只读确认 ----
    print("\n" + "-" * 72)
    print("5. 数据目录只读确认")
    after = snapshot_tree(setting_dir)
    changed = [path for path in set(before) | set(after) if before.get(path) != after.get(path)]
    print("   文件数 %d，变化 %d" % (len(after), len(changed)))
    for path in changed[:10]:
        errors.append("数据文件被改动：%s" % path)

    print("\n" + "=" * 72)
    print("结论")
    print("=" * 72)
    if errors:
        for message in errors:
            print("  !! %s" % message)
        print("\nVERDICT: FAIL")
        return 1
    print("  所有检查通过")
    print("\nVERDICT: PASS")
    print("（工程自检，只读数据、不训练，不能作为实验结果）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
