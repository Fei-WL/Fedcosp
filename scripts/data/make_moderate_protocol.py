"""P3-0：从 Setting1 生成中等难度缺类协议（Setting1_M）+ 审计 manifest。

设计（与 2026-11-29 综合意见一致）：
  - 每组按 class_names 识别；Normal（类 0）恒可见；
  - 缺类率 20%–30%：CWRU 1/4、SEU 1/5、SDUST 3/10、HUST 2/9；
  - donor 约束：每组 `n_donor(g,c) >= d_min`，d_min 默认 2；SEU 只有 2 客户端，
    d_min=1（single-donor stress case，单独报告）；
  - 同一类最多被 `N - d_min` 个客户端隐藏，否则剩余 donor 不足；
  - 所有方法/seed 共用同一 mask（写入 MANIFEST.json 冻结）。

产物：
  Setting1_M/          TRAIN/VAL 只保留可见类，TEST 全 K 类
  MANIFEST.json        每客户端 seen/hidden、每类 donor 列表/数量、缺类率、
                       每类 TRAIN/VAL/TEST 计数、覆盖检查、配置与哈希

用法：
  python -m scripts.data.make_moderate_protocol \
      --setting-dir /home/fwl/Project/dataset/RotateBearing/00Base/Setting1 \
      --out-root    /home/fwl/Project/dataset/RotateBearing/00Base \
      --out-name Setting1_M --seed 3407
"""

import argparse
import hashlib
import json
import os
import shutil

import numpy as np

SPLITS = ("TRAIN", "VAL", "TEST")

# 每组配置：隐藏数 h（每客户端）、donor 下限 d_min
GROUP_CONFIG = {
    3: {"name": "HUST_gearbox", "h": 1, "d_min": 2, "n_complete": 2},
    4: {"name": "CWRU", "h": 1, "d_min": 2},
    5: {"name": "SEU", "h": 1, "d_min": 1},
    7: {"name": "SDUST_gearbox", "h": 2, "d_min": 2},
    9: {"name": "HUST", "h": 2, "d_min": 2},
    10: {"name": "SDUST", "h": 3, "d_min": 2},
    13: {"name": "PHM_gearbox", "h": 3, "d_min": 2},
}


def load_desc(client_dir):
    with open(os.path.join(client_dir, "desc.json"), encoding="utf-8") as handle:
        return json.load(handle)


def group_clients(setting_dir):
    groups = {}
    for name in sorted(os.listdir(setting_dir),
                       key=lambda x: int(x.replace("Client", "")) if x.startswith("Client") else 10**9):
        path = os.path.join(setting_dir, name)
        if not os.path.isdir(path) or not name.startswith("Client"):
            continue
        desc = load_desc(path)
        groups.setdefault(tuple(desc["class_names"]), []).append(name)
    return groups


def design_hidden(clients, num_classes, h, d_min, seed=3407, n_complete=0):
    """生成每客户端的隐藏类集合，满足 donor 约束。

    ``n_complete`` 个 client 保持全类可见，作为完整 donor；其余 client
    各隐藏 h 个不同故障类。
    """
    n = len(clients)
    n_complete = int(n_complete)
    if n_complete < 0 or n_complete >= n:
        raise ValueError("n_complete=%d 非法（clients=%d）" % (n_complete, n))
    complete = list(clients[:n_complete])
    eligible = list(clients[n_complete:])
    fault_ids = list(range(1, num_classes))
    max_hiders = n - d_min
    if max_hiders < 1:
        raise ValueError("客户端太少，无法满足 d_min=%d" % d_min)
    total = len(eligible) * h
    if total > max_hiders * len(fault_ids):
        raise ValueError("隐藏实例 %d 超过容量 %d（h 太大或 d_min 太高）"
                         % (total, max_hiders * len(fault_ids)))
    if h > len(fault_ids):
        raise ValueError("h=%d 超过故障类数 %d" % (h, len(fault_ids)))
    # 每类隐藏次数尽量均匀，且不超过 max_hiders
    counts = {c: 0 for c in fault_ids}
    for _ in range(total):
        candidates = [c for c in fault_ids if counts[c] < max_hiders]
        c = min(candidates, key=lambda x: (counts[x], x))
        counts[c] += 1
    # 只给非 complete client 分配；complete client 保持空集
    rng = np.random.default_rng(seed)
    slots = []
    for c in fault_ids:
        slots.extend([c] * counts[c])
    for _attempt in range(2000):
        rng.shuffle(slots)
        assign = {client: [] for client in clients}
        ok = True
        for c in slots:
            options = [client for client in eligible
                       if c not in assign[client] and len(assign[client]) < h]
            if not options:
                ok = False
                break
            options.sort(key=lambda client: (len(assign[client]), client))
            assign[options[0]].append(c)
        if (ok
                and all(len(assign[client]) == h for client in eligible)
                and all(len(assign[client]) == 0 for client in complete)):
            return {client: set(assign[client]) for client in clients}
    raise RuntimeError("隐藏集分配失败，请调整 h/d_min")


def write_client(src_dir, dst_dir, keep_mask, desc_extra):
    os.makedirs(dst_dir, exist_ok=True)
    desc = load_desc(src_dir)
    for split in SPLITS:
        inputs = np.load(os.path.join(src_dir, "%s_inputs.npy" % split), mmap_mode="r")
        labels = np.load(os.path.join(src_dir, "%s_labels.npy" % split))
        ids = np.load(os.path.join(src_dir, "%s_ids.npy" % split))
        if split in keep_mask:
            idx = keep_mask[split]
            np.save(os.path.join(dst_dir, "%s_inputs.npy" % split), np.asarray(inputs[idx]))
            np.save(os.path.join(dst_dir, "%s_labels.npy" % split), labels[idx])
            np.save(os.path.join(dst_dir, "%s_ids.npy" % split), ids[idx])
        else:
            shutil.copy2(os.path.join(src_dir, "%s_inputs.npy" % split),
                         os.path.join(dst_dir, "%s_inputs.npy" % split))
            np.save(os.path.join(dst_dir, "%s_labels.npy" % split), labels)
            np.save(os.path.join(dst_dir, "%s_ids.npy" % split), ids)
    desc.update(desc_extra)
    with open(os.path.join(dst_dir, "desc.json"), "w", encoding="utf-8") as handle:
        json.dump(desc, handle, indent=4, ensure_ascii=False)


def split_counts(client_dir):
    out = {}
    for split in SPLITS:
        labels = np.load(os.path.join(client_dir, "%s_labels.npy" % split))
        uniq, cnt = np.unique(labels, return_counts=True)
        out[split] = {"total": int(labels.size),
                      "per_class": {str(int(c)): int(n) for c, n in zip(uniq, cnt)}}
    return out


def main():
    parser = argparse.ArgumentParser(description="生成中等难度缺类协议 Setting1_M + manifest")
    parser.add_argument("--setting-dir", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--out-name", default="Setting1_M")
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    out_dir = os.path.join(args.out_root, args.out_name)
    groups = group_clients(args.setting_dir)
    manifest = {"protocol": "M_moderate_missing", "seed": args.seed,
                "out_dir": out_dir, "group_config": {}, "groups": {},
                "checks": {}}
    hidden_by_group = {}
    for class_names, clients in groups.items():
        k = len(class_names)
        cfg = GROUP_CONFIG.get(k)
        if cfg is None:
            raise ValueError("未知类别数 %d（类名 %s）" % (k, class_names))
        n_complete = int(cfg.get("n_complete", 0))
        hidden = design_hidden(clients, k, cfg["h"], cfg["d_min"],
                               seed=args.seed, n_complete=n_complete)
        hidden_by_group[tuple(clients)] = hidden
        g = {"name": cfg["name"], "num_classes": k, "h": cfg["h"],
             "d_min": cfg["d_min"], "n_complete": n_complete,
             "clients": {}, "per_class": {}}
        # donor 列表（用全类数据集，隐藏后仍可见的其它客户端）
        hider_count = {c: 0 for c in range(1, k)}
        for client in clients:
            for c in hidden[client]:
                hider_count[c] += 1
        for c in range(1, k):
            visible_in = [client for client in clients if c not in hidden[client]]
            hidden_by = [client for client in clients if c in hidden[client]]
            g["per_class"][str(c)] = {
                "name": class_names[c],
                "hidden_by": hidden_by,
                "visible_in": visible_in,
                "hider_count": len(hidden_by),
                "donor_count_for_hiders": (len(clients) - len(hidden_by))
                if hidden_by else None,
            }
        # 逐客户端写数据 + donor
        for client in clients:
            hidden_c = sorted(hidden[client])
            visible = [c for c in range(k) if c not in hidden_c]
            src = os.path.join(args.setting_dir, client)
            mask = {}
            for split in ("TRAIN", "VAL"):
                labels = np.load(os.path.join(src, "%s_labels.npy" % split))
                mask[split] = np.flatnonzero(np.isin(labels, visible))
            dst = os.path.join(out_dir, client)
            write_client(src, dst, mask, {
                "protocol": "M_moderate_missing",
                "mask_id": "%s_seed%d" % (args.out_name, args.seed),
                "seen_class_ids": visible,
                "hidden_class_ids": hidden_c,
                "group": cfg["name"],
            })
            donors = {}
            for c in hidden_c:
                donors[str(c)] = [p for p in clients if p != client and c not in hidden[p]]
            g["clients"][client] = {
                "hidden": hidden_c, "seen": visible, "donors": donors,
                "hidden_names": [class_names[c] for c in hidden_c],
            }
        # 缺类率
        missing_instances = sum(len(hidden[client]) for client in clients)
        g["missing_rate_slots"] = round(missing_instances / float(len(clients) * (k - 1)), 4)
        g["missing_rate_classes"] = round(missing_instances / float(len(clients) * k), 4)
        g["missing_rate_note"] = ("missing_rate_slots 按故障类槽位计；"
                                  "missing_rate_classes 按全部类（含 Normal）计")
        manifest["groups"][cfg["name"]] = g
        manifest["group_config"][cfg["name"]] = {"num_clients": len(clients),
                                                 "h": cfg["h"], "d_min": cfg["d_min"]}

    # 审计：donor 覆盖、Normal 可见、TEST 全类、TRAIN/VAL 非空
    checks = {"donor_ok": True, "normal_ok": True, "test_ok": True,
              "train_ok": True, "val_ok": True, "details": []}
    split_manifest = {}
    for name, g in manifest["groups"].items():
        d_min = g["d_min"]
        for client, info in g["clients"].items():
            client_dir = os.path.join(out_dir, client)
            counts = split_counts(client_dir)
            split_manifest[client] = counts
            hidden = info["hidden"]
            seen = info["seen"]
            # donor 检查
            for c in hidden:
                cnt = len([p for p in g["clients"]
                           if p != client and c not in g["clients"][p]["hidden"]])
                if cnt < d_min:
                    checks["donor_ok"] = False
                    checks["details"].append("%s %s donor=%d < %d" % (client, c, cnt, d_min))
            # Normal 可见
            if 0 not in seen:
                checks["normal_ok"] = False
                checks["details"].append("%s 缺 Normal" % client)
            # TEST 全类都有样本
            test_classes = set(int(k) for k in counts["TEST"]["per_class"])
            if not set(range(g["num_classes"])).issubset(test_classes):
                checks["test_ok"] = False
                checks["details"].append("%s TEST 缺类" % client)
            # TRAIN/VAL 至少含可见类
            for split in ("TRAIN", "VAL"):
                present = set(int(k) for k in counts[split]["per_class"])
                if not set(seen).issubset(present):
                    checks["train_ok" if split == "TRAIN" else "val_ok"] = False
                    checks["details"].append("%s %s 缺可见类" % (client, split))
    manifest["checks"] = checks
    manifest["splits"] = split_manifest
    payload = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2)
    manifest["manifest_sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    with open(os.path.join(out_dir, "MANIFEST.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, sort_keys=True, indent=2)

    # 打印摘要
    print("=== 中等协议 manifest ===")
    for name, g in manifest["groups"].items():
        print("%-6s clients=%d h=%d d_min=%d missing_slots=%.1f%% missing_classes=%.1f%%"
              % (name, manifest["group_config"][name]["num_clients"], g["h"],
                 g["d_min"], g["missing_rate_slots"] * 100,
                 g["missing_rate_classes"] * 100))
        for client, info in g["clients"].items():
            donor_n = {str(c): len(info["donors"][str(c)]) for c in info["hidden"]}
            print("  %-9s hidden=%-22s donors=%s"
                  % (client, str([info["hidden_names"][i] for i in range(len(info["hidden"]))]),
                     donor_n))
    print("checks:", {k: v for k, v in checks.items() if k != "details"})
    if checks["details"]:
        print("details:", checks["details"][:10])
    print("manifest_sha256:", manifest["manifest_sha256"][:16])
    print("->", out_dir)


if __name__ == "__main__":
    main()
