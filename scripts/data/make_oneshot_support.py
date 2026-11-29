"""构建 one-shot 支持集（Line B）：从被协议掩掉的原始 TRAIN 行里，
为每个客户端的每个隐藏类抽取 ``shots`` 个标注样本，写到 Setting1_M1S。

关键：支持样本来自原始 Setting1 的 TRAIN（不是 TEST），因此不破坏评估、无泄漏。

产物（默认 00Base/Setting1_M1S）：
  ClientN/SUPPORT_inputs.npy / SUPPORT_labels.npy / SUPPORT_ids.npy
  ClientN/support_desc.json   # hidden classes、每类支持数、seed
  MANIFEST_SUPPORT.json       # 全量校验 + sha256

用法：
  python -m scripts.data.make_oneshot_support \
      --setting-dir .../00Base/Setting1 \
      --protocol-dir .../00Base/Setting1_M \
      --out-root .../00Base --out-name Setting1_M1S --shots 1 --seed 3407
"""

import argparse
import hashlib
import json
import os

import numpy as np


def load_desc(path):
    with open(os.path.join(path, "desc.json"), encoding="utf-8") as handle:
        return json.load(handle)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting-dir", required=True)
    ap.add_argument("--protocol-dir", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--out-name", default="Setting1_M1S")
    ap.add_argument("--shots", type=int, default=1)
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args()

    out_dir = os.path.join(args.out_root, args.out_name)
    manifest = {"protocol": "M1S_one_shot_support", "shots": args.shots,
                "seed": args.seed, "clients": {}, "checks": {}}
    for client in sorted(os.listdir(args.protocol_dir),
                         key=lambda x: int(x.replace("Client", "")) if x.startswith("Client") else 10**9):
        proto_client = os.path.join(args.protocol_dir, client)
        if not os.path.isdir(proto_client) or not client.startswith("Client"):
            continue
        desc = load_desc(proto_client)
        hidden = desc.get("hidden_class_ids") or []
        if not hidden:
            continue
        src = os.path.join(args.setting_dir, client)
        inputs = np.load(os.path.join(src, "TRAIN_inputs.npy"), mmap_mode="r")
        labels = np.load(os.path.join(src, "TRAIN_labels.npy"))
        ids = np.load(os.path.join(src, "TRAIN_ids.npy"))
        rng = np.random.default_rng(args.seed + int(client.replace("Client", "")) * 100)
        sup_idx, sup_counts = [], {}
        for c in hidden:
            pos = np.flatnonzero(labels == c)
            if pos.size < args.shots:
                raise ValueError("%s 类 %d 的原始 TRAIN 样本不足：%d" % (client, c, pos.size))
            pick = rng.choice(pos, size=args.shots, replace=False)
            sup_idx.extend(pick.tolist())
            sup_counts[str(c)] = args.shots
        sup_idx = np.sort(np.array(sup_idx, dtype=np.int64))
        dst = os.path.join(out_dir, client)
        os.makedirs(dst, exist_ok=True)
        np.save(os.path.join(dst, "SUPPORT_inputs.npy"), np.asarray(inputs[sup_idx]))
        np.save(os.path.join(dst, "SUPPORT_labels.npy"), labels[sup_idx])
        np.save(os.path.join(dst, "SUPPORT_ids.npy"), ids[sup_idx])
        with open(os.path.join(dst, "support_desc.json"), "w", encoding="utf-8") as handle:
            json.dump({"client": client, "shots": args.shots, "seed": args.seed,
                       "hidden_class_ids": hidden, "support_per_class": sup_counts,
                       "num_support": int(sup_idx.size)}, handle,
                      ensure_ascii=False, indent=2)
        manifest["clients"][client] = {
            "hidden": hidden, "shots": args.shots, "num_support": int(sup_idx.size),
            "support_labels": sorted(set(int(v) for v in labels[sup_idx]))}
        print("%-9s hidden=%-30s support=%d" % (client, str(hidden), sup_idx.size))

    # 校验
    ok_counts, ok_hidden = True, True
    for client, info in manifest["clients"].items():
        if info["num_support"] != info["shots"] * len(info["hidden"]):
            ok_counts = False
        if set(info["support_labels"]) != set(info["hidden"]):
            ok_hidden = False
    manifest["checks"] = {"count_ok": ok_counts, "hidden_covered": ok_hidden}
    payload = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2)
    manifest["manifest_sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    with open(os.path.join(out_dir, "MANIFEST_SUPPORT.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, sort_keys=True, indent=2)
    print("checks:", manifest["checks"])
    print("sha256:", manifest["manifest_sha256"][:16])
    print("->", out_dir)


if __name__ == "__main__":
    main()
