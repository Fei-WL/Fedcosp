"""扫描目录，汇总某方法所有已完成的 seed（raw + head 校准后）。"""
import glob
import json
import os
import sys

import numpy as np

GROUPS = {"CWRU": ["Client1", "Client2", "Client3", "Client4"],
          "SEU": ["Client5", "Client6"],
          "SDUST": ["Client7", "Client8", "Client9"],
          "HUST": ["Client10", "Client11", "Client12", "Client13", "Client14"]}


def source_macro(per, method):
    d = per.get(method, {})
    out = {}
    for g, cids in GROUPS.items():
        vals = {k: [] for k in ("all", "seen", "unseen")}
        for cid in cids:
            v = d.get(cid)
            if not v:
                continue
            for k in vals:
                if v.get(k) is not None:
                    vals[k].append(v[k])
        if vals["all"]:
            out[g] = {k: float(np.mean(v)) for k, v in vals.items() if v}
    if not out:
        return None
    return {k: float(np.mean([out[g][k] for g in out if k in out[g]]))
            for k in ("all", "seen", "unseen")}


def metrics(run_dir, calibrated):
    if calibrated:
        path = os.path.join(run_dir, "head_ft.json")
        if not os.path.exists(path):
            return None
        return source_macro({"m": json.load(open(path, encoding="utf-8"))["after"]}, "m")
    path = os.path.join(run_dir, "_zs.json")
    if not os.path.exists(path):
        return None
    return source_macro(json.load(open(path, encoding="utf-8"))["per_client"], "ours_0shot_route")


def main():
    root, method, mask = sys.argv[1], sys.argv[2], sys.argv[3]
    pats = sys.argv[4:]
    dirs = []
    for p in pats:
        dirs += glob.glob(os.path.join(root, p))
    dirs = sorted(set(d for d in dirs if os.path.isdir(d)))
    # 按 mask 过滤
    keep = []
    for d in dirs:
        name = os.path.basename(d)
        is_m3 = "M3" in name
        is_mdev = "Mdev" in name or "M_dev" in name
        if mask == "M" and (is_m3 or is_mdev):
            continue
        if mask == "Mdev" and not is_mdev:
            continue
        if mask == "M3" and not is_m3:
            continue
        keep.append(d)
    raw, cal, used = [], [], []
    for d in keep:
        m0, m1 = metrics(d, False), metrics(d, True)
        if m0 is None or m1 is None:
            continue
        raw.append(m0); cal.append(m1); used.append(os.path.basename(d))

    def agg(rows):
        if not rows:
            return None
        return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows])))
                for k in ("all", "seen", "unseen")}

    a0, a1 = agg(raw), agg(cal)
    print("%-8s n=%-2d seed=%s" % (method, len(used), ",".join(used)))
    if a0:
        print("  raw  all=%.4f±%.3f seen=%.4f unseen=%.4f" % (a0["all"][0], a0["all"][1], a0["seen"][0], a0["unseen"][0]))
    if a1:
        print("  cal  all=%.4f±%.3f seen=%.4f unseen=%.4f" % (a1["all"][0], a1["all"][1], a1["seen"][0], a1["unseen"][0]))


if __name__ == "__main__":
    main()
