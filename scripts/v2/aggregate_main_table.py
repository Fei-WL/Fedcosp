"""汇总主表：每个方法多 seed 的 source-macro（未校准 vs head 校准后）。"""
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


def metrics_for(run_dir, calibrated, method="ours_0shot_route"):
    if calibrated:
        path = os.path.join(run_dir, "head_ft.json")
        if not os.path.exists(path):
            return None
        data = json.load(open(path, encoding="utf-8"))
        per = data.get("after", {})
    else:
        path = os.path.join(run_dir, "_zs.json")
        if not os.path.exists(path):
            return None
        data = json.load(open(path, encoding="utf-8"))
        per = data.get("per_client", {})
    # 转为 source_macro 需要的结构: {method: {cid: {...}}}
    if calibrated:
        return source_macro({"m": per}, "m")
    return source_macro(per, method)


def main():
    root = sys.argv[1]
    specs = sys.argv[2:]
    print("%-12s %-28s %-28s" % ("method", "未校准 all/seen/unseen", "校准后 all/seen/unseen"))
    for spec in specs:
        name, seeds = spec.split(":", 1)
        dirs = [os.path.join(root, s) for s in seeds.split(",")]
        rows = {"raw": {"all": [], "seen": [], "unseen": []},
                "cal": {"all": [], "seen": [], "unseen": []}}
        for d in dirs:
            m0 = metrics_for(d, False)
            m1 = metrics_for(d, True)
            if m0:
                for k in rows["raw"]:
                    rows["raw"][k].append(m0[k])
            if m1:
                for k in rows["cal"]:
                    rows["cal"][k].append(m1[k])
        def fmt(rows):
            if not rows["all"]:
                return "n/a"
            return "%.4f/%.4f/%.4f (±%.3f)" % (
                np.mean(rows["all"]), np.mean(rows["seen"]), np.mean(rows["unseen"]),
                np.std(rows["all"]))
        print("%-12s %-28s %-28s" % (name, fmt(rows["raw"]), fmt(rows["cal"])))


if __name__ == "__main__":
    main()
