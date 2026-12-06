"""打印每个 seed 的指定来源 group 指标（head 校准后）。用法：root group spec..."""
import json
import os
import sys

GROUPS = {"CWRU": ["Client1", "Client2", "Client3", "Client4"],
          "SEU": ["Client5", "Client6"],
          "SDUST": ["Client7", "Client8", "Client9"],
          "HUST": ["Client10", "Client11", "Client12", "Client13", "Client14"]}


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


root, group = sys.argv[1], sys.argv[2]
cids = GROUPS[group]
for spec in sys.argv[3:]:
    name, d = spec.split(":", 1)
    p = os.path.join(root, d, "head_ft.json")
    if not os.path.exists(p):
        print(name, "MISSING")
        continue
    dat = json.load(open(p, encoding="utf-8"))["after"]
    vals = {k: [] for k in ("all", "seen", "unseen")}
    for cid in cids:
        v = dat.get(cid)
        if not v:
            continue
        for k in vals:
            if v.get(k) is not None:
                vals[k].append(v[k])
    print("%-8s all=%.3f seen=%.3f unseen=%.3f" % (name, mean(vals["all"]), mean(vals["seen"]), mean(vals["unseen"])))
