"""按来源对比：从 head_ft.json 的 after 指标计算 per-source 均值±std（跨 seed）。"""
import json
import os
import sys

GROUPS = {"CWRU": ["Client1", "Client2", "Client3", "Client4"],
          "SEU": ["Client5", "Client6"],
          "SDUST": ["Client7", "Client8", "Client9"],
          "HUST": ["Client10", "Client11", "Client12", "Client13", "Client14"]}


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def std(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def main():
    root = sys.argv[1]
    for spec in sys.argv[2:]:
        name, dirs = spec.split(":", 1)
        dirs = dirs.split(",")
        src = {g: {"all": [], "seen": [], "unseen": []} for g in GROUPS}
        used = 0
        for d in dirs:
            p = os.path.join(root, d, "head_ft.json")
            if not os.path.exists(p):
                continue
            dat = json.load(open(p, encoding="utf-8"))["after"]
            used += 1
            for g, cids in GROUPS.items():
                vals = {k: [] for k in ("all", "seen", "unseen")}
                for cid in cids:
                    v = dat.get(cid)
                    if not v:
                        continue
                    for k in vals:
                        if v.get(k) is not None:
                            vals[k].append(v[k])
                for k in vals:
                    if vals[k]:
                        src[g][k].append(mean(vals[k]))
        print("== %s (n=%d) ==" % (name, used))
        for g in GROUPS:
            line = "  %-6s" % g
            for k in ("all", "seen", "unseen"):
                xs = src[g][k]
                line += " %s=%.3f±%.3f" % (k, mean(xs), std(xs))
            print(line)


if __name__ == "__main__":
    main()
