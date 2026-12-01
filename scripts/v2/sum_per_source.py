import json, os, sys
import numpy as np

GROUPS = {"CWRU": ["Client1", "Client2", "Client3", "Client4"],
          "SEU": ["Client5", "Client6"],
          "SDUST": ["Client7", "Client8", "Client9"],
          "HUST": ["Client10", "Client11", "Client12", "Client13", "Client14"]}


def per_source(path, method="ours_0shot_route"):
    data = json.load(open(path, encoding="utf-8"))
    per = data["per_client"][method]
    out = {}
    for g, cids in GROUPS.items():
        vals = {k: [] for k in ("all", "seen", "unseen")}
        for cid in cids:
            v = per.get(cid)
            if not v:
                continue
            for k in vals:
                if v.get(k) is not None:
                    vals[k].append(v[k])
        out[g] = {k: round(float(np.mean(v)), 3) for k, v in vals.items() if v}
    return out


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    files = sys.argv[2:]
    for f in files:
        p = os.path.join(root, f)
        if not os.path.exists(p):
            continue
        print("==", f, "==")
        print(per_source(p))
