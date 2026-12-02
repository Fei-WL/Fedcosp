import glob, json, os, fnmatch
import numpy as np

GROUPS = {"CWRU": ["Client1", "Client2", "Client3", "Client4"],
          "SEU": ["Client5", "Client6"],
          "SDUST": ["Client7", "Client8", "Client9"],
          "HUST": ["Client10", "Client11", "Client12", "Client13", "Client14"]}


def src_macro(per, method):
    d = per.get(method, {})
    src = {}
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
            src[g] = {k: float(np.mean(v)) for k, v in vals.items() if v}
    if not src:
        return None
    return {k: round(float(np.mean([src[g][k] for g in src if k in src[g]])), 4)
            for k in ("all", "seen", "unseen")}


if __name__ == "__main__":
    root = os.path.dirname(os.path.abspath(__file__))
    base = os.environ.get("SUM_ROOT", ".")
    pats = os.environ.get("SUM_PATTERNS", "*_zs*.json").split(",")
    paths = (sorted(glob.glob(os.path.join(base, "*"))) + 
             sorted(glob.glob(os.path.join(base, "*", "*_zs.json"))))
    seen_paths = set()
    for path in paths:
        if path in seen_paths:
            continue
        seen_paths.add(path)
        name = os.path.basename(path)
        if not any(fnmatch.fnmatch(name, p) for p in pats):
            continue
        try:
            data = json.load(open(path, encoding="utf-8"))
        except Exception:
            continue
        per = data.get("per_client")
        if not per:
            continue
        s = src_macro(per, "ours_0shot_route")
        if s is None:
            continue
        print("%-52s all=%.4f seen=%.4f unseen=%.4f"
              % (os.path.relpath(path, base), s["all"], s["seen"], s["unseen"]))
