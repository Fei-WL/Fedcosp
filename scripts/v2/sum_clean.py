import glob, json, os, sys
import numpy as np

GROUPS = {"CWRU": ["Client1", "Client2", "Client3", "Client4"],
          "SEU": ["Client5", "Client6"],
          "SDUST": ["Client7", "Client8", "Client9"],
          "HUST": ["Client10", "Client11", "Client12", "Client13", "Client14"]}


def src_macro(per_client, method):
    d = per_client.get(method, {})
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


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "outputs/v2/setting1_m_clean"
    for path in sorted(glob.glob(os.path.join(root, "*_zs*.json"))):
        try:
            data = json.load(open(path, encoding="utf-8"))
        except Exception:
            continue
        per = data.get("per_client")
        if not per:
            continue
        print("==", os.path.basename(path), "==")
        for method in ("local_head", "donor_transfer", "ours_0shot_route"):
            if method not in per:
                continue
            s = src_macro(per, method)
            if s is None:
                continue
            print("  %-18s source-macro all=%.4f seen=%.4f unseen=%.4f"
                  % (method, s["all"], s["seen"], s["unseen"]))


if __name__ == "__main__":
    main()
