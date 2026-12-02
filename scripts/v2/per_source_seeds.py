import glob, json, os, sys, fnmatch
import numpy as np

GROUPS = {"CWRU": ["Client1", "Client2", "Client3", "Client4"],
          "SEU": ["Client5", "Client6"],
          "SDUST": ["Client7", "Client8", "Client9"],
          "HUST": ["Client10", "Client11", "Client12", "Client13", "Client14"]}

root = sys.argv[1]
patterns = sys.argv[2].split(",")
method = sys.argv[3] if len(sys.argv) > 3 else "ours_0shot_route"

files = []
for p in patterns:
    files += glob.glob(os.path.join(root, p))
files = sorted(set(files))

per_source_runs = {}
for path in files:
    data = json.load(open(path, encoding="utf-8"))
    per = data.get("per_client", {}).get(method, {})
    src = {}
    for g, cids in GROUPS.items():
        vals = {k: [] for k in ("all", "seen", "unseen")}
        for cid in cids:
            v = per.get(cid)
            if not v:
                continue
            for k in vals:
                if v.get(k) is not None:
                    vals[k].append(v[k])
        src[g] = {k: float(np.mean(v)) for k, v in vals.items() if v}
    per_source_runs[os.path.relpath(path, root)] = src

print("files:", len(per_source_runs))
for g in GROUPS:
    vals = {k: [run[g][k] for run in per_source_runs.values() if g in run and k in run[g]]
            for k in ("all", "seen", "unseen")}
    print("%-6s all=%.4f±%.4f seen=%.4f±%.4f unseen=%.4f±%.4f"
          % (g,
             float(np.mean(vals["all"])), float(np.std(vals["all"])),
             float(np.mean(vals["seen"])), float(np.std(vals["seen"])),
             float(np.mean(vals["unseen"])), float(np.std(vals["unseen"]))))
overall = {k: [run[g][k] for run in per_source_runs.values() for g in GROUPS
               if g in run and k in run[g]] for k in ("all", "seen", "unseen")}
print("macro  all=%.4f seen=%.4f unseen=%.4f"
      % (float(np.mean(overall["all"])), float(np.mean(overall["seen"])),
         float(np.mean(overall["unseen"]))))
