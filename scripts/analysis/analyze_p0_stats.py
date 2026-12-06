#!/usr/bin/env python3
"""Paired statistics for the P0 10-seed ECPT sweep.

Reads summary.json files from a directory organized as
    <summary_dir>/{donor,linear}_{M,M_dev,M3}_s<seed>/summary.json
and reports paired linear-vs-donor effects across seeds.
"""
import argparse
import json
import math
import os
import re
import statistics

import numpy as np
from scipy import stats

SEEDS = [1, 2, 3, 4, 5, 6, 2026, 42, 2048, 3407]
MASKS = ["M", "M_dev", "M3"]


def paired_stat(diffs):
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    mu = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, n - 1))
    t, p = stats.ttest_rel(d, np.zeros_like(d))
    try:
        _, pw = stats.wilcoxon(d) if np.any(d != 0) else (0.0, 1.0)
    except Exception:
        pw = 1.0
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    ps = stats.binomtest(pos, pos + neg, 0.5).pvalue if pos + neg else 1.0
    rng = np.random.default_rng(123)
    boot = [float(rng.choice(d, size=n, replace=True).mean()) for _ in range(10000)]
    blo, bhi = np.percentile(boot, [2.5, 97.5])
    return {"n": n, "mean": mu, "sd": sd,
            "ci_t": [mu - tcrit * se, mu + tcrit * se],
            "ci_boot": [float(blo), float(bhi)],
            "p": float(p), "p_wilcoxon": float(pw),
            "p_sign": float(ps), "positive": pos, "negative": neg,
            "cohen_dz": mu / sd if sd > 0 else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = {}
    for name in os.listdir(args.summaries):
        path = os.path.join(args.summaries, name, "summary.json")
        if not os.path.isfile(path):
            continue
        m = re.match(r"(donor|linear)_(M|M_dev|M3)_s(\d+)$", name)
        if not m:
            continue
        rows.setdefault(m.group(1), {}).setdefault(m.group(2), {})[int(m.group(3))] = \
            json.load(open(path, encoding="utf-8"))

    def get(tr, mask, key):
        suffix = "" if key == "all" else "_" + key
        return [float(rows[tr][mask][s]["source_macro" + suffix]) for s in SEEDS]

    def delta(mask, key):
        return [get("linear", mask, key)[i] - get("donor", mask, key)[i]
                for i in range(len(SEEDS))]

    result = {"seeds": SEEDS, "means": {}, "delta": {}, "average_delta": {}}
    for tr in ("donor", "linear"):
        result["means"][tr] = {}
        for mask in MASKS:
            result["means"][tr][mask] = {
                k: statistics.mean(get(tr, mask, k)) for k in ("all", "seen", "unseen")}
    for mask in MASKS:
        result["delta"][mask] = {k: paired_stat(delta(mask, k))
                                 for k in ("all", "seen", "unseen")}
    for key in ("all", "seen", "unseen"):
        per_seed = [statistics.mean(delta(mask, key)[i] for mask in MASKS)
                    for i in range(len(SEEDS))]
        result["average_delta"][key] = paired_stat(per_seed)

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(result, open(args.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
    print(json.dumps(result["average_delta"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
