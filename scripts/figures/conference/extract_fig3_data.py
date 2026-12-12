"""Extract all data needed for Figure 3 into one frozen JSON.

Fig. 3(a): alpha sensitivity (all/unseen).
Fig. 3(b): readout attribution (unseen).
"""
import glob
import json
import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
P3 = os.path.join(REPO, "_tmp", "p3_all")
OUT = os.path.join(REPO, "figures", "data", "fig3_data.json")
MASKS = ["M", "M_dev", "M3"]
SEEDS = [1, 2, 3, 4, 5, 6, 2026, 42, 2048, 3407]
METRICS = ["all", "seen", "unseen"]

ALPHA_VARIANTS = {
    "0": "proc_a0",
    "0.1": "proc_a01",
    "0.5": "proc_a05",
    "1": "proc_adpr",
    "5": "proc_a5",
    "10": "proc_a10",
}
READOUT_VARIANTS = {
    "donor_adpr": "donor_adpr",
    "procrustes_adpr": "proc_adpr",
    "fixed_donor_threshold": "proc_fixed_thr",
    "pure_prototype": "proc_pure",
}


def assert_complete(rows, name):
    if set(rows) != set(SEEDS):
        raise AssertionError("%s seeds mismatch: missing=%s extra=%s" % (
            name, sorted(set(SEEDS) - set(rows)), sorted(set(rows) - set(SEEDS))))
    for s in SEEDS:
        if set(rows[s]) != set(MASKS):
            raise AssertionError("%s mask mismatch seed=%s" % (name, s))


def mean(xs):
    return float(sum(xs) / len(xs))


def load_variant(variant):
    rows = {}
    for path in glob.glob(os.path.join(P3, variant + "_*_s*", "summary.json")):
        name = os.path.basename(os.path.dirname(path))
        m = re.match(r"%s_(M|M_dev|M3)_s(\d+)$" % re.escape(variant), name)
        if not m:
            continue
        mask, seed = m.group(1), int(m.group(2))
        with open(path, encoding="utf-8") as f:
            j = json.load(f)
        if mask in rows.setdefault(seed, {}):
            raise AssertionError("duplicate result: variant=%s seed=%s mask=%s path=%s" % (
                variant, seed, mask, path))
        rows[seed][mask] = {
            "all": j["source_macro"],
            "seen": j["source_macro_seen"],
            "unseen": j["source_macro_unseen"],
        }
    assert_complete(rows, variant)
    per_seed = {}
    for seed in SEEDS:
        if seed not in rows:
            continue
        per_seed[str(seed)] = {
            k: mean([rows[seed][m][k] for m in MASKS if m in rows[seed]])
            for k in METRICS
        }
    overall = {k: mean([v[k] for v in per_seed.values()]) for k in METRICS}
    return {"per_seed": per_seed, "mean": overall}


def main():
    alpha = {}
    for label, variant in ALPHA_VARIANTS.items():
        alpha[label] = load_variant(variant)

    readout = {}
    for label, variant in READOUT_VARIANTS.items():
        readout[label] = load_variant(variant)

    proc = readout["procrustes_adpr"]["mean"]["unseen"]
    delta = {k: (v["mean"]["unseen"] - proc) * 100.0
             for k, v in readout.items()}

    payload = {
        "figure": "fig3_alpha_readout",
        "metadata": {
            "generated": "extract_fig3_data.py",
            "metric": "source-macro F1",
            "seeds": SEEDS,
            "masks": MASKS,
            "seed_aggregation": "per-seed mean over 3 masks; overall mean over 10 seeds",
            "unit": "fraction; delta_pp in percentage points",
        },
        "panel_a_alpha": {
            "description": "Procrustes+ADPR with alpha in {0,0.1,0.5,1,5,10}",
            "alpha_values": [0.0, 0.1, 0.5, 1.0, 5.0, 10.0],
            "variants": alpha,
        },
        "panel_b_readout": {
            "description": "Readout ablation; delta vs Procrustes+ADPR",
            "variants": readout,
            "delta_vs_procrustes_pp": delta,
        },
        "notes": {
            "alpha0": "alpha=0 collapses to unstable null-space rotation.",
            "alpha_plateau": "alpha in [0.1,1.0] is a wide plateau.",
            "readout": "Fixed donor threshold and pure prototype are substantially worse than recalibrated ADPR.",
        },
        "sources": [
            "_tmp/p3_all/proc_a0_*_s*/summary.json",
            "_tmp/p3_all/proc_a01_*_s*/summary.json",
            "_tmp/p3_all/proc_a05_*_s*/summary.json",
            "_tmp/p3_all/proc_adpr_*_s*/summary.json",
            "_tmp/p3_all/proc_a5_*_s*/summary.json",
            "_tmp/p3_all/proc_a10_*_s*/summary.json",
            "_tmp/p3_all/donor_adpr_*_s*/summary.json",
            "_tmp/p3_all/proc_fixed_thr_*_s*/summary.json",
            "_tmp/p3_all/proc_pure_*_s*/summary.json",
        ],
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("saved", OUT)


if __name__ == "__main__":
    main()
