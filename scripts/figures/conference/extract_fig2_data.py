"""Extract all data needed for Figure 2 into one frozen JSON.

Fig. 2(a): official FedSC+groupBN vs Procrustes+ADPR, all/seen/unseen.
Fig. 2(b): SmallCNN / ResNet1D / Transformer1D unseen donor -> Procrustes.

The output also keeps per-seed and per-mask values so future CI/error-bar
versions do not need to re-read scattered result directories.
"""
import glob
import json
import os
import re
import statistics
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
TMP = os.path.join(REPO, "_tmp")
OUT = os.path.join(REPO, "figures", "data", "fig2_data.json")
MASKS = ["M", "M_dev", "M3"]
SEEDS = [1, 2, 3, 4, 5, 6, 2026, 42, 2048, 3407]
METRICS = ["all", "seen", "unseen"]



def assert_complete(rows, name):
    if set(rows) != set(SEEDS):
        raise AssertionError("%s seeds mismatch: missing=%s extra=%s" % (
            name, sorted(set(SEEDS) - set(rows)), sorted(set(rows) - set(SEEDS))))
    for s in SEEDS:
        if set(rows[s]) != set(MASKS):
            raise AssertionError("%s mask mismatch seed=%s: %s" % (
                name, s, sorted(rows[s].keys())))


def put_unique(rows, seed, mask, value, path, name):
    if mask in rows.setdefault(seed, {}):
        raise AssertionError("%s duplicate result: seed=%s mask=%s path=%s" % (
            name, seed, mask, path))
    rows[seed][mask] = value


def mean(xs):
    return float(sum(xs) / len(xs))


def source_macro(source, phase, key):
    return mean([source[g][phase][key] for g in source])


def load_fedsc_per_seed():
    """Official FedSC+groupBN head-calibrated source-macro values."""
    rows = {}
    for root in ("fedsc_gbn_heads_a6000", "fedsc_gbn_heads_4090"):
        for path in glob.glob(os.path.join(TMP, root, "*", "head_ft.json")):
            name = os.path.basename(os.path.dirname(path))
            m = re.match(r"fedsc_gbn_(M|M_dev|M3)_s(\d+)$", name)
            if not m:
                continue
            mask, seed = m.group(1), int(m.group(2))
            with open(path, encoding="utf-8") as f:
                j = json.load(f)
            vals = {k: source_macro(j["source"], "after", k) for k in METRICS}
            put_unique(rows, seed, mask, vals, path, "fedsc")
    return rows


def load_transport(kind, roots):
    """P1 closed-form transport summaries (donor/procrustes)."""
    rows = {}
    for root in roots:
        for path in glob.glob(os.path.join(TMP, root, "*", "summary.json")):
            name = os.path.basename(os.path.dirname(path))
            m = re.match(r"(donor|procrustes)_(M|M_dev|M3)_s(\d+)$", name)
            if not m or m.group(1) != kind:
                continue
            mask, seed = m.group(2), int(m.group(3))
            with open(path, encoding="utf-8") as f:
                j = json.load(f)
            put_unique(rows, seed, mask, {
                "all": j["source_macro"],
                "seen": j["source_macro_seen"],
                "unseen": j["source_macro_unseen"],
            }, path, kind)
    return rows


def load_backbone(prefix, roots):
    """Backbone donor/procrustes results named <prefix>_<mask>_s<seed>."""
    out = {"donor": defaultdict(dict), "procrustes": defaultdict(dict)}
    for root in roots:
        for kind in ("donor", "procrustes"):
            for path in glob.glob(os.path.join(TMP, root, "*", kind + ".json")):
                name = os.path.basename(os.path.dirname(path))
                m = re.match(r"%s_(M|M_dev|M3)_s(\d+)$" % prefix, name)
                if not m:
                    continue
                mask, seed = m.group(1), int(m.group(2))
                with open(path, encoding="utf-8") as f:
                    j = json.load(f)
                put_unique(out[kind], seed, mask, {
                    "all": j["source_macro"],
                    "seen": j["source_macro_seen"],
                    "unseen": j["source_macro_unseen"],
                }, path, kind)
    return out


def aggregate(rows):
    """Per-seed = mean over 3 masks; overall = mean over 10 seeds."""
    per_seed = {}
    for seed in SEEDS:
        if seed not in rows:
            continue
        vals = {k: mean([rows[seed][m][k] for m in MASKS
                         if m in rows[seed]]) for k in METRICS}
        per_seed[str(seed)] = vals
    overall = {k: mean([v[k] for v in per_seed.values()]) for k in METRICS}
    return {"per_seed": per_seed, "mean": overall}


def main():
    fedsc_rows = load_fedsc_per_seed()
    proc_rows = load_transport("procrustes", ["p1_4090", "p1_a6000"])
    donor_rows = load_transport("donor", ["p1_4090", "p1_a6000"])
    assert_complete(fedsc_rows, "fedsc")
    assert_complete(proc_rows, "procrustes")
    assert_complete(donor_rows, "donor")
    fedsc = aggregate(fedsc_rows)
    procrustes = aggregate(proc_rows)
    donor = aggregate(donor_rows)

    resnet = load_backbone("resnet1d_fedsc_gbn",
                           ["resnet_fedsc_5seed", "resnet_remain5"])
    transformer = load_backbone("transformer1d_fedsc",
                                ["transformer_fedsc_5seed", "transformer_remain5"])

    assert_complete(resnet["donor"], "resnet donor")
    assert_complete(resnet["procrustes"], "resnet procrustes")
    assert_complete(transformer["donor"], "transformer donor")
    assert_complete(transformer["procrustes"], "transformer procrustes")

    def backbone_payload(donor_rows, proc_rows):
        d = aggregate(donor_rows)
        p = aggregate(proc_rows)
        return {
            "donor": d,
            "procrustes": p,
            "delta_pp": {
                k: (p["mean"][k] - d["mean"][k]) * 100.0 for k in METRICS
            },
            "positive_seeds": {
                k: sum(1 for s in d["per_seed"]
                       if p["per_seed"][s][k] > d["per_seed"][s][k])
                for k in METRICS
            },
        }

    payload = {
        "figure": "fig2_main_backbone",
        "metadata": {
            "generated": "extract_fig2_data.py",
            "metric": "source-macro F1",
            "seeds": SEEDS,
            "masks": MASKS,
            "seed_aggregation": "per-seed mean over 3 masks; overall mean over 10 seeds",
            "unit": "fraction; delta_pp in percentage points",
        },
        "panel_a_main": {
            "description": "Official FedSC+groupBN vs Procrustes+ADPR",
            "fedsc_gbn": fedsc,
            "procrustes_adpr": procrustes,
            "delta_pp": {
                k: (procrustes["mean"][k] - fedsc["mean"][k]) * 100.0
                for k in METRICS
            },
        },
        "panel_b_backbone_unseen": {
            "description": "Unseen source-macro F1; SmallCNN uses analysis donor 0.7073",
            "smallcnn": {
                "donor": donor,
                "procrustes": procrustes,
                "delta_pp": {k: (procrustes["mean"][k] - donor["mean"][k]) * 100.0
                             for k in METRICS},
                "positive_seeds": {
                    k: sum(1 for s in donor["per_seed"]
                           if procrustes["per_seed"][s][k] > donor["per_seed"][s][k])
                    for k in METRICS
                },
            },
            "resnet1d": backbone_payload(
                resnet["donor"], resnet["procrustes"]),
            "transformer1d": backbone_payload(
                transformer["donor"], transformer["procrustes"]),
        },
        "notes": {
            "panel_a_donor": "0.8699 is analysis-script donor, not official FedSC+GB; panel (a) uses 0.8705 official baseline.",
            "panel_b_smallcnn": "SmallCNN panel uses donor=0.7073 -> Procrustes=0.7623 (+5.50 pp); do not use 0.7058 here.",
            "main_delta_pp": "+1.74 / +0.52 / +5.64 vs official FedSC+GB.",
        },
        "sources": [
            "_tmp/fedsc_gbn_heads_a6000/fedsc_gbn_*_s*/head_ft.json",
            "_tmp/fedsc_gbn_heads_4090/fedsc_gbn_*_s*/head_ft.json",
            "_tmp/p1_a6000/{donor,procrustes}_*_s*/summary.json",
            "_tmp/p1_4090/{donor,procrustes}_*_s*/summary.json",
            "_tmp/resnet_fedsc_5seed/resnet1d_fedsc_gbn_*_s*/{donor,procrustes}.json",
            "_tmp/resnet_remain5/resnet1d_fedsc_gbn_*_s*/{donor,procrustes}.json",
            "_tmp/transformer_fedsc_5seed/transformer1d_fedsc_*_s*/{donor,procrustes}.json",
            "_tmp/transformer_remain5/transformer1d_fedsc_*_s*/{donor,procrustes}.json",
        ],
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("saved", OUT)


if __name__ == "__main__":
    main()
