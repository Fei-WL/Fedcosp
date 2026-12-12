"""Extract journal Fig. 4, 5 and 7 data into separate frozen JSON files."""
import glob
import json
import os
import re
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
TMP = os.path.join(REPO, "_tmp")
OUT_DIR = os.path.join(REPO, "figures", "data")
MASKS = ["M", "M_dev", "M3"]
SEEDS = [1, 2, 3, 4, 5, 6, 2026, 42, 2048, 3407]
METRICS = ["all", "seen", "unseen"]


def mean(xs):
    return float(sum(xs) / len(xs))


def assert_complete(rows, name):
    if set(rows) != set(SEEDS):
        raise AssertionError("%s seeds mismatch: missing=%s extra=%s" % (
            name, sorted(set(SEEDS) - set(rows)), sorted(set(rows) - set(SEEDS))))
    for s in SEEDS:
        if set(rows[s]) != set(MASKS):
            raise AssertionError("%s mask mismatch seed=%s" % (name, s))


def put_unique(rows, seed, mask, value, path, name):
    if mask in rows.setdefault(seed, {}):
        raise AssertionError("%s duplicate result: seed=%s mask=%s path=%s" % (
            name, seed, mask, path))
    rows[seed][mask] = value


def load_summary(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def transport_rows(kind, roots):
    rows = {}
    for root in roots:
        for path in glob.glob(os.path.join(TMP, root, "*", "summary.json")):
            name = os.path.basename(os.path.dirname(path))
            m = re.match(r"(donor|procrustes)_(M|M_dev|M3)_s(\d+)$", name)
            if not m or m.group(1) != kind:
                continue
            mask, seed = m.group(2), int(m.group(3))
            j = load_summary(path)
            put_unique(rows, seed, mask, j, path, kind)
    return rows


def fedsc_rows():
    rows = {}
    for root in ("fedsc_gbn_heads_a6000", "fedsc_gbn_heads_4090"):
        for path in glob.glob(os.path.join(TMP, root, "*", "head_ft.json")):
            name = os.path.basename(os.path.dirname(path))
            m = re.match(r"fedsc_gbn_(M|M_dev|M3)_s(\d+)$", name)
            if not m:
                continue
            mask, seed = m.group(1), int(m.group(2))
            j = load_summary(path)
            put_unique(rows, seed, mask, j, path, "fedsc")
    return rows


def macro_source(j, phase="after"):
    return {k: mean([j["source"][g][phase][k] for g in j["source"]])
            for k in METRICS}


def per_seed_over_masks(rows, fn):
    out = {}
    for seed in SEEDS:
        if seed not in rows:
            continue
        vals = [fn(rows[seed][m]) for m in MASKS if m in rows[seed]]
        out[str(seed)] = {k: mean([v[k] for v in vals]) for k in METRICS}
    return out


def mean_of(per_seed):
    return {k: mean([v[k] for v in per_seed.values()]) for k in METRICS}


def write(name, payload):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("saved", path)


def main():
    donor = transport_rows("donor", ["p1_4090", "p1_a6000"])
    proc = transport_rows("procrustes", ["p1_4090", "p1_a6000"])
    fed = fedsc_rows()
    assert_complete(donor, "journal donor")
    assert_complete(proc, "journal procrustes")
    assert_complete(fed, "journal fedsc")

    # ---------------- Fig. 4 ----------------
    fig4 = {
        "figure": "fig4_main_results",
        "metadata": {
            "metric": "source-macro F1",
            "seeds": SEEDS, "masks": MASKS,
            "seed_aggregation": "per-seed mean over 3 masks; overall mean over 10 seeds",
        },
        "panel_a_main": {
            "fedsc_gbn": {
                "per_seed": per_seed_over_masks(fed, macro_source),
                "mean": mean_of(per_seed_over_masks(fed, macro_source)),
            },
            "procrustes_adpr": {
                "per_seed": per_seed_over_masks(proc, lambda j: {
                    "all": j["source_macro"], "seen": j["source_macro_seen"],
                    "unseen": j["source_macro_unseen"]}),
                "mean": mean_of(per_seed_over_masks(proc, lambda j: {
                    "all": j["source_macro"], "seen": j["source_macro_seen"],
                    "unseen": j["source_macro_unseen"]})),
            },
        },
        "panel_b_source": {},
        "panel_c_mask": {},
        "sources": ["_tmp/p1_4090", "_tmp/p1_a6000",
                    "_tmp/fedsc_gbn_heads_a6000", "_tmp/fedsc_gbn_heads_4090"],
    }
    proc_mean = fig4["panel_a_main"]["procrustes_adpr"]["mean"]
    fed_mean = fig4["panel_a_main"]["fedsc_gbn"]["mean"]
    fig4["delta_pp"] = {k: (proc_mean[k] - fed_mean[k]) * 100.0 for k in METRICS}
    for src in ["CWRU", "SEU", "SDUST", "HUST"]:
        don = {k: mean([donor[s][m]["source"][src][k] for s in SEEDS for m in MASKS])
               for k in METRICS}
        prc = {k: mean([proc[s][m]["source"][src][k] for s in SEEDS for m in MASKS])
               for k in METRICS}
        fig4["panel_b_source"][src] = {
            "donor": don, "procrustes": prc,
            "delta_pp": {k: (prc[k] - don[k]) * 100.0 for k in METRICS},
            "per_seed": {
                str(s): {
                    "donor": {k: mean([donor[s][m]["source"][src][k] for m in MASKS])
                              for k in METRICS},
                    "procrustes": {k: mean([proc[s][m]["source"][src][k] for m in MASKS])
                                   for k in METRICS},
                } for s in SEEDS if s in donor and s in proc
            },
        }
    for mask in MASKS:
        don = {k: mean([donor[s][mask]["source_macro" if k == "all" else
                         "source_macro_" + k] for s in SEEDS]) for k in METRICS}
        prc = {k: mean([proc[s][mask]["source_macro" if k == "all" else
                         "source_macro_" + k] for s in SEEDS]) for k in METRICS}
        fig4["panel_c_mask"][mask] = {
            "donor": don, "procrustes": prc,
            "delta_pp": {k: (prc[k] - don[k]) * 100.0 for k in METRICS},
        }

    # ---------------- Fig. 5 ----------------
    def load_host_pairs(host):
        pairs = {}
        for s in SEEDS:
            dm, pm = [], []
            for mask in MASKS:
                if host == "fixed-base":
                    d = os.path.join(TMP, "fixed_eval", "base_donor_%s_s%s" % (mask, s), "summary.json")
                    p = os.path.join(TMP, "fixed_eval", "base_procrustes_%s_s%s" % (mask, s), "summary.json")
                elif host == "fixed-Combo":
                    d = os.path.join(TMP, "combo10_eval", "donor_%s_s%s" % (mask, s), "summary.json")
                    p = os.path.join(TMP, "combo10_eval", "procrustes_%s_s%s" % (mask, s), "summary.json")
                else:
                    d = os.path.join(TMP, "hosts_donor_10seed_20261207",
                                     "%s_%s_s%s" % (host, mask, s), "summary.json")
                    p = os.path.join(TMP, "procrustes_hosts_10seed_20261207",
                                     "%s_%s_s%s" % (host, mask, s), "summary.json")
                if os.path.isfile(d) and os.path.isfile(p):
                    dm.append(load_summary(d))
                    pm.append(load_summary(p))
            if len(dm) != len(MASKS) or len(pm) != len(MASKS):
                raise AssertionError("%s seed %s has %d donor / %d procrustes masks" % (
                    host, s, len(dm), len(pm)))
            pairs[s] = (dm, pm)
        return pairs

    def pair_payload(host):
        pairs = load_host_pairs(host)
        if len(pairs) != len(SEEDS):
            raise AssertionError("%s has %d seeds, expected %d" % (
                host, len(pairs), len(SEEDS)))
        per = {}
        for s, (ds, ps) in pairs.items():
            per[str(s)] = {
                "donor": {k: mean([d["source_macro" if k == "all" else "source_macro_" + k] for d in ds]) for k in METRICS},
                "procrustes": {k: mean([p["source_macro" if k == "all" else "source_macro_" + k] for p in ps]) for k in METRICS},
            }
        don = {k: mean([v["donor"][k] for v in per.values()]) for k in METRICS}
        prc = {k: mean([v["procrustes"][k] for v in per.values()]) for k in METRICS}
        return {"per_seed": per, "donor": don, "procrustes": prc,
                "delta_pp": {k: (prc[k] - don[k]) * 100.0 for k in METRICS},
                "positive_seeds": {k: sum(1 for v in per.values()
                                          if v["procrustes"][k] > v["donor"][k])
                                   for k in METRICS}}

    fig5 = {
        "figure": "fig5_generalization",
        "metadata": {"metric": "source-macro F1", "seeds": SEEDS},
        "panel_a_backbone": {},
        "panel_b_host": {},
        "sources": ["_tmp/resnet_fedsc_5seed", "_tmp/resnet_remain5",
                    "_tmp/transformer_fedsc_5seed", "_tmp/transformer_remain5",
                    "_tmp/fixed_eval", "_tmp/combo10_eval",
                    "_tmp/hosts_donor_10seed_20261207",
                    "_tmp/procrustes_hosts_10seed_20261207"],
    }
    # reuse Fig. 2 frozen backbone block if available
    fig2_path = os.path.join(OUT_DIR, "fig2_data.json")
    if not os.path.isfile(fig2_path):
        raise FileNotFoundError("Fig. 5 requires frozen Fig. 2 data: %s" % fig2_path)
    fig5["panel_a_backbone"] = load_summary(fig2_path)["panel_b_backbone_unseen"]
    if not fig5["panel_a_backbone"]:
        raise AssertionError("empty Fig. 2 backbone block")
    for host in ["fixed-base", "fixed-Combo", "fedproto_gbn", "fedtgp_gbn"]:
        fig5["panel_b_host"][host] = pair_payload(host)

    # ---------------- Fig. 7 ----------------
    client = {}
    for tr, rows in (("donor", donor), ("procrustes", proc)):
        for s in SEEDS:
            for m in MASKS:
                if s not in rows or m not in rows[s]:
                    continue
                j = rows[s][m]
                for cid, pc in j["per_client"].items():
                    key = (cid, s, m)
                    client.setdefault(key, {"client": cid})[tr] = pc
    records = []
    for (cid, s, m), v in client.items():
        if "donor" not in v or "procrustes" not in v:
            continue
        d = v["donor"].get("unseen")
        p = v["procrustes"].get("unseen")
        if d is None or p is None:
            continue
        diag = v["procrustes"].get("transport_diag") or []
        records.append({
            "client": cid, "seed": s, "mask": m,
            "source": next((g for g, cids in {"CWRU": ["Client1", "Client2", "Client3", "Client4"],
                                              "SEU": ["Client5", "Client6"],
                                              "SDUST": ["Client7", "Client8", "Client9"],
                                              "HUST": ["Client10", "Client11", "Client12", "Client13", "Client14"]}.items()
                            if cid in cids), "?"),
            "donor_unseen": float(d), "procrustes_unseen": float(p),
            "delta_unseen_pp": (float(p) - float(d)) * 100.0,
            "transport_diag": diag,
        })
    if len(records) != 420:
        raise AssertionError("Fig. 7 expected 420 client-seed-mask records, got %d" % len(records))
    if any(r["source"] == "?" for r in records):
        raise AssertionError("unmapped client in Fig. 7 records")
    source_mask = {}
    for src in ["CWRU", "SEU", "SDUST", "HUST"]:
        source_mask[src] = {}
        for m in MASKS:
            vals = [r["delta_unseen_pp"] for r in records if r["source"] == src and r["mask"] == m]
            source_mask[src][m] = {"mean_delta_pp": mean(vals), "n": len(vals)}
    client_mean = defaultdict(list)
    for r in records:
        client_mean[r["client"]].append(r["delta_unseen_pp"])
    fig7 = {
        "figure": "fig7_negative_transfer",
        "metadata": {"metric": "unseen source-macro F1 delta",
                     "seeds": SEEDS, "masks": MASKS},
        "panel_a_source_mask": source_mask,
        "panel_b_client": {
            cid: {"mean_delta_pp": mean(vals), "n": len(vals)}
            for cid, vals in client_mean.items()
        },
        "records": records,
        "sources": ["_tmp/p1_4090", "_tmp/p1_a6000"],
    }

    write("fig4_data.json", fig4)
    write("fig5_data.json", fig5)
    write("fig7_data.json", fig7)


if __name__ == "__main__":
    main()
