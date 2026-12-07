#!/usr/bin/env python3
"""P0 reliability diagnostics for closed-form prototype transport.

For each FedSC+groupBN checkpoint / mask / seed, compute per-missing-class
geometric diagnostics (donor count, shared count, effective rank, Procrustes
LOO error, ||R-I||_F, transported-donor angle variance) and correlate them with
the observed procrustes-vs-donor unseen-F1 delta from the P1 summaries.
"""
import argparse
import json
import os
import statistics
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from data_provider.federated_data import load_config  # noqa: E402
from data_provider.federated_dataset import load_client_desc  # noqa: E402
from scripts.analysis import stage1_unified_head as s1  # noqa: E402
from scripts.analysis import stage2_transport as s2  # noqa: E402
from v2.pipeline import build_experiment, load_state  # noqa: E402

SEEDS = [1, 2, 3, 4, 5, 6, 2026, 42, 2048, 3407]
MASKS = ["M", "M_dev", "M3"]


def procrustes_fit(x, y, alpha=1.0):
    xm, ym = x.mean(0, keepdim=True), y.mean(0, keepdim=True)
    xc, yc = x - xm, y - ym
    cov = xc.t() @ yc + alpha * torch.eye(xc.shape[1], device=xc.device)
    u, _s, vh = torch.linalg.svd(cov, full_matrices=False)
    return u @ vh, xm.squeeze(0), ym.squeeze(0)


def loo_procrustes_error(x, y):
    if x.shape[0] < 3:
        return float("nan")
    errs = []
    for i in range(x.shape[0]):
        keep = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
        keep[i] = False
        r, xm, ym = procrustes_fit(x[keep], y[keep])
        pred = (x[i] - xm) @ r + ym
        errs.append(1.0 - float(F.cosine_similarity(pred.unsqueeze(0), y[i].unsqueeze(0))))
    return float(np.mean(errs))


def transport_variance(donor_proto, donor_shared, target_shared):
    preds = []
    for x, y, p in zip(donor_shared, target_shared, donor_proto):
        if x.shape[0] < 2:
            continue
        r, xm, ym = procrustes_fit(x, y)
        preds.append((p - xm) @ r + ym)
    if len(preds) < 2:
        return 0.0
    sims = []
    for i in range(len(preds)):
        for j in range(i + 1, len(preds)):
            sims.append(float(F.cosine_similarity(preds[i].unsqueeze(0),
                                                  preds[j].unsqueeze(0))))
    return float(1.0 - np.mean(sims))


def load_client_data(cfg, setting, checkpoint_dir, device):
    loaders, models, device, _ = build_experiment(cfg, setting=setting,
                                                  device_spec=str(device))
    ckpt = torch.load(os.path.join(REPO, checkpoint_dir, "best.pt"),
                      map_location="cpu", weights_only=False)
    data, parents = {}, {}
    for cid in sorted(loaders):
        m = models[cid]
        load_state(m, ckpt["clients"][cid]["shared"])
        load_state(m, ckpt["clients"][cid]["private"])
        m.to(device)
        for p in m.parameters():
            p.requires_grad = False
        ftr, ytr = s1.extract(m, loaders[cid]["train"], device)
        names = list(loaders[cid]["train"].dataset.class_names)
        desc = load_client_desc(os.path.dirname(loaders[cid]["train"].dataset.inputs_path))
        seen = [int(c) for c in (desc.get("seen_class_ids") or list(range(len(names))))]
        K = len(names)
        mu, var, _, _ = s1.class_stats(ftr, ytr, K)
        data[cid] = dict(ftr=ftr, ytr=ytr, names=names, seen=seen, K=K,
                         mu=mu.to(device), var=var.to(device))
        parents[cid] = s2.parent_means(ftr, ytr, 0)
    return loaders, data, parents, device


def aggregate_client_records(records):
    """One record per (mask, seed, client); diagnostics aggregated to mean/min."""
    groups = {}
    for r in records:
        key = (r["mask"], r["seed"], r["client"], r["source"])
        groups.setdefault(key, []).append(r)
    out = []
    features = ["donor_count", "shared_mean", "shared_min", "eff_rank",
                "loo_err", "r_minus_i", "transport_var"]
    for (mask, seed, client, source), rows in sorted(groups.items()):
        rec = {"mask": mask, "seed": seed, "client": client, "source": source,
               "n_missing_classes": len(rows),
               "delta_unseen": float(np.mean([r["delta_unseen"] for r in rows]))}
        for k in features:
            vals = [r[k] for r in rows if np.isfinite(r[k])]
            rec[k] = float(np.mean(vals)) if vals else float("nan")
        out.append(rec)
    return out


def cluster_bootstrap(rows, key, cluster_key, n_boot=1000, seed=1234):
    """Descriptive cluster bootstrap of Spearman rho (no p-value)."""
    rng = np.random.default_rng(seed)
    clusters = sorted(set(r[cluster_key] for r in rows))
    if len(clusters) < 3:
        return None
    by = {c: [r for r in rows if r[cluster_key] == c] for c in clusters}
    vals = []
    for _ in range(n_boot):
        chosen = rng.choice(clusters, size=len(clusters), replace=True)
        sample = [r for c in chosen for r in by[c]]
        if len(sample) < 3:
            continue
        rho = spearmanr([r[key] for r in sample],
                        [r["delta_unseen"] for r in sample]).statistic
        if np.isfinite(rho):
            vals.append(float(rho))
    if not vals:
        return None
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--summary-root", required=True,
                    help="P1 closed-form summaries on the remote fs")
    ap.add_argument("--checkpoint-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = torch.device(args.device)

    records = []
    for setting, tag in [("Setting1_M_clean", "M"),
                         ("Setting1_M_dev_clean", "M_dev"),
                         ("Setting1_M3_clean", "M3")]:
        for seed in SEEDS:
            ckpt_dir = os.path.join(args.checkpoint_root,
                                    "fedsc_gbn_%s_s%s" % (tag, seed))
            # Summary per client: procrustes vs donor unseen F1
            def load_summary(tr):
                p = os.path.join(args.summary_root, "%s_%s_s%s" % (tr, tag, seed),
                                 "summary.json")
                return json.load(open(p, encoding="utf-8"))
            sum_d = load_summary("donor")
            sum_p = load_summary("procrustes")
            loaders, data, parents, device = load_client_data(
                cfg, setting, ckpt_dir, device)
            for cid in sorted(data):
                d = data[cid]
                unseen = [c for c in range(d["K"]) if c not in set(d["seen"])]
                for c in unseen:
                    ep = s2.make_episode_missing(cid, c, data, parents, 0)
                    if ep is None:
                        continue
                    ns = [int(x.shape[0]) for x in ep["donor_shared"]]
                    ranks = []
                    loo = []
                    rdiff = []
                    for x, y in zip(ep["donor_shared"], ep["target_shared"]):
                        xc = x - x.mean(0, keepdim=True)
                        ranks.append(int(torch.linalg.matrix_rank(xc).item()))
                        if x.shape[0] >= 3:
                            loo.append(loo_procrustes_error(x, y))
                        if x.shape[0] >= 2:
                            r, _, _ = procrustes_fit(x, y)
                            rdiff.append(float((r - torch.eye(r.shape[0], device=r.device)).norm()))
                    delta = (float(sum_p["per_client"][cid]["unseen"] or 0.0)
                             - float(sum_d["per_client"][cid]["unseen"] or 0.0))
                    records.append({
                        "mask": tag, "seed": seed, "client": cid, "class": int(c),
                        "source": s2.source_of(cid),
                        "donor_count": len(ns),
                        "shared_mean": float(np.mean(ns)) if ns else 0.0,
                        "shared_min": int(min(ns)) if ns else 0,
                        "eff_rank": float(np.mean(ranks)) if ranks else 0.0,
                        "loo_err": float(np.mean(loo)) if loo else float("nan"),
                        "r_minus_i": float(np.mean(rdiff)) if rdiff else float("nan"),
                        "transport_var": transport_variance(
                            ep["donor_proto"], ep["donor_shared"], ep["target_shared"]),
                        "delta_unseen": delta,
                    })
    client_records = aggregate_client_records(records)

    def corr(key):
        vals = [r for r in client_records if np.isfinite(r[key])]
        if len(vals) < 3:
            return None
        rho = spearmanr([r[key] for r in vals],
                        [r["delta_unseen"] for r in vals]).statistic
        return {
            "n": len(vals),
            "spearman": float(rho),
            "bootstrap_seed": cluster_bootstrap(vals, key, "seed"),
            "bootstrap_client": cluster_bootstrap(vals, key, "client"),
        }

    summary = {
        "n_class_records": len(records),
        "n_client_records": len(client_records),
        "note": "client-level aggregation; bootstrap is descriptive, no ordinary Spearman p-value",
        "correlations": {k: corr(k) for k in
                         ["donor_count", "shared_mean", "shared_min", "eff_rank",
                          "loo_err", "r_minus_i", "transport_var"]},
        "per_source_delta": {},
        "records": client_records,
    }
    for src in ["CWRU", "SEU", "SDUST", "HUST"]:
        vals = [r["delta_unseen"] for r in client_records if r["source"] == src]
        if vals:
            summary["per_source_delta"][src] = {
                "mean": float(np.mean(vals)), "n": len(vals)}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(summary, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps({k: summary[k] for k in
                      ["n_class_records", "n_client_records",
                       "correlations", "per_source_delta"]},
                     ensure_ascii=False, indent=2))



if __name__ == "__main__":
    main()
