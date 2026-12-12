"""Stage 2: episodic conditional prototype transport (ECPT / DeepSets / ELPG).

Given a trained FedSC+groupBN checkpoint:
  * extract fine features;
  * build leave-one-class-out episodes from visible classes;
  * train a transport model to map donor prototypes + shared-class relations to
    the target-domain missing prototype;
  * apply it to actual missing classes;
  * optionally calibrate a unified cosine head with transported prototypes.

Variants:
  donor     : no learning, donor mean (reference)
  linear    : residual MLP over (mean donor, mean delta)
  deepsets  : permutation-invariant donor set encoder
  elpg      : attention-based donor graph / set encoder
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from data_provider.federated_data import load_config  # noqa: E402
from data_provider.federated_dataset import load_client_desc  # noqa: E402
from federated.metrics import multiclass_metrics  # noqa: E402
from scripts.analysis import stage1_unified_head as s1  # noqa: E402
from v2.pipeline import build_experiment, load_state  # noqa: E402
from scripts.analysis.backbone_eval import (check_backbone_coverage, check_backbone_load,
                                            restore_backbone)  # noqa: E402

GROUPS = {"CWRU": ["Client1", "Client2", "Client3", "Client4"],
          "SEU": ["Client5", "Client6"],
          "SDUST": ["Client7", "Client8", "Client9"],
          "HUST": ["Client10", "Client11", "Client12", "Client13", "Client14"]}


def source_of(cid, data=None):
    """Prefer desc.json::source_group, then legacy bearing groups."""
    if data is not None and cid in data and data[cid].get("source_group"):
        return str(data[cid]["source_group"])
    for g, cids in GROUPS.items():
        if cid in cids:
            return g
    return "?"


def split_episodes(eps, val_ratio=0.25):
    """Deterministic source-stratified train/val split.

    Guarantees every source with >=2 episodes contributes validation data;
    avoids the old idx%3 split silently leaving sources out.
    """
    by_source = {}
    for i, ep in enumerate(eps):
        by_source.setdefault(ep.get("source", "?"), []).append(i)
    val_idx = set()
    for _src, idxs in by_source.items():
        idxs = sorted(idxs, key=lambda i: (eps[i].get("target_cid", ""),
                                           eps[i].get("cls", -1)))
        if len(idxs) < 2:
            continue
        n_val = max(1, int(round(val_ratio * len(idxs))))
        val_idx.update(idxs[-n_val:])
    train = [ep for i, ep in enumerate(eps) if i not in val_idx]
    val = [ep for i, ep in enumerate(eps) if i in val_idx]
    return train, val


def set_seed(seed):
    """Make analysis-side transport training/head calibration reproducible."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parent_means(feat, y, normal_index):
    out = {}
    for p, mask in ((0, y == normal_index), (1, y != normal_index)):
        if int(mask.sum()) > 0:
            out[p] = feat[mask].mean(0)
    return out


def _unit_blocks(parts):
    """Normalize each D-dimensional token block; zeros stay zero."""
    return [torch.nn.functional.normalize(p.unsqueeze(0), dim=1).squeeze(0)
            if p.norm() > 0 else p for p in parts]


def parent_means_excluding(feat, y, normal_index, exclude=None):
    """Parent anchors computed without the pseudo-hidden fine class."""
    keep = torch.ones_like(y, dtype=torch.bool)
    if exclude is not None:
        keep &= (y != int(exclude))
    out = {}
    for p, pmask in ((0, y == normal_index), (1, y != normal_index)):
        mask = pmask & keep
        if int(mask.sum()) > 0:
            out[p] = feat[mask].mean(0)
    return out


def make_episode(target_cid, cls, data, parents, normal_index):
    """Visible-class pseudo-missing episode.

    The pseudo-hidden fine class is excluded from the target parent anchors as
    well, so the transport input cannot see the class it must predict.
    """
    if int(cls) == int(normal_index):
        return None
    d = data[target_cid]
    peers = [p for p in data if p != target_cid and data[p]["names"] == d["names"]]
    tmu = d["mu"]
    tset = set(d["seen"])
    target_parent = parent_means_excluding(d["ftr"], d["ytr"], normal_index, cls)
    donors, tokens = [], []
    donor_shared, target_shared, donors_proto = [], [], []
    for p in peers:
        pd = data[p]
        if cls not in pd["seen"]:
            continue
        shared = sorted((tset & set(pd["seen"])) - {cls})
        if not shared:
            continue
        x_donor = torch.stack([pd["mu"][s] for s in shared]).to(tmu.device)
        y_target = torch.stack([tmu[s] for s in shared]).to(tmu.device)
        s_t = y_target.mean(0)
        s_d = x_donor.mean(0)
        delta = s_t - s_d
        pn = target_parent.get(0, torch.zeros_like(tmu[cls]))
        pf = target_parent.get(1, torch.zeros_like(tmu[cls]))
        pdn = parents[p].get(0, torch.zeros_like(tmu[cls]))
        pdf = parents[p].get(1, torch.zeros_like(tmu[cls]))
        blocks = _unit_blocks([pd["mu"][cls], s_t, s_d, delta, pn, pf, pdn, pdf])
        tok = torch.cat(blocks + [
            torch.tensor([math.log1p(len(shared)), math.log1p(len(pd["seen"]))],
                         device=tmu.device)])
        tokens.append(tok)
        donors.append(pd["mu"][cls])
        donor_shared.append(x_donor)
        target_shared.append(y_target)
        donors_proto.append(pd["mu"][cls])
    if not donors:
        return None
    mean_donor = F.normalize(torch.stack(donors).mean(0).unsqueeze(0), dim=1).squeeze(0)
    target = F.normalize(tmu[cls].unsqueeze(0), dim=1).squeeze(0)
    return {"tokens": torch.stack(tokens, 0), "mean_donor": mean_donor,
            "target": target, "target_cid": target_cid, "cls": int(cls),
            "source": source_of(target_cid, data),
            "donor_shared": donor_shared, "target_shared": target_shared,
            "donor_proto": donors_proto}


class LowRankTransport(nn.Module):
    """Bottlenecked residual transport (small enough for tens of episodes)."""
    def __init__(self, in_dim, dim, rank=16):
        super().__init__()
        self.rank = int(rank)
        self.net = nn.Sequential(
            nn.Linear(in_dim, self.rank),
            nn.ReLU(inplace=True),
            nn.Linear(self.rank, dim),
        )
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, ep):
        return self.net(ep["tokens"].mean(0))


# Legacy name kept for old callers; no longer a 148k MLP.
LinearTransport = LowRankTransport


class SetTransport(nn.Module):
    def __init__(self, in_dim, dim, hidden=32):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(inplace=True),
                                 nn.Linear(hidden, hidden), nn.ReLU(inplace=True))
        self.out = nn.Linear(hidden + dim, dim)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, ep):
        h = self.enc(ep["tokens"]).mean(0)
        return self.out(torch.cat([h, ep["mean_donor"]], 0))


class ELPGTransport(nn.Module):
    def __init__(self, in_dim, dim, hidden=32):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(inplace=True),
                                 nn.Linear(hidden, hidden), nn.ReLU(inplace=True))
        self.att = nn.Linear(hidden, hidden, bias=False)
        self.out = nn.Linear(hidden + dim, dim)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, ep):
        h = self.enc(ep["tokens"])                       # [N,H]
        q = h.mean(0, keepdim=True)                     # [1,H]
        a = torch.softmax((self.att(h) @ q.t()).squeeze(1), dim=0)
        pooled = (a.unsqueeze(1) * h).sum(0)            # [H]
        return self.out(torch.cat([pooled, ep["mean_donor"]], 0))


def _mean_transport(ep):
    """Translate each raw donor prototype, then average and normalize.

    mean_donor is unit-norm while raw shared-class deltas have norm 5-15, so
    mixing them directly lets the delta dominate.  Work in donor raw space.
    """
    preds = [p + (y.mean(0) - x.mean(0))
             for x, y, p in zip(ep["donor_shared"], ep["target_shared"],
                                ep["donor_proto"])]
    if not preds:
        return ep["mean_donor"]
    return F.normalize(torch.stack(preds).mean(0), dim=0)


def _ridge_transport(ep, lam=1.0):
    """Residual ridge: learn DeltaW = W - I, never erase orthogonal unseen dirs."""
    preds = []
    for x, y, p in zip(ep["donor_shared"], ep["target_shared"],
                       ep["donor_proto"]):
        if x.shape[0] < 2:
            continue
        xa = torch.cat([x, torch.ones(x.shape[0], 1, device=x.device)], 1)
        xtx = xa.t() @ xa + lam * torch.eye(xa.shape[1], device=x.device)
        xty = xa.t() @ (y - x)
        try:
            dw = torch.linalg.solve(xtx, xty)
            pa = torch.cat([p, torch.ones(1, device=p.device)], 0)
            preds.append(p + pa @ dw)
        except Exception:
            continue
    if not preds:
        return _mean_transport(ep)
    return F.normalize(torch.stack(preds).mean(0), dim=0)


def _procrustes_transport(ep, alpha=1.0):
    """Regularized Procrustes: identity on the orthogonal complement."""
    preds = []
    for x, y, p in zip(ep["donor_shared"], ep["target_shared"],
                       ep["donor_proto"]):
        if x.shape[0] < 2:
            continue
        xm, ym = x.mean(0, keepdim=True), y.mean(0, keepdim=True)
        xc, yc = x - xm, y - ym
        try:
            cov = xc.t() @ yc + alpha * torch.eye(xc.shape[1], device=xc.device)
            u, _s, vh = torch.linalg.svd(cov, full_matrices=False)
            r = u @ vh
            preds.append((p - xm.squeeze(0)) @ r + ym.squeeze(0))
        except Exception:
            continue
    if not preds:
        return _mean_transport(ep)
    return F.normalize(torch.stack(preds).mean(0), dim=0)


def _fit_procrustes(x, y, alpha=1.0):
    xm, ym = x.mean(0, keepdim=True), y.mean(0, keepdim=True)
    xc, yc = x - xm, y - ym
    cov = xc.t() @ yc + alpha * torch.eye(xc.shape[1], device=xc.device)
    u, _s, vh = torch.linalg.svd(cov, full_matrices=False)
    return u @ vh, xm.squeeze(0), ym.squeeze(0)


def procrustes_diagnostics(ep, alpha=1.0):
    """Structural diagnostics from TRAIN prototypes only (no TEST labels)."""
    ns = [int(x.shape[0]) for x in ep["donor_shared"]]
    ranks, loo, rdiff = [], [], []
    transport_preds = []
    for x, y, p in zip(ep["donor_shared"], ep["target_shared"],
                       ep["donor_proto"]):
        if x.shape[0] >= 2:
            xc = x - x.mean(0, keepdim=True)
            ranks.append(int(torch.linalg.matrix_rank(xc).item()))
            r, xm, ym = _fit_procrustes(x, y, alpha)
            rdiff.append(float((r - torch.eye(r.shape[0], device=r.device)).norm()))
            transport_preds.append((p - xm) @ r + ym)
        if x.shape[0] >= 3:
            errs = []
            for i in range(x.shape[0]):
                keep = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
                keep[i] = False
                r, xm, ym = _fit_procrustes(x[keep], y[keep], alpha)
                pred = (x[i] - xm) @ r + ym
                errs.append(1.0 - float(torch.nn.functional.cosine_similarity(
                    pred.unsqueeze(0), y[i].unsqueeze(0))))
            loo.append(float(np.mean(errs)))
    tvar = 0.0
    if len(transport_preds) >= 2:
        sims = []
        for i in range(len(transport_preds)):
            for j in range(i + 1, len(transport_preds)):
                sims.append(float(torch.nn.functional.cosine_similarity(
                    transport_preds[i].unsqueeze(0),
                    transport_preds[j].unsqueeze(0))))
        tvar = float(1.0 - np.mean(sims))
    return {
        "donor_count": len(ns),
        "shared_mean": float(np.mean(ns)) if ns else 0.0,
        "shared_min": int(min(ns)) if ns else 0,
        "eff_rank": float(np.mean(ranks)) if ranks else 0.0,
        "loo_err": float(np.mean(loo)) if loo else float("nan"),
        "r_minus_i": float(np.mean(rdiff)) if rdiff else float("nan"),
        "transport_var": tvar,
    }


def reliability_weight(ep, mode="none", source=None, min_donors=2, min_shared=2):
    """TRAIN/VAL-only shrinkage weight for Procrustes transport."""
    if mode == "none":
        return 1.0
    diag = procrustes_diagnostics(ep)
    src = source or ep.get("source", "?")
    if diag["donor_count"] < min_donors or diag["shared_min"] < min_shared:
        return 0.0
    if mode == "hard":
        return 1.0
    if mode == "seu_fallback" and src == "SEU":
        return 0.0
    if mode == "heuristic":
        d = min(1.0, (diag["donor_count"] - 1.0) / 2.0)
        s = min(1.0, (diag["shared_mean"] - 2.0) / 2.0)
        r = min(1.0, max(0.0, diag["r_minus_i"] / 2.0))
        return float(max(0.0, min(1.0, 0.5 * d + 0.4 * s + 0.1 * r)))
    return 1.0


def train_transport(kind, dim, train_eps, val_eps, device, epochs=200, lr=1e-3,
                    gamma=0.3, weight_decay=1e-2, rank=16):
    if kind in ("donor", "mean", "ridge", "procrustes"):
        return None
    in_dim = train_eps[0]["tokens"].shape[1]
    if kind in ("linear", "mlp", "neural"):
        # Low-rank residual transport; source-balanced and weight-decayed.
        model = LowRankTransport(in_dim, dim, rank=rank)
    elif kind == "deepsets":
        model = SetTransport(in_dim, dim)
    elif kind == "elpg":
        model = ELPGTransport(in_dim, dim)
    else:
        raise ValueError(kind)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_val, best_src = None, -2.0, {}
    # Strict source-balanced full-batch training: each source contributes
    # equal total weight and exactly one optimizer step per epoch.
    from collections import Counter, defaultdict
    src_counts = Counter(ep.get("source", "?") for ep in train_eps)
    n_src = max(1, len(src_counts))
    src_w = {s: 1.0 / (n_src * max(1, n)) for s, n in src_counts.items()}

    def score(eps):
        by_src = defaultdict(list)
        with torch.no_grad():
            for ep in eps:
                pred = F.normalize(ep["mean_donor"] + gamma * model(ep).to(device), dim=0)
                by_src[ep.get("source", "?")].append(float((pred * ep["target"]).sum()))
        if not by_src:
            return 0.0, {}
        per = {s: float(np.mean(v)) for s, v in by_src.items()}
        return float(np.mean(list(per.values()))), per

    for _epoch in range(epochs):
        opt.zero_grad()
        total = None
        for ep in train_eps:
            pred = F.normalize(ep["mean_donor"] + gamma * model(ep).to(device), dim=0)
            loss = 1.0 - (pred * ep["target"]).sum()
            loss = loss * src_w.get(ep.get("source", "?"), 1.0)
            total = loss if total is None else total + loss
        if total is not None:
            total.backward()
            opt.step()
        v, per_src = score(val_eps)
        if v > best_val:
            best_val = v
            best = {k: p.detach().clone() for k, p in model.state_dict().items()}
            best_src = per_src
            model._best_epoch = _epoch
    if best:
        model.load_state_dict(best)
    model._val_source_scores = best_src
    model._best_val = best_val
    model._best_epoch = int(getattr(model, "_best_epoch", -1))
    model._param_count = sum(p.numel() for p in model.parameters())
    model._param_norm = float(sum(p.detach().norm().item() for p in model.parameters()))
    return model


@torch.no_grad()
def transport_proto(kind, model, ep, gamma=0.3, alpha=1.0):
    if kind == "donor":
        return ep["mean_donor"]
    if kind == "mean":
        return _mean_transport(ep)
    if kind == "ridge":
        return _ridge_transport(ep)
    if kind == "procrustes":
        return _procrustes_transport(ep, alpha=alpha)
    if model is None:
        return ep["mean_donor"]
    return F.normalize(ep["mean_donor"] +
                       gamma * model(ep).to(ep["mean_donor"].device), dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--setting", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--transport", default="mean",
                    choices=["donor", "mean", "ridge", "procrustes", "deepsets",
                             "elpg", "neural", "mlp", "linear"])
    ap.add_argument("--transport-wd", type=float, default=1e-2)
    ap.add_argument("--transport-rank", type=int, default=16)
    ap.add_argument("--analysis-seed", type=int, default=1234)
    ap.add_argument("--backbone", default=None,
                    help="override/restore backbone; default reads run_dir/summary.json")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=0.3)
    ap.add_argument("--unified-head", action="store_true")
    ap.add_argument("--head-epochs", type=int, default=10)
    ap.add_argument("--head-scale", type=float, default=10.0)
    ap.add_argument("--virtual-weight", type=float, default=1.0)
    args = ap.parse_args()

    set_seed(args.analysis_seed)
    cfg = load_config(args.config)
    restore_backbone(cfg, args.run_dir, override=args.backbone)
    device = torch.device(args.device)
    loaders, client_models, device, _ = build_experiment(cfg, setting=args.setting,
                                                        device_spec=str(device))
    ckpt = torch.load(os.path.join(REPO, args.run_dir, "best.pt"),
                      map_location="cpu", weights_only=False)
    normal_index = int(cfg.get("task", {}).get("normal_local_index", 0))
    data, parents = {}, {}
    for cid in sorted(loaders):
        m = client_models[cid]
        st = ckpt["clients"][cid]
        check_backbone_coverage(m, st["shared"], st["private"])
        check_backbone_load(load_state(m, st["shared"]))
        check_backbone_load(load_state(m, st["private"]))
        m.to(device)
        for p in m.parameters():
            p.requires_grad = False
        ftr, ytr = s1.extract(m, loaders[cid]["train"], device)
        fva, yva = s1.extract(m, loaders[cid]["val"], device)
        fte, yte = s1.extract(m, loaders[cid]["test"], device)
        names = list(loaders[cid]["train"].dataset.class_names)
        desc = load_client_desc(os.path.dirname(loaders[cid]["train"].dataset.inputs_path))
        seen = [int(c) for c in (desc.get("seen_class_ids") or list(range(len(names))))]
        K = len(names)
        mu, var, _, _ = s1.class_stats(ftr, ytr, K)
        data[cid] = dict(ftr=ftr, ytr=ytr, fva=fva, yva=yva, fte=fte, yte=yte,
                         names=names, seen=seen, K=K, mu=mu, var=var,
                         source_group=desc.get("source_group"))
        parents[cid] = parent_means(ftr, ytr, normal_index)

    # Build leave-one-class-out episodes from visible classes.
    all_eps = []
    for cid in sorted(data):
        classes = [c for c in sorted(data[cid]["seen"])
                   if int(c) != int(normal_index)]
        for cls in classes:
            ep = make_episode(cid, cls, data, parents, normal_index)
            if ep is not None:
                all_eps.append(ep)
    train_eps, val_eps = split_episodes(all_eps)
    if not val_eps:
        val_eps = train_eps[-max(1, len(train_eps) // 5):]

    model = train_transport(args.transport, data[cid]["mu"].shape[1], train_eps,
                            val_eps, device, epochs=args.epochs, lr=args.lr,
                            gamma=args.gamma, weight_decay=args.transport_wd,
                            rank=args.transport_rank)
    # Reconstruction metrics
    def recon(eps):
        vals = []
        for ep in eps:
            pred = transport_proto(args.transport, model, ep, args.gamma)
            vals.append(float((pred * ep["target"]).sum()))
        return float(np.mean(vals)) if vals else float("nan")
    recon_train, recon_val = recon(train_eps), recon(val_eps)

    # Apply transport to actual missing classes, then optionally train unified head.
    per_client = {}
    if args.unified_head:
        for cid in sorted(data):
            d = data[cid]
            mu, var = d["mu"].clone(), d["var"].clone()
            unseen = [c for c in range(d["K"]) if c not in set(d["seen"])]
            for c in unseen:
                ep = make_episode_missing(cid, c, data, parents, normal_index)
                if ep is not None:
                    mu[c] = transport_proto(args.transport, model, ep, args.gamma)
                    # donor variance stays as fallback
            W = s1.train_unified_head(d["ftr"], d["ytr"], mu, var, d["seen"], unseen,
                                      epochs=args.head_epochs, scale=args.head_scale,
                                      virtual_weight=args.virtual_weight)
            metrics = s1.evaluate_head(client_models[cid], loaders[cid]["test"], W,
                                       10.0, device, d["names"])
            per_client[cid] = {"all": metrics["macro_f1"],
                               "seen": float(np.mean([metrics["per_class_f1"][d["names"][c]]
                                                      for c in d["seen"]])),
                               "unseen": (float(np.mean([metrics["per_class_f1"][d["names"][c]]
                                                         for c in unseen])) if unseen else None)}

    result = {"setting": args.setting, "run_dir": args.run_dir,
              "transport": args.transport,
              "episodes": {"train": len(train_eps), "val": len(val_eps)},
              "recon_train": recon_train, "recon_val": recon_val,
              "per_client": per_client}
    if per_client:
        grouped = {}
        for cid in per_client:
            g = data[cid].get("source_group") or source_of(cid)
            grouped.setdefault(g, []).append(cid)
        src = {}
        for g, cids in grouped.items():
            src[g] = {}
            for k in ("all", "seen", "unseen"):
                vals = [per_client[c][k] for c in cids
                        if per_client[c][k] is not None]
                src[g][k] = float(np.mean(vals)) if vals else None
        result["source"] = src
        result["source_macro"] = float(np.mean([v["all"] for v in src.values()]))
        result["source_macro_seen"] = float(np.mean([v["seen"] for v in src.values()]))
        unseen_vals = [v["unseen"] for v in src.values() if v["unseen"] is not None]
        result["source_macro_unseen"] = float(np.mean(unseen_vals)) if unseen_vals else None
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(result, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("transport=%s recon_train=%.4f recon_val=%.4f" %
          (args.transport, recon_train, recon_val))
    if per_client:
        unseen = result["source_macro_unseen"]
        print("source all=%.4f seen=%.4f unseen=%s" % (
            result["source_macro"], result["source_macro_seen"],
            "%.4f" % unseen if unseen is not None else "n/a"))
    print("saved", args.out)


def make_episode_missing(target_cid, cls, data, parents, normal_index, base=None):
    """Episode for a locally missing class: never a Normal class."""
    if int(cls) == int(normal_index):
        return None
    d = data[target_cid]
    peers = [p for p in data if p != target_cid and data[p]["names"] == d["names"]]
    tset = set(d["seen"])
    donors, tokens = [], []
    donor_shared, target_shared, donor_proto = [], [], []
    for p in peers:
        pd = data[p]
        if cls not in pd["seen"]:
            continue
        shared = sorted(tset & set(pd["seen"]))
        if not shared:
            continue
        x_donor = torch.stack([pd["mu"][s] for s in shared]).to(d["mu"].device)
        y_target = torch.stack([d["mu"][s] for s in shared]).to(d["mu"].device)
        s_t = y_target.mean(0)
        s_d = x_donor.mean(0)
        delta = s_t - s_d
        pn = parents[target_cid].get(0, torch.zeros_like(s_t))
        pf = parents[target_cid].get(1, torch.zeros_like(s_t))
        pdn = parents[p].get(0, torch.zeros_like(s_t))
        pdf = parents[p].get(1, torch.zeros_like(s_t))
        blocks = _unit_blocks([pd["mu"][cls], s_t, s_d, delta, pn, pf, pdn, pdf])
        tok = torch.cat(blocks + [
            torch.tensor([math.log1p(len(shared)), math.log1p(len(pd["seen"]))],
                         device=s_t.device)])
        tokens.append(tok); donors.append(pd["mu"][cls])
        donor_shared.append(x_donor); target_shared.append(y_target)
        donor_proto.append(pd["mu"][cls])
    if not donors:
        return None
    mean_donor = F.normalize(torch.stack(donors).mean(0).unsqueeze(0), dim=1).squeeze(0)
    if base is not None:
        mean_donor = F.normalize(base.to(mean_donor.device).unsqueeze(0), dim=1).squeeze(0)
    return {"tokens": torch.stack(tokens, 0),
            "mean_donor": mean_donor,
            "target": None, "target_cid": target_cid, "cls": int(cls),
            "source": source_of(target_cid, data),
            "donor_shared": donor_shared, "target_shared": target_shared,
            "donor_proto": donor_proto}


if __name__ == "__main__":
    main()
