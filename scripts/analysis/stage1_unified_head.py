"""Stage 1: unified cosine head + virtual-feature calibration.

Loads an existing FedSC+groupBN checkpoint, freezes the backbone/private adapter,
computes seen-class means and diagonal variances, completes missing classes from
within-group donors, samples virtual features for missing classes, and trains a
single unified cosine classifier over all K classes (no ADPR hard routing).

Usage:
  python -m scripts.analysis.stage1_unified_head --config ... --setting Setting1_M_clean \
    --run-dir outputs/v2/rebuild_20261204/fedsc_M_s1 --out .../stage1_M_s1.json \
    --device cuda:0
"""
import argparse
import json
import os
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
from v2.pipeline import build_experiment, load_state  # noqa: E402

GROUPS = {"CWRU": ["Client1", "Client2", "Client3", "Client4"],
          "SEU": ["Client5", "Client6"],
          "SDUST": ["Client7", "Client8", "Client9"],
          "HUST": ["Client10", "Client11", "Client12", "Client13", "Client14"]}


@torch.no_grad()
def extract(model, loader, device):
    model.eval()
    feats, labels = [], []
    for x, y, _s, mask in loader:
        x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        # Prototypes must live in the shared/prototype space, not the
        # client-private adapter space; otherwise donor/target prototypes are
        # not comparable across clients.
        if hasattr(model, "embed_prototype"):
            f = model.embed_prototype(x, mask)
        else:
            h = model.backbone(x, mask)
            f = model.shared_projection(h)
        feats.append(f.detach())
        labels.append(y.reshape(-1).long())
    return torch.cat(feats), torch.cat(labels)


def class_stats(feat, y, K, shrink=0.1):
    D = feat.shape[1]
    mu = torch.zeros(K, D, device=feat.device)
    var = torch.zeros(K, device=feat.device)
    global_var = feat.var(dim=0, unbiased=False).mean().clamp_min(1e-4)
    seen = []
    for c in range(K):
        pos = y == c
        n = int(pos.sum())
        if n > 0:
            f = feat[pos]
            mu[c] = f.mean(0)
            var[c] = f.var(dim=0, unbiased=False).mean().clamp_min(1e-6)
            seen.append(c)
    var = (1 - shrink) * var + shrink * global_var
    var = var.clamp_min(1e-5)
    return mu, var, seen, global_var


def train_unified_head(feat, y, mu, var, seen, unseen, virtual_per_class=64,
                       epochs=10, lr=1e-3, scale=10.0, virtual_weight=1.0,
                       transport="donor", seed=0):
    device = feat.device
    y = y.to(device)
    K, D = mu.shape
    torch.manual_seed(seed)
    W = nn.Parameter(mu.clone())
    opt = torch.optim.Adam([W], lr=lr)
    # virtual features for missing classes
    if unseen:
        g = torch.Generator().manual_seed(seed)
        vf, vy = [], []
        for c in unseen:
            std = var[c].sqrt()
            noise = torch.randn(virtual_per_class, D, generator=g).to(device)
            z = mu[c].unsqueeze(0) + std * noise
            vf.append(z)
            vy.append(torch.full((virtual_per_class,), c, dtype=torch.long))
        vf = torch.cat(vf, 0).to(device)
        vy = torch.cat(vy, 0).to(device)
    else:
        vf, vy = None, None
    seen_mask = torch.zeros(K, dtype=torch.bool, device=device)
    for c in seen:
        seen_mask[c] = True
    for _epoch in range(epochs):
        perm = torch.randperm(feat.shape[0], device=device)
        for start in range(0, feat.shape[0], 128):
            idx = perm[start:start + 128]
            xb = F.normalize(feat[idx], dim=1)
            logits = scale * xb @ F.normalize(W, dim=1).t()
            loss = F.cross_entropy(logits, y[idx])
            if vf is not None and virtual_weight > 0:
                logits_v = scale * F.normalize(vf, dim=1) @ F.normalize(W, dim=1).t()
                loss = loss + virtual_weight * F.cross_entropy(logits_v, vy)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return W.detach()


@torch.no_grad()
def evaluate_head(model, loader, W, scale, device, class_names):
    feats, labels = extract(model, loader, device)
    logits = scale * F.normalize(feats, dim=1) @ F.normalize(W, dim=1).t()
    pred = logits.argmax(1).cpu().numpy()
    y = labels.numpy()
    return multiclass_metrics(y, torch.softmax(logits, 1).cpu().numpy(),
                              class_names=class_names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--setting", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--scale", type=float, default=10.0)
    ap.add_argument("--virtual-per-class", type=int, default=64)
    ap.add_argument("--transport", default="donor", choices=["donor", "delta"])
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device)
    loaders, client_models, device, _ = build_experiment(
        cfg, setting=args.setting, device_spec=str(device))
    ckpt = torch.load(os.path.join(REPO, args.run_dir, "best.pt"),
                      map_location="cpu", weights_only=False)
    for cid in sorted(loaders):
        m = client_models[cid]
        st = ckpt["clients"][cid]
        load_state(m, st["shared"])
        load_state(m, st["private"])
        m.to(device)
        for p in m.parameters():
            p.requires_grad = False

    data = {}
    for cid in sorted(loaders):
        m = client_models[cid]
        ftr, ytr = extract(m, loaders[cid]["train"], device)
        fva, yva = extract(m, loaders[cid]["val"], device)
        fte, yte = extract(m, loaders[cid]["test"], device)
        names = list(loaders[cid]["train"].dataset.class_names)
        desc = load_client_desc(os.path.dirname(loaders[cid]["train"].dataset.inputs_path))
        seen = [int(c) for c in (desc.get("seen_class_ids") or list(range(len(names))))]
        data[cid] = dict(ftr=ftr, ytr=ytr, fva=fva, yva=yva, fte=fte, yte=yte,
                         names=names, seen=seen)

    per_client = {}
    for cid in sorted(data):
        d = data[cid]
        K = len(d["names"])
        seen = d["seen"]
        unseen = [c for c in range(K) if c not in seen]
        mu, var, seen_found, global_var = class_stats(d["ftr"], d["ytr"], K)
        peers = [p for p in data if p != cid and data[p]["names"] == d["names"]]
        for c in unseen:
            vals, vvars = [], []
            for p in peers:
                pos = data[p]["ytr"] == c
                if int(pos.sum()) > 0:
                    f = data[p]["ftr"][pos]
                    vals.append(f.mean(0))
                    vvars.append(f.var(dim=0, unbiased=False).mean().clamp_min(1e-6))
            if vals:
                mu[c] = torch.stack(vals).mean(0)
                var[c] = torch.stack(vvars).mean()
            else:
                # fallback: mean of global seen statistics
                mu[c] = torch.stack([mu[s] for s in seen]).mean(0)
                var[c] = global_var
        # optional first-order domain offset on donor prototypes
        if args.transport == "delta":
            for c in unseen:
                vals = []
                for p in peers:
                    if not (data[p]["ytr"] == c).any():
                        continue
                    shared = [s for s in seen if (data[p]["ytr"] == s).any()]
                    if shared:
                        delta = torch.stack([
                            mu[s] - data[p]["ftr"][data[p]["ytr"] == s].mean(0)
                            for s in shared if (data[p]["ytr"] == s).any()
                        ]).mean(0)
                        vals.append(data[p]["ftr"][data[p]["ytr"] == c].mean(0) + delta)
                if vals:
                    mu[c] = torch.stack(vals).mean(0)
        W = train_unified_head(d["ftr"], d["ytr"], mu, var, seen, unseen,
                               virtual_per_class=args.virtual_per_class,
                               epochs=args.epochs, lr=args.lr, scale=args.scale,
                               transport=args.transport)
        metrics = evaluate_head(client_models[cid], loaders[cid]["test"],
                                W, args.scale, device, d["names"])
        per_client[cid] = {"all": metrics["macro_f1"],
                           "seen": float(np.mean([metrics["per_class_f1"][d["names"][c]]
                                                  for c in seen])),
                           "unseen": (float(np.mean([metrics["per_class_f1"][d["names"][c]]
                                                     for c in unseen])) if unseen else None),
                           "route": None, "n": len(d["yte"]),
                           "debug": {"unseen": unseen,
                                     "mu_norm": {str(c): float(mu[c].norm().item()) for c in unseen},
                                     "W_norm": {str(c): float(W[c].norm().item()) for c in unseen},
                                     "n_test": int(len(d["yte"]))}}

    src = {}
    for g, cids in GROUPS.items():
        cids = [c for c in cids if c in per_client]
        if cids:
            src[g] = {k: float(np.mean([per_client[c][k] for c in cids]))
                      for k in ("all", "seen", "unseen")}
    result = {"setting": args.setting, "run_dir": args.run_dir,
              "transport": args.transport, "per_client": per_client,
              "source": src,
              "source_macro": float(np.mean([v["all"] for v in src.values()])),
              "source_macro_seen": float(np.mean([v["seen"] for v in src.values()])),
              "source_macro_unseen": float(np.mean([v["unseen"] for v in src.values()]))}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(result, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("source all=%.4f seen=%.4f unseen=%.4f" % (
        result["source_macro"], result["source_macro_seen"], result["source_macro_unseen"]))
    print("saved", args.out)


if __name__ == "__main__":
    main()
