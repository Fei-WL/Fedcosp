"""ACPP-lite reader: FedSC+groupBN representation + distributional unseen readout.

No federated retraining.  It loads an existing FedSC+groupBN checkpoint,
re-calibrates the local fine head exactly like the paper protocol, then replaces
the unseen readout with a distributional donor score (point / vMF / diagonal
Gaussian / Mahalanobis), keeping the seen path on the private fine head.

Usage:
  python -m scripts.analysis.acpp_lite_reader --config ... --setting Setting1_M_clean \
    --run-dir outputs/v2/rebuild_20261204/fedsc_M_s1 --out .../lite_M_s1.json \
    --device cuda:0 --reader gaussian
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from data_provider.federated_data import load_config  # noqa: E402
from federated.metrics import multiclass_metrics  # noqa: E402
from scripts.analysis.head_finetune import embed, macro  # noqa: E402
import scripts.analysis.head_finetune as hf  # noqa: E402
from v2.pipeline import build_experiment, load_state  # noqa: E402

GROUPS = {"CWRU": ["Client1", "Client2", "Client3", "Client4"],
          "SEU": ["Client5", "Client6"],
          "SDUST": ["Client7", "Client8", "Client9"],
          "HUST": ["Client10", "Client11", "Client12", "Client13", "Client14"]}


def group_of(cid):
    for g, cids in GROUPS.items():
        if cid in cids:
            return g
    return "?"


def fit_stats(feats, labels, K, shrink=0.1):
    mu = torch.zeros(K, feats.shape[1])
    var = torch.zeros(K)
    global_var = feats.var(dim=0, unbiased=False).mean().clamp_min(1e-4)
    for c in range(K):
        pos = labels == c
        if int(pos.sum()) == 0:
            continue
        f = feats[pos]
        mu[c] = f.mean(0)
        var[c] = f.var(dim=0, unbiased=False).mean()
    var = (1.0 - shrink) * var + shrink * global_var
    var = var.clamp_min(1e-5)
    return mu, var


def score_batch(z, mu, var, reader):
    if reader == "point":
        return (F.normalize(z, dim=1) @ F.normalize(mu, dim=1).t())
    # diagonal Gaussian log likelihood; higher is better
    diff = z.unsqueeze(1) - mu.unsqueeze(0)          # [N,K,D]
    s = -0.5 * ((diff ** 2) / var.view(1, -1, 1) + torch.log(var).view(1, -1, 1)).sum(-1)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--setting", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--reader", default="gaussian",
                    choices=["point", "gaussian"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device)
    hf.device = device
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

    after = {}
    for cid in sorted(loaders):
        m = client_models[cid]
        ftr, ytr, _ = embed(m, loaders[cid]["train"])
        fva, yva, lva = embed(m, loaders[cid]["val"])
        fte, yte, lte = embed(m, loaders[cid]["test"])
        # Same head-only calibration as the paper protocol.
        params = [p for n, p in m.named_parameters() if n.startswith("fine_head")]
        for p in m.parameters():
            p.requires_grad = False
        for p in params:
            p.requires_grad = True
        opt = torch.optim.Adam(params, lr=args.lr)
        best_state, best_val = None, -1.0
        for _epoch in range(args.epochs):
            m.eval()
            for x, y, _s, mask in loaders[cid]["train"]:
                x, y, mask = x.to(device), y.reshape(-1).long().to(device), mask.to(device)
                loss = F.cross_entropy(m(x, mask)["fine_logits"], y)
                opt.zero_grad()
                loss.backward()
                opt.step()
            _, yv, lv = embed(m, loaders[cid]["val"])
            v = macro(yv.numpy(), lv.argmax(1).numpy(),
                      sorted(set(yv.numpy().tolist())))
            if v > best_val:
                best_val = v
                best_state = {n: p.detach().clone() for n, p in m.named_parameters()
                              if n.startswith("fine_head")}
        with torch.no_grad():
            for n, p in m.named_parameters():
                if n in best_state:
                    p.copy_(best_state[n])
        _, _, lte = embed(m, loaders[cid]["test"])
        _, _, lva = embed(m, loaders[cid]["val"])
        names = list(loaders[cid]["train"].dataset.class_names)
        desc_path = os.path.dirname(loaders[cid]["train"].dataset.inputs_path)
        import json as _json
        desc = _json.load(open(os.path.join(desc_path, "desc.json"), encoding="utf-8"))
        seen = [int(c) for c in (desc.get("seen_class_ids") or list(range(len(names))))]
        after[cid] = dict(ftr=ftr, ytr=ytr, fva=fva, yva=yva, lva=lva,
                          fte=fte, yte=yte, lte=lte, names=names, seen=seen)

    per_client = {}
    for cid in sorted(after):
        d = after[cid]
        K = len(d["names"])
        seen = set(d["seen"])
        unseen = [c for c in range(K) if c not in seen]
        # seen head scores
        head_te = d["lte"].clone()
        mask = torch.full_like(head_te, -1e9)
        mask[:, list(seen)] = 0.0
        head_pred = (head_te + mask).argmax(1).numpy()
        # local seen prototypes + donor unseen stats
        mu, var = fit_stats(d["ftr"], d["ytr"], K)
        peers = [p for p in after if p != cid and after[p]["names"] == d["names"]]
        for c in unseen:
            vals, vlists = [], []
            for p in peers:
                pos = after[p]["ytr"] == c
                if int(pos.sum()) > 0:
                    f = after[p]["ftr"][pos]
                    vals.append(f.mean(0))
                    vlists.append(f.var(dim=0, unbiased=False).mean().clamp_min(1e-5))
            if vals:
                mu[c] = torch.stack(vals).mean(0)
                var[c] = torch.stack(vlists).mean()
        mu = mu.to(device)
        var = var.to(device)
        # threshold on val (seen samples): unseen donor score vs seen head score
        seen_ids = sorted(seen)
        fva = d["fva"].to(device)
        zva = F.normalize(fva, dim=1)
        s_seen_va = d["lva"].clone()
        mask_va = torch.full_like(s_seen_va, -1e9)
        mask_va[:, seen_ids] = 0.0
        s_seen_va = (s_seen_va + mask_va).max(1).values
        un_va = score_batch(fva, mu, var, args.reader)
        if unseen:
            s_un_va = un_va[:, unseen].max(1).values
        else:
            s_un_va = torch.full_like(s_seen_va, -1e9)
        # For point reader, compare cosine; for Gaussian, compare log-likelihood.
        s_un_va = s_un_va.to(s_seen_va.device)
        thr = float(torch.quantile((s_un_va - s_seen_va), 0.95))
        fte = d["fte"].to(device)
        s_seen_te = d["lte"].clone()
        mask_te = torch.full_like(s_seen_te, -1e9)
        mask_te[:, seen_ids] = 0.0
        s_seen_te = (s_seen_te + mask_te).max(1).values
        un_scores = score_batch(fte, mu, var, args.reader)
        if unseen:
            s_un_te = un_scores[:, unseen].max(1).values
        else:
            s_un_te = torch.full_like(s_seen_te, -1e9).to(device)
        s_seen_te = s_seen_te.to(s_un_te.device)
        route = ((s_un_te - s_seen_te) > thr).detach().cpu().numpy()
        pred = head_pred.copy()
        if unseen:
            un_pred = np.array(unseen)[un_scores[:, unseen].argmax(1).detach().cpu().numpy()]
            pred[route] = un_pred[route]
        y = d["yte"].numpy()
        per_client[cid] = {
            "all": macro(y, pred, list(range(K))),
            "seen": macro(y, pred, seen_ids),
            "unseen": macro(y, pred, unseen) if unseen else None,
            "route": int(route.sum()),
            "n": int(len(y)),
        }

    src = {}
    for g, cids in GROUPS.items():
        cids = [c for c in cids if c in per_client]
        if not cids:
            continue
        src[g] = {k: float(np.mean([per_client[c][k] for c in cids]))
                  for k in ("all", "seen", "unseen")}
    result = {"setting": args.setting, "run_dir": args.run_dir,
              "reader": args.reader, "per_client": per_client,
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
