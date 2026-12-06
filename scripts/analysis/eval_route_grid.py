"""在已有 checkpoint 上扫 ADPR 路由阈值（fpr），看 SEU seen/unseen 的 trade-off。"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_provider.federated_data import load_config
from v2.pipeline import build_experiment, load_state


def f1(y, p, c):
    tp = int(((p == c) & (y == c)).sum()); fp = int(((p == c) & (y != c)).sum())
    fn = int(((p != c) & (y == c)).sum())
    return 2.0 * tp / (2 * tp + fp + fn) if tp else 0.0


def macro(y, p, classes):
    return float(np.mean([f1(y, p, c) for c in classes])) if classes else 0.0


@torch.no_grad()
def embed(model, loader, device):
    model.eval(); feats, labels, logits = [], [], []
    for x, y, _s, mask in loader:
        x, mask = x.to(device), mask.to(device)
        out = model(x, mask)
        f = (model.embed_prototype(x, mask)
             if hasattr(model, "embed_prototype") else out["shared_embedding"])
        feats.append(f.cpu()); labels.append(y.reshape(-1).long()); logits.append(out["fine_logits"].cpu())
    return torch.cat(feats), torch.cat(labels), torch.cat(logits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--setting", default="Setting1_M_clean")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--clients", default="Client5,Client6")
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = torch.device(args.device)
    loaders, client_models, device, _ = build_experiment(cfg, setting=args.setting, device_spec=str(device))
    ckpt = torch.load(os.path.join(REPO, args.run_dir, "best.pt"), map_location="cpu", weights_only=False)
    data = {}
    for cid in sorted(loaders):
        m = client_models[cid].to(device)
        st = ckpt["clients"][cid]
        load_state(m, st["shared"]); load_state(m, st["private"])
        ftr, ytr, _ = embed(m, loaders[cid]["train"], device)
        fva, yva, lva = embed(m, loaders[cid]["val"], device)
        fte, yte, lte = embed(m, loaders[cid]["test"], device)
        data[cid] = dict(ftr=ftr, ytr=ytr, fva=fva, lva=lva, fte=fte, yte=yte, lte=lte,
                         names=list(loaders[cid]["train"].dataset.class_names))
    fprs = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
    out = []
    for cid in args.clients.split(","):
        cid = cid.strip()
        if cid not in data:
            continue
        e = data[cid]; K = len(e["names"])
        means = {}
        for c in range(K):
            pos = e["ytr"] == c
            if pos.any():
                means[c] = e["ftr"][pos].mean(0)
        seen = sorted(means); unseen = [c for c in range(K) if c not in means]
        peers = [p for p in data if p != cid and tuple(data[p]["names"]) == tuple(e["names"])]
        donor = {}
        for c in unseen:
            for p in peers:
                pos = data[p]["ytr"] == c
                if pos.any():
                    donor[c] = data[p]["ftr"][pos].mean(0); break
        seen_mat = F.normalize(torch.stack([means[c] for c in seen]), dim=1).to(device)
        dkeys = sorted(donor)
        donor_mat = F.normalize(torch.stack([donor[c] for c in dkeys]), dim=1).to(device)
        mva = torch.full_like(e["lva"], -1e9); mva[:, seen] = 0.0
        mte = torch.full_like(e["lte"], -1e9); mte[:, seen] = 0.0
        head_te = (e["lte"] + mte).argmax(dim=1).numpy()
        fva = F.normalize(e["fva"].to(device), dim=1); fte = F.normalize(e["fte"].to(device), dim=1)
        gap_va = ((fva @ donor_mat.t()).max(dim=1).values - (fva @ seen_mat.t()).max(dim=1).values).cpu().numpy()
        s_seen_te = (fte @ seen_mat.t()).max(dim=1).values
        dscore = fte @ donor_mat.t()
        gap_te = (dscore.max(dim=1).values - s_seen_te).cpu().numpy()
        y = e["yte"].numpy(); un_mask = np.isin(y, unseen)
        for fpr in fprs:
            thr = float(np.quantile(gap_va, 1 - fpr))
            route = gap_te > thr
            pred = head_te.copy()
            pred[route] = np.array(dkeys)[dscore.argmax(dim=1).cpu().numpy()[route]]
            out.append((cid, fpr, macro(y, pred, seen),
                        macro(y, pred, unseen) if unseen else None,
                        float(route[un_mask].mean()) if un_mask.any() else None,
                        float((pred[un_mask][route[un_mask]] == y[un_mask][route[un_mask]]).mean())
                        if un_mask.any() and route[un_mask].any() else None))
    print("== %s ==" % args.run_dir)
    for cid in sorted(set(r[0] for r in out)):
        rows = [r for r in out if r[0] == cid]
        print(" ", cid, " ".join("fpr%.2f:seen%.3f/unseen%.3f/rec%.2f" %
                                 (r[1], r[2], r[3] or 0, r[4] or 0) for r in rows))


if __name__ == "__main__":
    main()
