"""leave-one-visible-class-out 路由阈值校准（post-hoc，无重训）。

对每个客户端：从本地可见类 V 中轮流留出一个类 u 当作 pseudo-unseen，
用其余可见类构造 seen 原型、用 peer 的 u 类原型构造 donor，
在本地 VAL 的 u 类样本上评估 pseudo-unseen F1、在 VAL 其余类上评估 seen F1；
选择使 H(seen, pseudo-unseen) 最大的阈值（或 fpr），再用于真实 TEST unseen 路由。
"""

import argparse
import itertools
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
    ap.add_argument("--max-fpr", type=float, default=0.6)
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
        data[cid] = dict(ftr=ftr, ytr=ytr, fva=fva, yva=yva, lva=lva, fte=fte, yte=yte, lte=lte,
                         names=list(loaders[cid]["train"].dataset.class_names))
    fpr_grid = np.linspace(0.0, args.max_fpr, 13)
    results = {}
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
        visible = sorted(means)
        peers = [p for p in data if p != cid and tuple(data[p]["names"]) == tuple(e["names"])]
        peer_means = {}
        for p in peers:
            pm = {}
            for c in range(K):
                pos = data[p]["ytr"] == c
                if pos.any():
                    pm[c] = data[p]["ftr"][pos].mean(0)
            peer_means[p] = pm
        # LOO 选 fpr
        best_fpr, best_score = 0.05, -1.0
        for fpr in fpr_grid:
            scores = []
            for u in visible:
                seen_loo = [c for c in visible if c != u]
                donor_u = [pm[u] for pm in peer_means.values() if u in pm]
                if not donor_u:
                    continue
                seen_mat = F.normalize(torch.stack([means[c] for c in seen_loo]), dim=1).to(device)
                donor_v = F.normalize(torch.stack(donor_u).mean(0).unsqueeze(0), dim=1).to(device)
                fva = F.normalize(e["fva"].to(device), dim=1)
                s_seen = (fva @ seen_mat.t()).max(dim=1).values
                s_un = (fva @ donor_v.t()).squeeze(1)
                gap = (s_un - s_seen).cpu().numpy()
                thr = float(np.quantile(gap, 1 - fpr))
                route = gap > thr
                mva = torch.full_like(e["lva"], -1e9); mva[:, seen_loo] = 0.0
                head = (e["lva"] + mva).argmax(dim=1).numpy()
                y = e["yva"].numpy()
                pred = head.copy()
                pred[route] = u
                seen_f1 = macro(y, pred, seen_loo)
                un_f1 = f1(y, pred, u)
                scores.append((seen_f1, un_f1))
            if scores:
                h = float(np.mean([2 * a * b / (a + b + 1e-8) for a, b in scores]))
                if h > best_score:
                    best_score, best_fpr = h, fpr
        results[cid] = best_fpr
    # 用选出的 fpr 在 TEST 上评估真实 missing class
    print("== %s ==" % args.run_dir)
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
        fpr = results[cid]
        thr = float(np.quantile(gap_va, 1 - fpr))
        s_seen = (fte @ seen_mat.t()).max(dim=1).values
        dscore = fte @ donor_mat.t()
        route = (dscore.max(dim=1).values - s_seen).cpu().numpy() > thr
        pred = head_te.copy()
        pred[route] = np.array(dkeys)[dscore.argmax(dim=1).cpu().numpy()[route]]
        y = e["yte"].numpy()
        un_mask = np.isin(y, unseen)
        print("  %s loo_fpr=%.2f seen=%.3f unseen=%.3f route_recall=%.2f post_acc=%s"
              % (cid, fpr, macro(y, pred, seen),
                 macro(y, pred, unseen) if unseen else 0,
                 float(route[un_mask].mean()) if un_mask.any() else 0,
                 ("%.2f" % float((pred[un_mask][route[un_mask]] == y[un_mask][route[un_mask]]).mean()))
                 if un_mask.any() and route[un_mask].any() else "n/a"))


if __name__ == "__main__":
    main()
