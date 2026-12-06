"""Step1 诊断：单 donor（SEU）崩坏的机制审计。

对每个 seed 输出 C5/C6 的：
  seen/unseen F1、路由召回、路由后 unseen 准确率、
  unseen 样本到 donor 原型余弦（均值/负比例）、
  共享可见类跨端原型余弦、BN running 统计跨端距离、
  donor 原型与本地域中心余弦。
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


def bn_distance(m1, m2):
    ds_mean, ds_var = [], []
    for (n1, mod1), (n2, mod2) in zip(m1.named_modules(), m2.named_modules()):
        if n1 != n2 or not isinstance(mod1, nn.modules.batchnorm._BatchNorm):
            continue
        if mod1.running_mean is None or mod2.running_mean is None:
            continue
        ds_mean.append(float((mod1.running_mean - mod2.running_mean).norm()))
        v1 = mod1.running_var.clamp_min(1e-8); v2 = mod2.running_var.clamp_min(1e-8)
        ds_var.append(float((torch.log(v1) - torch.log(v2)).abs().mean()))
    return (float(np.mean(ds_mean)) if ds_mean else 0.0,
            float(np.mean(ds_var)) if ds_var else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--setting", default="Setting1_M_clean")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--clients", default="Client5,Client6")
    ap.add_argument("--fpr", type=float, default=0.05)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device if args.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    loaders, client_models, device, _ = build_experiment(
        cfg, setting=args.setting, device_spec=str(device))
    ckpt = torch.load(os.path.join(REPO, args.run_dir, "best.pt"),
                      map_location="cpu", weights_only=False)
    models, data = {}, {}
    for cid in sorted(loaders):
        m = client_models[cid].to(device)
        st = ckpt["clients"][cid]
        load_state(m, st["shared"]); load_state(m, st["private"])
        models[cid] = m
        ftr, ytr, _ = embed(m, loaders[cid]["train"], device)
        fva, yva, lva = embed(m, loaders[cid]["val"], device)
        fte, yte, lte = embed(m, loaders[cid]["test"], device)
        data[cid] = dict(ftr=ftr, ytr=ytr, fva=fva, lva=lva, fte=fte, yte=yte, lte=lte,
                         names=list(loaders[cid]["train"].dataset.class_names))

    rows = []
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
        seen = sorted(means)
        unseen = [c for c in range(K) if c not in means]
        peers = [p for p in data if p != cid and tuple(data[p]["names"]) == tuple(e["names"])]
        donor = {}
        for c in unseen:
            for p in peers:
                pos = data[p]["ytr"] == c
                if pos.any():
                    donor[c] = data[p]["ftr"][pos].mean(0)
                    break
        seen_mat = F.normalize(torch.stack([means[c] for c in seen]), dim=1).to(device)
        dkeys = sorted(donor)
        donor_mat = F.normalize(torch.stack([donor[c] for c in dkeys]), dim=1).to(device)
        mask_va = torch.full_like(e["lva"], -1e9); mask_va[:, seen] = 0.0
        head_va = (e["lva"] + mask_va).argmax(dim=1).numpy()
        mask_te = torch.full_like(e["lte"], -1e9); mask_te[:, seen] = 0.0
        head_te = (e["lte"] + mask_te).argmax(dim=1).numpy()
        fva = F.normalize(e["fva"].to(device), dim=1)
        fte = F.normalize(e["fte"].to(device), dim=1)
        s_seen_va = (fva @ seen_mat.t()).max(dim=1).values
        s_un_va = (fva @ donor_mat.t()).max(dim=1).values
        thr = float(np.quantile((s_un_va - s_seen_va).cpu().numpy(), 1 - args.fpr))
        s_seen_te = (fte @ seen_mat.t()).max(dim=1).values
        dscore = fte @ donor_mat.t()
        s_un_te = dscore.max(dim=1).values
        route = (s_un_te - s_seen_te).cpu().numpy() > thr
        pred = head_te.copy()
        if dkeys:
            pred[route] = np.array(dkeys)[dscore.argmax(dim=1).cpu().numpy()[route]]
        y = e["yte"].numpy()
        un_mask = np.isin(y, unseen)
        # unseen sample to its true donor prototype cosine
        if unseen and dkeys:
            idx = {c: i for i, c in enumerate(dkeys)}
            cos_true = []
            for j in np.where(un_mask)[0]:
                c = int(y[j])
                if c in idx:
                    cos_true.append(float(fte[j] @ donor_mat[idx[c]]))
            cos_true = np.array(cos_true) if cos_true else np.array([np.nan])
        else:
            cos_true = np.array([np.nan])
        # shared-class cross-client cosine
        shared_cos = []
        for c in seen:
            for p in peers:
                pos = data[p]["ytr"] == c
                if pos.any():
                    a = F.normalize(means[c].unsqueeze(0), dim=1)
                    b = F.normalize(data[p]["ftr"][pos].mean(0).unsqueeze(0), dim=1)
                    shared_cos.append(float((a @ b.t()).item()))
        # donor vs local domain centroid
        dom_center = F.normalize(torch.stack([means[c] for c in seen]).mean(0).unsqueeze(0),
                                 dim=1).to(device)
        donor_cos = [float((dom_center @ donor_mat[i].unsqueeze(0).t()).item()) for i in range(len(dkeys))]
        bn_mean, bn_var = bn_distance(models[cid], models[peers[0]]) if peers else (0.0, 0.0)
        rows.append(dict(
            client=cid, seen_f1=macro(y, pred, seen),
            unseen_f1=macro(y, pred, unseen) if unseen else None,
            route_recall=float(route[un_mask].mean()) if un_mask.any() else None,
            post_route_acc=float((pred[un_mask][route[un_mask]] == y[un_mask][route[un_mask]]).mean())
            if un_mask.any() and route[un_mask].any() else None,
            cos_true_mean=float(np.nanmean(cos_true)),
            cos_neg_frac=float(np.nanmean(cos_true < 0)) if np.isfinite(cos_true).any() else None,
            shared_cos_mean=float(np.mean(shared_cos)) if shared_cos else None,
            shared_cos_min=float(np.min(shared_cos)) if shared_cos else None,
            donor_dom_cos=float(np.mean(donor_cos)) if donor_cos else None,
            bn_mean_dist=bn_mean, bn_var_dist=bn_var,
            unseen_classes=unseen))

    print("== %s ==" % args.run_dir)
    for r in rows:
        print("  %-8s seen=%.3f unseen=%s route_recall=%s post_acc=%s cos_true=%.3f neg=%.2f "
              "shared_cos=%.3f(min %.3f) donor_dom_cos=%.3f BN(dmean=%.2f dvar=%.3f)"
              % (r["client"], r["seen_f1"],
                 ("%.3f" % r["unseen_f1"]) if r["unseen_f1"] is not None else "n/a",
                 ("%.2f" % r["route_recall"]) if r["route_recall"] is not None else "n/a",
                 ("%.2f" % r["post_route_acc"]) if r["post_route_acc"] is not None else "n/a",
                 r["cos_true_mean"], r["cos_neg_frac"] if r["cos_neg_frac"] is not None else -1,
                 r["shared_cos_mean"] or 0, r["shared_cos_min"] or 0,
                 r["donor_dom_cos"] or 0, r["bn_mean_dist"], r["bn_var_dist"]))
    if args.out:
        json.dump(rows, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
