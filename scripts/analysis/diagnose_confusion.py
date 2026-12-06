"""SDUST confusion-matrix diagnostic on one run.

Reproduces the head-calibration + ADPR readout from head_finetune.py, but keeps
the full per-sample prediction so we can inspect confusion patterns.

Usage:
  python -m scripts.analysis.diagnose_confusion --config configs/v2/setting1_local.json \
    --setting Setting1_M_clean --run-dir outputs/v2/.../fedsc_gbn_M_s1 \
    --out outputs/.../diag.json --device cuda:0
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

from data_provider.federated_data import load_config
import scripts.analysis.head_finetune as hf
from scripts.analysis.head_finetune import embed, f1, macro
from v2.pipeline import build_experiment, load_state


def predict_full(data, cid, saved_protos=None):
    """Same as head_finetune.adpr_predict, but also returns the final pred."""
    e = data[cid]
    K = len(e["names"])
    means = {}
    for c in range(K):
        pos = e["ytr"] == c
        if pos.any():
            means[c] = e["ftr"][pos].mean(0)
    seen = sorted(means)
    unseen = [c for c in range(K) if c not in means]
    peers = [p for p in data if p != cid and tuple(data[p]["names"]) == tuple(e["names"])]
    donor = {}
    saved = (saved_protos or {}).get(tuple(e["names"]), {})
    for c in unseen:
        if c in saved:
            donor[c] = saved[c].float()
            continue
        vals, ws = [], []
        for p in peers:
            pos = data[p]["ytr"] == c
            if pos.any():
                vals.append(data[p]["ftr"][pos].mean(0))
                ws.append(float(pos.sum()))
        if vals:
            w = torch.tensor(ws)
            donor[c] = (torch.stack(vals) * w.unsqueeze(1)).sum(0) / w.sum()
    seen_mat = F.normalize(torch.stack([means[c] for c in seen]), dim=1).to(device)
    dkeys = sorted(donor)
    donor_mat = (F.normalize(torch.stack([donor[c] for c in dkeys]), dim=1).to(device)
                 if dkeys else None)
    head_va = e["lva"].clone()
    mask = torch.full_like(head_va, -1e9)
    mask[:, seen] = 0.0
    head_va = (head_va + mask).argmax(dim=1).numpy()
    fva = F.normalize(e["fva"].to(device), dim=1)
    s_seen_va = (fva @ seen_mat.t()).max(dim=1).values
    if donor_mat is not None:
        s_un_va = (fva @ donor_mat.t()).max(dim=1).values
        thr = float(np.quantile((s_un_va - s_seen_va).cpu().numpy(), 0.95))
    else:
        thr = 1e9

    head_te = e["lte"].clone()
    mask = torch.full_like(head_te, -1e9)
    mask[:, seen] = 0.0
    head_pred = (head_te + mask).argmax(dim=1).numpy()
    fte = F.normalize(e["fte"].to(device), dim=1)
    s_seen_te = (fte @ seen_mat.t()).max(dim=1).values
    pred = head_pred.copy()
    route = np.zeros(len(pred), dtype=bool)
    if donor_mat is not None:
        dc = fte @ donor_mat.t()
        s_un_te = dc.max(dim=1).values
        route = (s_un_te - s_seen_te).cpu().numpy() > thr
        if dkeys:
            pred[route] = np.array(dkeys)[dc.argmax(dim=1).cpu().numpy()[route]]
    y = e["yte"].numpy()
    return {"y": y, "pred": pred, "head_pred": head_pred, "route": route,
            "seen": seen, "unseen": unseen, "names": list(e["names"]),
            "all": macro(y, pred, list(range(K))),
            "seen_f1": macro(y, pred, seen),
            "unseen_f1": macro(y, pred, unseen) if unseen else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--setting", default="Setting1_M_clean")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clients", default="Client7,Client8,Client9")
    ap.add_argument("--use-saved-protos", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    global device
    device = torch.device(args.device)
    hf.device = device
    loaders, client_models, device, _ = build_experiment(
        cfg, setting=args.setting, device_spec=str(device))
    ckpt = torch.load(os.path.join(REPO, args.run_dir, "best.pt"),
                      map_location="cpu", weights_only=False)
    saved_protos = None
    if args.use_saved_protos and ckpt.get("protos") is not None:
        saved_protos = ckpt["protos"][0]

    models = {}
    for cid in sorted(loaders):
        m = client_models[cid].to(device)
        st = ckpt["clients"][cid]
        load_state(m, st["shared"])
        load_state(m, st["private"])
        models[cid] = m

    before_data, after_data = {}, {}
    for cid in sorted(loaders):
        m = models[cid]
        ftr, ytr, ltr = embed(m, loaders[cid]["train"])
        fva, yva, lva = embed(m, loaders[cid]["val"])
        fte, yte, lte = embed(m, loaders[cid]["test"])
        names = list(loaders[cid]["train"].dataset.class_names)
        before_data[cid] = dict(ftr=ftr, ytr=ytr, fva=fva, lva=lva,
                                fte=fte, lte=lte, yte=yte, names=names)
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
            fva2, yva2, lva2 = embed(m, loaders[cid]["val"])
            val_f1 = macro(yva2.numpy(), lva2.argmax(dim=1).numpy(),
                           sorted(set(yva2.numpy().tolist())))
            if val_f1 > best_val:
                best_val = val_f1
                best_state = {n: p.detach().clone() for n, p in m.named_parameters()
                              if n.startswith("fine_head")}
        with torch.no_grad():
            for n, p in m.named_parameters():
                if n in best_state:
                    p.copy_(best_state[n])
        _, _, lte_after = embed(m, loaders[cid]["test"])
        after_data[cid] = dict(ftr=ftr, ytr=ytr, fva=fva, lva=lva,
                               fte=fte, lte=lte_after, yte=yte, names=names)

    targets = [c.strip() for c in args.clients.split(",") if c.strip()]
    result = {"setting": args.setting, "run_dir": args.run_dir, "clients": {}}
    for cid in targets:
        r = predict_full(after_data, cid, saved_protos)
        K = len(r["names"])
        cm = np.bincount(r["y"] * K + r["pred"], minlength=K * K).reshape(K, K)
        result["clients"][cid] = {
            "class_names": r["names"],
            "labels": list(map(int, r["y"].tolist())),
            "pred": list(map(int, r["pred"].tolist())),
            "head_pred": list(map(int, r["head_pred"].tolist())),
            "route": list(map(int, r["route"].tolist())),
            "seen": r["seen"], "unseen": r["unseen"],
            "confusion": cm.tolist(),
            "all": r["all"], "seen_f1": r["seen_f1"], "unseen_f1": r["unseen_f1"],
        }
        unseen = r["unseen"]
        errs = {}
        for t, p in zip(r["y"], r["pred"]):
            if t in unseen and t != p:
                key = "%s->%s" % (r["names"][t], r["names"][p])
                errs[key] = errs.get(key, 0) + 1
        result["clients"][cid]["unseen_errors"] = errs
        print("%s unseen_f1=%.4f route=%d/%d top_errs=%s" % (
            cid, r["unseen_f1"], int(r["route"].sum()), len(r["route"]),
            sorted(errs.items(), key=lambda kv: -kv[1])[:5]))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(result, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
