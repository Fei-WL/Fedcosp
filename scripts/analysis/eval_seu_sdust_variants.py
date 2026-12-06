"""SEU / SDUST 专项：donor 原型校正与多原型读出变体（post-hoc）。

变体：
  base         : counts 加权 donor 均值（当前）
  shift_b*     : p' = normalize(p + β*(local_domain_center - peer_domain_center))
  shrink_b*    : 单 donor 时向本地域中心收缩
  transport    : ridge 映射 peer visible -> local visible，补全 unseen
  donor_max    : 每个 donor 单独作为原型，取 max
  reliability  : 按 donor 与共识方向余弦加权

只用原 head 评估（unseen 不受影响）；输出按来源分组。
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
from v2.pipeline import build_experiment, load_state

GROUPS = {"CWRU": ["Client1", "Client2", "Client3", "Client4"],
          "SEU": ["Client5", "Client6"],
          "SDUST": ["Client7", "Client8", "Client9"],
          "HUST": ["Client10", "Client11", "Client12", "Client13", "Client14"]}


def group_of(cid):
    for g, cids in GROUPS.items():
        if cid in cids:
            return g
    return "?"


def f1(y, p, c):
    tp = int(((p == c) & (y == c)).sum()); fp = int(((p == c) & (y != c)).sum())
    fn = int(((p != c) & (y == c)).sum())
    return 2.0 * tp / (2 * tp + fp + fn) if tp else 0.0


def macro(y, p, classes):
    vals = [f1(y, p, c) for c in classes]
    return float(np.mean(vals)) if vals else 0.0


@torch.no_grad()
def embed(model, loader):
    model.eval(); feats, labels, logits = [], [], []
    for x, y, _s, mask in loader:
        x, mask = x.to(device), mask.to(device)
        out = model(x, mask)
        f = (model.embed_prototype(x, mask)
             if hasattr(model, "embed_prototype") else out["shared_embedding"])
        feats.append(f.cpu()); labels.append(y.reshape(-1).long())
        logits.append(out["fine_logits"].cpu())
    return torch.cat(feats), torch.cat(labels), torch.cat(logits)


def unit(x):
    return F.normalize(x, dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--setting", default="Setting1_M_clean")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fpr", type=float, default=0.05)
    ap.add_argument("--groups", default="SEU,SDUST")
    args = ap.parse_args()
    want = set(args.groups.split(","))

    cfg = load_config(args.config)
    global device
    device = torch.device(args.device if args.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    loaders, client_models, device, _ = build_experiment(
        cfg, setting=args.setting, device_spec=str(device))
    ckpt = torch.load(os.path.join(REPO, args.run_dir, "best.pt"),
                      map_location="cpu", weights_only=False)
    models = {}
    for cid in sorted(loaders):
        m = client_models[cid].to(device)
        st = ckpt["clients"][cid]
        load_state(m, st["shared"]); load_state(m, st["private"])
        models[cid] = m

    data = {}
    for cid in sorted(loaders):
        ftr, ytr, _ = embed(models[cid], loaders[cid]["train"])
        fva, yva, lva = embed(models[cid], loaders[cid]["val"])
        fte, yte, lte = embed(models[cid], loaders[cid]["test"])
        data[cid] = dict(ftr=ftr, ytr=ytr, fva=fva, yva=yva, lva=lva,
                         fte=fte, yte=yte, lte=lte,
                         names=list(loaders[cid]["train"].dataset.class_names))

    betas = (0.25, 0.5, 1.0)
    variants = ["base"]
    variants += ["shift_%.2f" % b for b in betas]
    variants += ["shrink_%.2f" % b for b in betas]
    variants += ["transport", "donor_max", "reliability"]
    results = {v: [] for v in variants}

    for cid in sorted(data):
        g = group_of(cid)
        if g not in want:
            continue
        e = data[cid]; names, K = e["names"], len(e["names"])
        means = {}
        for c in range(K):
            pos = e["ytr"] == c
            if pos.any():
                means[c] = e["ftr"][pos].mean(0)
        seen = sorted(means)
        unseen = [c for c in range(K) if c not in means]
        peers = [p for p in data if p != cid and tuple(data[p]["names"]) == tuple(names)]
        donor_lists = {}
        peer_means = {}
        for p in peers:
            for c in range(K):
                pos = data[p]["ytr"] == c
                if pos.any():
                    pm = data[p]["ftr"][pos].mean(0)
                    peer_means.setdefault(c, []).append((pm, float(pos.sum())))
        for c in unseen:
            if c in peer_means:
                donor_lists[c] = peer_means[c]
        if not donor_lists:
            continue
        dkeys = sorted(donor_lists)
        seen_mat = unit(torch.stack([means[c] for c in seen])).to(device)
        # baseline donor
        base = []
        for c in dkeys:
            mat = torch.stack([p for p, _w in donor_lists[c]], 0)
            w = torch.tensor([w for _p, w in donor_lists[c]])
            base.append(unit(((mat * w.unsqueeze(1)).sum(0) / w.sum().clamp_min(1e-8)).unsqueeze(0)).squeeze(0))
        base_mat = unit(torch.stack(base)).to(device)
        # 域中心差（用重叠的可见类）
        overlap = [c for c in seen if c in peer_means]
        shift = None
        if overlap:
            local_center = torch.stack([means[c] for c in overlap]).mean(0)
            peer_center = torch.stack([torch.stack([p for p, _w in peer_means[c]]).mean(0)
                                       for c in overlap]).mean(0)
            shift = (local_center - peer_center).to(device)
        delta = {}
        for b in betas:
            if shift is not None:
                delta["shift_%.2f" % b] = unit(torch.stack([
                    F.normalize((d.to(device) + b * shift).unsqueeze(0), dim=1).squeeze(0)
                    for d in base]).to(device))
            else:
                delta["shift_%.2f" % b] = base_mat
        # shrink: 单 donor 时向本地域中心收缩
        local_center = unit(torch.stack([means[c] for c in seen]).mean(0, keepdim=True)).squeeze(0).to(device)
        for b in betas:
            shr = []
            for i, c in enumerate(dkeys):
                if len(donor_lists[c]) == 1:
                    p = b * base_mat[i] + (1 - b) * local_center
                    shr.append(unit(p.unsqueeze(0)).squeeze(0))
                else:
                    shr.append(base_mat[i])
            delta["shrink_%.2f" % b] = unit(torch.stack(shr))
        # transport
        if shift is not None and len(overlap) >= 2:
            X = torch.stack([torch.stack([p for p, _w in peer_means[c]]).mean(0)
                             for c in overlap]).to(device)
            Y = torch.stack([means[c] for c in overlap]).to(device)
            Xc = X - X.mean(0, keepdim=True); Yc = Y - Y.mean(0, keepdim=True)
            lam = 1.0
            T = torch.linalg.solve(Xc.t() @ Xc + lam * torch.eye(X.shape[1], device=device),
                                   Xc.t() @ Yc)
            trans = []
            for i, c in enumerate(dkeys):
                p = (base_mat[i] - X.mean(0)) @ T + Y.mean(0)
                trans.append(unit(p.unsqueeze(0)).squeeze(0))
            delta["transport"] = unit(torch.stack(trans))
        else:
            delta["transport"] = base_mat
        # donor_max / reliability 矩阵
        dm_protos, dm_cls = [], []
        for ci, c in enumerate(dkeys):
            for p, _w in donor_lists[c]:
                dm_protos.append(unit(p.unsqueeze(0)).squeeze(0)); dm_cls.append(ci)
        dm_mat = unit(torch.stack(dm_protos)).to(device)
        dm_cls = torch.tensor(dm_cls, device=device)
        rel = []
        for c in dkeys:
            mat = unit(torch.stack([p for p, _w in donor_lists[c]], 0))
            w = torch.tensor([w for _p, w in donor_lists[c]], dtype=torch.float32)
            cons = unit(((mat * w.unsqueeze(1)).sum(0) / w.sum().clamp_min(1e-8)).unsqueeze(0)).squeeze(0)
            kappa = (mat @ cons).clamp_min(0.0)
            agg = (torch.stack([p for p, _w in donor_lists[c]]) * (w * kappa).unsqueeze(1)).sum(0) / \
                  (w * kappa).sum().clamp_min(1e-8)
            rel.append(unit(agg.unsqueeze(0)).squeeze(0))
        delta["reliability"] = unit(torch.stack(rel)).to(device)
        delta["base"] = base_mat

        def masked_head(logits):
            mask = torch.full_like(logits, -1e9); mask[:, seen] = 0.0
            return (logits + mask).argmax(dim=1).numpy()

        head_va = masked_head(e["lva"]); head_te = masked_head(e["lte"])
        fva = unit(e["fva"].to(device)); fte = unit(e["fte"].to(device))
        y = e["yte"].numpy()
        un_mask = np.isin(y, unseen)
        for v in variants:
            if v == "donor_max":
                d_va = fva @ dm_mat.t(); s_un_va = d_va.max(dim=1).values
                d_te = fte @ dm_mat.t(); s_un_te = d_te.max(dim=1).values
                pred_cls_te = dm_cls[d_te.argmax(dim=1)]
            else:
                m = delta[v]
                s_un_va = (fva @ m.t()).max(dim=1).values
                d_te = fte @ m.t(); s_un_te = d_te.max(dim=1).values
                pred_cls_te = d_te.argmax(dim=1)
            s_seen_va = (fva @ seen_mat.t()).max(dim=1).values
            s_seen_te = (fte @ seen_mat.t()).max(dim=1).values
            thr = float(np.quantile((s_un_va - s_seen_va).cpu().numpy(), 1 - args.fpr))
            route = (s_un_te - s_seen_te).cpu().numpy() > thr
            pred = head_te.copy()
            pred[route] = np.array(dkeys)[pred_cls_te.cpu().numpy()[route]]
            results[v].append({"cid": cid, "group": g,
                               "all": macro(y, pred, list(range(K))),
                               "seen": macro(y, pred, seen),
                               "unseen": macro(y, pred, unseen) if unseen else None,
                               "route_unseen": float(route[un_mask].mean()) if un_mask.any() else None})

    print("== %s (groups=%s) ==" % (args.run_dir, args.groups))
    for v in variants:
        per = results[v]
        if not per:
            continue
        src = {}
        for g in want:
            rows = [r for r in per if r["group"] == g]
            if not rows:
                continue
            src[g] = {k: float(np.mean([r[k] for r in rows]))
                      for k in ("all", "seen", "unseen") if any(r[k] is not None for r in rows)}
        line = "  %-12s" % v
        for g in sorted(src):
            s = src[g]
            line += " %s: all=%.3f seen=%.3f unseen=%s |" % (
                g, s["all"], s["seen"], ("%.3f" % s["unseen"]) if "unseen" in s else "n/a")
        print(line)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump({"variants": variants, "per_client": results, "args": vars(args)},
                  open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
