"""原型补全/可靠性读出变体（post-hoc，不重训）。

变体：
  base_mean       : donor 原型 counts 加权均值（当前）
  donor_max       : 多个 donor 原型取 max（多模态/多工况）
  reliability     : donor 原型按 cos 到共识加权
  shrink_single   : 单 donor 时向本地域中心收缩
  mean_var        : 均值+对角方差（Mahalanobis 距离分类）
  transport       : 用可见类学 ridge 映射 T: peer 原型 -> local 原型，补全 unseen
  transport_center: 中心化后再学 T

用法：
  python -m scripts.analysis.eval_proto_variants --config ... --setting Setting1_M_clean \
    --run-dir outputs/v2/setting1_m_clean/clonly_main_w02 \
    --out .../proto_variants.json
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
    tp = int(((p == c) & (y == c)).sum())
    fp = int(((p == c) & (y != c)).sum())
    fn = int(((p != c) & (y == c)).sum())
    return 2.0 * tp / (2 * tp + fp + fn) if tp else 0.0


def macro(y, p, classes):
    vals = [f1(y, p, c) for c in classes if c is not None]
    return float(np.mean(vals)) if vals else 0.0


@torch.no_grad()
def embed(model, loader):
    model.eval()
    feats, labels, logits = [], [], []
    for x, y, _s, mask in loader:
        x, mask = x.to(device), mask.to(device)
        out = model(x, mask)
        f = (model.embed_prototype(x, mask)
             if hasattr(model, "embed_prototype") else out["shared_embedding"])
        feats.append(f.cpu())
        labels.append(y.reshape(-1).long())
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
    ap.add_argument("--shrink-alpha", type=float, default=0.8)
    ap.add_argument("--ridge", type=float, default=1.0)
    args = ap.parse_args()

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
        load_state(m, st["shared"])
        load_state(m, st["private"])
        models[cid] = m

    data = {}
    for cid in sorted(loaders):
        ftr, ytr, _ = embed(models[cid], loaders[cid]["train"])
        fva, yva, lva = embed(models[cid], loaders[cid]["val"])
        fte, yte, lte = embed(models[cid], loaders[cid]["test"])
        data[cid] = dict(ftr=ftr, ytr=ytr, fva=fva, yva=yva, lva=lva,
                         fte=fte, yte=yte, lte=lte,
                         names=list(loaders[cid]["train"].dataset.class_names))

    variants = ["base_mean", "donor_max", "reliability", "shrink_single",
                "mean_var", "transport", "transport_center"]
    rows = {v: {} for v in variants}

    def ridge_map(X, Y, lam):
        # X: [K,D] peer, Y: [K,D] local -> T: [D,D]
        Xc = X - X.mean(dim=0, keepdim=True)
        Yc = Y - Y.mean(dim=0, keepdim=True)
        D = X.shape[1]
        A = Xc.t() @ Xc + lam * torch.eye(D, device=X.device)
        B = Xc.t() @ Yc
        return torch.linalg.solve(A, B), X.mean(dim=0, keepdim=True), Y.mean(dim=0, keepdim=True)

    for cid in sorted(data):
        e = data[cid]
        names, K = e["names"], len(e["names"])
        means = {}
        for c in range(K):
            pos = e["ytr"] == c
            if pos.any():
                means[c] = e["ftr"][pos].mean(0)
        seen = sorted(means)
        unseen = [c for c in range(K) if c not in means]
        peers = [p for p in data if p != cid
                 and tuple(data[p]["names"]) == tuple(names)]
        donor_lists = {}
        for c in unseen:
            donors = []
            for p in peers:
                pos = data[p]["ytr"] == c
                if pos.any():
                    donors.append((data[p]["ftr"][pos].mean(0), float(pos.sum())))
            if donors:
                donor_lists[c] = donors
        if not donor_lists:
            for v in variants:
                rows[v][cid] = None
            continue

        seen_mat = unit(torch.stack([means[c] for c in seen])).to(device)
        dkeys = sorted(donor_lists)
        # 变体原型
        donor_mats = {}
        # base mean
        base = []
        for c in dkeys:
            donors = donor_lists[c]
            w = torch.tensor([w for _p, w in donors], dtype=torch.float32)
            mat = torch.stack([p for p, _w in donors], 0)
            agg = (mat * w.unsqueeze(1)).sum(0) / w.sum().clamp_min(1e-8)
            base.append(unit(agg.unsqueeze(0)).squeeze(0))
        donor_mats["base_mean"] = unit(torch.stack(base)).to(device)
        # reliability
        rel = []
        for c in dkeys:
            donors = donor_lists[c]
            mat = unit(torch.stack([p for p, _w in donors], 0))
            w = torch.tensor([w for _p, w in donors], dtype=torch.float32)
            cons = unit(((mat * w.unsqueeze(1)).sum(0) / w.sum().clamp_min(1e-8)).unsqueeze(0)).squeeze(0)
            kappa = (mat @ cons).clamp_min(0.0)
            agg = (torch.stack([p for p, _w in donors]) * (w * kappa).unsqueeze(1)).sum(0) / \
                  (w * kappa).sum().clamp_min(1e-8)
            rel.append(unit(agg.unsqueeze(0)).squeeze(0))
        donor_mats["reliability"] = unit(torch.stack(rel)).to(device)
        # shrink single
        local_center = unit(torch.stack([means[c] for c in seen]).mean(0, keepdim=True)).squeeze(0)
        shr = []
        for c in dkeys:
            donors = donor_lists[c]
            if len(donors) == 1:
                p = F.normalize(donors[0][0].unsqueeze(0), dim=1).squeeze(0)
                p = args.shrink_alpha * p + (1 - args.shrink_alpha) * local_center
            else:
                w = torch.tensor([w for _p, w in donors], dtype=torch.float32)
                p = (torch.stack([p for p, _w in donors]) * w.unsqueeze(1)).sum(0) / w.sum().clamp_min(1e-8)
            shr.append(unit(p.unsqueeze(0)).squeeze(0))
        donor_mats["shrink_single"] = unit(torch.stack(shr)).to(device)
        # transport
        vis = [c for c in seen]
        Xp = torch.stack([torch.stack([unit(data[p]["ftr"][data[p]["ytr"] == c].mean(0,
                                                                                  keepdim=True)).squeeze(0)
                                       for p in peers if (data[p]["ytr"] == c).any()])
                          for c in vis]) if False else None
        # 逐类取 peer 均值
        peer_means = {}
        for c in vis:
            vals = []
            for p in peers:
                pos = data[p]["ytr"] == c
                if pos.any():
                    vals.append(data[p]["ftr"][pos].mean(0))
            if vals:
                peer_means[c] = torch.stack(vals).mean(0)
        common = [c for c in vis if c in peer_means]
        if len(common) >= 2:
            X = torch.stack([peer_means[c] for c in common]).to(device)
            Y = torch.stack([means[c] for c in common]).to(device)
            T, xm, ym = ridge_map(X, Y, args.ridge)
            preds = []
            for c in dkeys:
                donors = donor_lists[c]
                w = torch.tensor([w for _p, w in donors], dtype=torch.float32)
                mat = torch.stack([p for p, _w in donors], 0).to(device)
                agg = (mat * w.unsqueeze(1).to(device)).sum(0) / w.sum().clamp_min(1e-8)
                p = ((agg - xm.squeeze(0)) @ T) + ym.squeeze(0)
                preds.append(unit(p.unsqueeze(0)).squeeze(0))
            donor_mats["transport"] = unit(torch.stack(preds))
            # centered transport: 先减各自域中心
            Xc = X - X.mean(0, keepdim=True)
            Yc = Y - Y.mean(0, keepdim=True)
            D = X.shape[1]
            Tc = torch.linalg.solve(Xc.t() @ Xc + args.ridge * torch.eye(D, device=device),
                                    Xc.t() @ Yc)
            preds = []
            for c in dkeys:
                donors = donor_lists[c]
                w = torch.tensor([w for _p, w in donors], dtype=torch.float32)
                mat = torch.stack([p for p, _w in donors], 0).to(device)
                agg = (mat * w.unsqueeze(1).to(device)).sum(0) / w.sum().clamp_min(1e-8)
                p = ((agg - X.mean(0)) @ Tc) + Y.mean(0)
                preds.append(unit(p.unsqueeze(0)).squeeze(0))
            donor_mats["transport_center"] = unit(torch.stack(preds))
        else:
            donor_mats["transport"] = donor_mats["base_mean"]
            donor_mats["transport_center"] = donor_mats["base_mean"]

        # donor_max: 每个 donor 一个原型
        dm_protos, dm_classes = [], []
        for ci, c in enumerate(dkeys):
            for p, _w in donor_lists[c]:
                dm_protos.append(unit(p.unsqueeze(0)).squeeze(0))
                dm_classes.append(ci)
        dm_mat = unit(torch.stack(dm_protos)).to(device)
        dm_cls = torch.tensor(dm_classes, device=device)

        # mean_var: 用 donor 的均值和方差
        mv_mu, mv_var = [], []
        for c in dkeys:
            mat = torch.stack([p for p, _w in donor_lists[c]], 0)
            mv_mu.append(mat.mean(0))
            if mat.shape[0] >= 2:
                mv_var.append(mat.var(0, unbiased=False))
            else:
                mv_var.append(torch.ones_like(mat[0]) * 0.01)
        mv_mu = unit(torch.stack(mv_mu).to(device))
        mv_var = torch.stack(mv_var).to(device) + 1e-4

        def scores(feat):
            z = unit(feat.to(device))
            sc = z @ seen_mat.t()
            s_seen = sc.max(dim=1).values
            res = {"s_seen": s_seen, "sc": sc}
            for v in variants:
                if v == "donor_max":
                    d = z @ dm_mat.t()
                    s_un = d.max(dim=1).values
                    pred_cls = dm_cls[d.argmax(dim=1)]
                    res[v] = (s_un, pred_cls)
                elif v == "mean_var":
                    diff = z.unsqueeze(1) - mv_mu.unsqueeze(0)
                    d = (diff * diff / mv_var.unsqueeze(0)).sum(dim=2) / z.shape[1]
                    s_un = -d.min(dim=1).values
                    pred_cls = d.argmin(dim=1)
                    res[v] = (s_un, pred_cls)
                else:
                    m = donor_mats[v]
                    d = z @ m.t()
                    s_un = d.max(dim=1).values
                    pred_cls = d.argmax(dim=1)
                    res[v] = (s_un, pred_cls)
            return res

        def masked_head(logits):
            mask = torch.full_like(logits, -1e9)
            mask[:, seen] = 0.0
            return (logits + mask).argmax(dim=1).numpy()

        head_va = masked_head(e["lva"])
        head_te = masked_head(e["lte"])
        va_scores = scores(e["fva"])
        te_scores = scores(e["fte"])
        y = e["yte"].numpy()
        for v in variants:
            s_un_va, _ = va_scores[v]
            s_un_te, pred_cls_te = te_scores[v]
            margin_va = (s_un_va - va_scores["s_seen"]).cpu().numpy()
            margin_te = (s_un_te - te_scores["s_seen"]).cpu().numpy()
            thr = float(np.quantile(margin_va, 1 - args.fpr))
            route = margin_te > thr
            pred = head_te.copy()
            pred[route] = np.array(dkeys)[pred_cls_te.cpu().numpy()[route]]
            rows[v][cid] = {
                "all": macro(y, pred, list(range(K))),
                "seen": macro(y, pred, seen),
                "unseen": macro(y, pred, unseen) if unseen else None,
                "route_unseen": float(route[np.isin(y, unseen)].mean()) if unseen else None,
                "misroute_seen": float(route[~np.isin(y, unseen)].mean()),
                "group": group_of(cid),
            }

    summary = {}
    for v in variants:
        per = {cid: r for cid, r in rows[v].items() if r}
        if not per:
            continue
        src = {}
        for g in GROUPS:
            cids = [cid for cid in per if group_of(cid) == g]
            if not cids:
                continue
            src[g] = {k: float(np.mean([per[c][k] for c in cids]))
                      for k in ("all", "seen", "unseen")}
        summary[v] = {
            "source_macro": {k: round(float(np.mean([src[g][k] for g in src])), 4)
                             for k in ("all", "seen", "unseen")},
            "source": {g: {k: round(v2, 4) for k, v2 in vals.items()} for g, vals in src.items()},
            "route_unseen": round(float(np.mean([per[c]["route_unseen"] for c in per
                                                 if per[c]["route_unseen"] is not None])), 4),
            "misroute_seen": round(float(np.mean([per[c]["misroute_seen"] for c in per])), 4),
        }

    print("== %s ==" % args.setting)
    for v in variants:
        if v not in summary:
            continue
        s = summary[v]
        print("%-18s src all=%.4f seen=%.4f unseen=%.4f | SEU=%s | SDUST=%s"
              % (v, s["source_macro"]["all"], s["source_macro"]["seen"],
                 s["source_macro"]["unseen"],
                 s["source"].get("SEU", {}).get("unseen"),
                 s["source"].get("SDUST", {}).get("unseen")))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump({"summary": summary, "per_client": rows,
                   "config": vars(args)}, open(args.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
