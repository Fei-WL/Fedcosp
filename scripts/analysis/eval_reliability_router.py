"""Gate B：可靠性感知路由（post-hoc 评估，不重训）。

在同一 checkpoint 上比较：
  V0: 全局 margin + fprq5（当前 ADPR 基线）
  V1: per-seen-class 阈值（margin）
  V2: 标准化证据比 R = (s_un - s_seen)/sqrt(var_un + var_seen + eps)，per-class 阈值
  V3: V2 + 多 donor 一致性门控
  V4: V2 + top-2 unseen 距离比门控

用法：
  python -m scripts.analysis.eval_reliability_router \
    --config configs/v2/setting1_local.json --setting Setting1_M_clean \
    --run-dir outputs/v2/setting1_m_clean/clonly_main_w03 \
    --out outputs/v2/setting1_m_clean/clonly_main_w03_router.json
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
    vals = [f1(y, p, c) for c in classes]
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


def quantile_threshold(values, q=0.95):
    if len(values) == 0:
        return float("inf")
    return float(np.quantile(values, q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--setting", default="Setting1_M_clean")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fpr", type=float, default=0.05,
                    help="seen 误路由率上限（用于阈值校准）")
    ap.add_argument("--consistency-thr", type=float, default=0.5)
    ap.add_argument("--top2-margin", type=float, default=0.05)
    args = ap.parse_args()

    cfg = load_config(args.config)
    global device
    device = torch.device(args.device if args.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    loaders, client_models, device, shared_dim = build_experiment(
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

    variants = ["v0_global_margin", "v1_perclass_margin", "v2_normalized",
                "v3_normalized_consistency", "v4_normalized_top2"]
    rows = {v: {} for v in variants}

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
        dkeys = sorted(donor_lists)
        seen_mat = F.normalize(torch.stack([means[c] for c in seen]), dim=1).to(device)
        donor_agg = []
        donor_cons = []
        for c in dkeys:
            donors = donor_lists[c]
            w = torch.tensor([w for _p, w in donors], dtype=torch.float32)
            mat = torch.stack([p for p, _w in donors], 0)
            agg = (mat * w.unsqueeze(1)).sum(0) / w.sum().clamp_min(1e-8)
            donor_agg.append(F.normalize(agg.unsqueeze(0), dim=1).squeeze(0).to(device))
            matn = F.normalize(mat, dim=1)
            if len(donors) >= 2:
                sims = matn @ matn.t()
                n = len(donors)
                vals = [float(sims[i, j]) for i in range(n) for j in range(i + 1, n)]
                donor_cons.append(float(np.mean(vals)))
            else:
                donor_cons.append(1.0)  # 单 donor 不做一致性门控
        donor_mat = F.normalize(torch.stack(donor_agg), dim=1)
        donor_cons = torch.tensor(donor_cons, dtype=torch.float32)

        def scores(feat):
            z = F.normalize(feat.to(device), dim=1)
            sc = z @ seen_mat.t()
            dc = z @ donor_mat.t()
            s_seen = sc.max(dim=1).values
            top2 = dc.topk(min(2, dc.shape[1]), dim=1).values
            s_un = dc.max(dim=1).values
            return sc, dc, s_seen, s_un, top2

        # 方差：seen 用本地样本对自身类原型的 1-cos 均值；unseen 用 donor 间 1-cos 均值
        var_seen_vals = []
        for c in seen:
            pos = e["ytr"] == c
            if pos.any():
                z = F.normalize(e["ftr"][pos].to(device), dim=1)
                p = F.normalize(means[c].unsqueeze(0), dim=1).to(device)
                var_seen_vals.append(float((1.0 - (z @ p.t()).squeeze(1)).mean()))
        var_seen = max(1e-4, float(np.mean(var_seen_vals)) if var_seen_vals else 1e-4)
        var_un = (1.0 - donor_cons).clamp_min(1e-4)

        sc_va, dc_va, s_seen_va, s_un_va, top2_va = scores(e["fva"])
        sc_te, dc_te, s_seen_te, s_un_te, top2_te = scores(e["fte"])
        def masked_head(logits):
            mask = torch.full_like(logits, -1e9)
            mask[:, seen] = 0.0
            return (logits + mask).argmax(dim=1).numpy()
        head_va = masked_head(e["lva"])
        head_te = masked_head(e["lte"])
        y = e["yte"].numpy()
        un_mask = np.isin(y, unseen)

        # 每个 seen 类的校准阈值
        def per_class_thr(values, z_thr, head_pred, seen_ids):
            thr = {}
            for c in seen_ids:
                mask = head_pred == c
                if mask.sum() >= 20:
                    thr[c] = quantile_threshold(values[mask], 1.0 - args.fpr)
            global_thr = quantile_threshold(values, 1.0 - args.fpr)
            return thr, global_thr

        # V0: 全局 margin + fprq5
        margin_va = (s_un_va - s_seen_va).cpu().numpy()
        margin_te = (s_un_te - s_seen_te).cpu().numpy()
        g_thr = quantile_threshold(margin_va, 1.0 - args.fpr)
        route0 = margin_te > g_thr

        # V1: per-class margin 阈值
        thr_m, g_m = per_class_thr(margin_va, None, head_va, seen)
        thr_arr = np.array([thr_m.get(int(h), g_m) for h in head_te])
        route1 = margin_te > thr_arr

        # V2: 标准化证据比 R
        var_seen_va = torch.full_like(s_seen_va, var_seen)
        # winning unseen 的 donor 方差
        win_un_va = dc_va.argmax(dim=1)
        win_un_te = dc_te.argmax(dim=1)
        v_un_va = var_un[win_un_va.cpu()].to(device)
        v_un_te = var_un[win_un_te.cpu()].to(device)
        denom_va = torch.sqrt(v_un_va + var_seen_va + 1e-6)
        denom_te = torch.sqrt(v_un_te + torch.full_like(s_seen_te, var_seen) + 1e-6)
        R_va = ((s_un_va - s_seen_va) / denom_va).cpu().numpy()
        R_te = ((s_un_te - s_seen_te) / denom_te).cpu().numpy()
        thr_R, g_R = per_class_thr(R_va, None, head_va, seen)
        thr_R_arr = np.array([thr_R.get(int(h), g_R) for h in head_te])
        route2 = R_te > thr_R_arr

        # V3: V2 + donor 一致性
        cons_te = donor_cons[win_un_te.cpu()].numpy()
        route3 = route2 & (cons_te >= args.consistency_thr)

        # V4: V2 + top-2 unseen margin
        if top2_te.shape[1] >= 2:
            gap_te = (top2_te[:, 0] - top2_te[:, 1]).cpu().numpy()
            gap_va = (top2_va[:, 0] - top2_va[:, 1]).cpu().numpy()
            g_gap = quantile_threshold(gap_va, 1.0 - args.fpr)
            route4 = route2 & (gap_te >= max(g_gap, args.top2_margin))
        else:
            route4 = route2

        un_pred = np.array(dkeys)[win_un_te.cpu().numpy()]
        for vname, route in (("v0_global_margin", route0), ("v1_perclass_margin", route1),
                             ("v2_normalized", route2), ("v3_normalized_consistency", route3),
                             ("v4_normalized_top2", route4)):
            pred = head_te.copy()
            pred[route] = un_pred[route]
            rows[vname][cid] = {
                "all": macro(y, pred, list(range(K))),
                "seen": macro(y[~un_mask], pred[~un_mask], seen),
                "unseen": macro(y[un_mask], pred[un_mask], unseen) if unseen else None,
                "route_unseen": float(route[un_mask].mean()) if un_mask.any() else None,
                "misroute_seen": float(route[~un_mask].mean()) if (~un_mask).any() else None,
                "acc_routed_unseen": (float((pred[un_mask & route] == y[un_mask & route]).mean())
                                      if (un_mask & route).any() else None),
                "group": group_of(cid),
            }

    summary = {}
    for v in variants:
        per = {cid: r for cid, r in rows[v].items() if r is not None}
        if not per:
            continue
        agg = {k: [] for k in ("all", "seen", "unseen")}
        for r in per.values():
            for k in agg:
                if r.get(k) is not None:
                    agg[k].append(r[k])
        # source-macro
        src = {}
        for g in GROUPS:
            cids = [cid for cid in per if group_of(cid) == g]
            if not cids:
                continue
            src[g] = {k: float(np.mean([per[c][k] for c in cids if per[c].get(k) is not None]))
                      for k in ("all", "seen", "unseen") if any(per[c].get(k) is not None for c in cids)}
        summary[v] = {
            "client_mean": {k: round(float(np.mean(v2)), 4) for k, v2 in agg.items() if v2},
            "source_macro": {k: round(float(np.mean([src[g][k] for g in src if k in src[g]])), 4)
                             for k in ("all", "seen", "unseen") if any(k in src[g] for g in src)},
            "source": {g: {k: round(v2, 4) for k, v2 in vals.items()} for g, vals in src.items()},
            "sdust_unseen": (round(float(np.mean([per[c]["unseen"] for c in per
                                                 if group_of(c) == "SDUST"
                                                 and per[c]["unseen"] is not None])), 4)
                             if any(group_of(c) == "SDUST" for c in per) else None),
            "route_unseen": round(float(np.mean([per[c]["route_unseen"] for c in per
                                                if per[c]["route_unseen"] is not None])), 4),
            "misroute_seen": round(float(np.mean([per[c]["misroute_seen"] for c in per
                                                 if per[c]["misroute_seen"] is not None])), 4),
        }

    print("== %s ==" % args.setting)
    for v in variants:
        if v not in summary:
            continue
        s = summary[v]
        print("%-26s src all=%.4f seen=%.4f unseen=%.4f | client all=%.4f | SDUST unseen=%s | route=%.3f misroute=%.3f"
              % (v, s["source_macro"]["all"], s["source_macro"]["seen"],
                 s["source_macro"]["unseen"], s["client_mean"]["all"],
                 s["sdust_unseen"], s["route_unseen"], s["misroute_seen"]))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "per_client": rows,
                       "config": {"fpr": args.fpr, "consistency_thr": args.consistency_thr,
                                  "top2_margin": args.top2_margin}}, f,
                      ensure_ascii=False, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
