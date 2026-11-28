"""P2：原型载体与路由分数的后处理改进（零重训）。

三条改进：
  1) 差分空间原型：q̂_diff = α·γ̄·d + Σ ā·s（去掉 q_N）；本地 seen 侧用 δ_c = q_c − q_N；
     路由 r(x) = max_unseen cos(δ(x), δ̂_u) − max_seen cos(δ(x), δ_c_local)。
  2) 路由分数融合：r_fused = r_diff + β·r_full（全空间 margin），β 网格。
  3) donor + motif 混合载体：δ̂_hybrid = normalize(δ_donor + λ·unit(δ_motif))，λ 网格。

对照：diff_direct（donor 差分）、diff_target（oracle 上界）、full_motif（原 P1c 口径）。
指标：all/seen/unseen、路由 AUROC、误路由率、跨客户端 Δ_proto（原型一致性）。
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data_provider.federated_data import load_config  # noqa: E402
from data_provider.federated_dataset import load_client_desc  # noqa: E402
from v2.motif_module import (PersistentMotifBank, ot_cost, sinkhorn_with_dustbin,
                             two_level_decompose, unit_rows)
from v2.pipeline import build_experiment, load_state  # noqa: E402

M_GRID = np.round(np.arange(-0.6, 0.6001, 0.02), 3)
BETAS = (0.0, 0.25, 0.5, 1.0)
LAMBDAS = (0.0, 0.25, 0.5, 1.0)


def macro_f1(y, pred, classes):
    vals = []
    for c in classes:
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        den = 2 * tp + fp + fn
        vals.append(2.0 * tp / den if den else float("nan"))
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def auroc(scores, labels):
    labels = np.asarray(labels, bool)
    s = np.asarray(scores, float)
    pos, neg = s[labels], s[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


@torch.no_grad()
def embed_and_logits(model, loader, device):
    model.eval()
    feats, logits, labels = [], [], []
    for inputs, local_y, _sem, mask in loader:
        inputs, mask = inputs.to(device), mask.to(device)
        out = model(inputs, mask)
        feat = (model.embed_prototype(inputs, mask)
                if hasattr(model, "embed_prototype") else model.embed(inputs, mask)[0])
        feats.append(feat.cpu())
        logits.append(out["fine_logits"].cpu())
        labels.append(local_y.reshape(-1).long())
    return torch.cat(feats, 0), torch.cat(logits, 0), torch.cat(labels, 0)


@torch.no_grad()
def embed_only(model, loader, device):
    model.eval()
    feats, labels = [], []
    for inputs, local_y, _sem, mask in loader:
        inputs, mask = inputs.to(device), mask.to(device)
        feat = (model.embed_prototype(inputs, mask)
                if hasattr(model, "embed_prototype") else model.embed(inputs, mask)[0])
        feats.append(feat.cpu())
        labels.append(local_y.reshape(-1).long())
    return torch.cat(feats, 0), torch.cat(labels, 0)


def class_means(feat, labels, K):
    means, ids, counts = [], [], []
    for c in range(K):
        pos = labels == c
        n = int(pos.sum())
        if n == 0:
            continue
        means.append(feat[pos].mean(dim=0))
        ids.append(c)
        counts.append(n)
    return torch.stack(means), ids, torch.tensor(counts, dtype=torch.float32)


def group_label(key):
    if any("0.2" in n for n in key):
        return "SDUST"
    if any("Medium" in n for n in key):
        return "HUST"
    if any(n == "Health" for n in key):
        return "SEU"
    return "CWRU"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--setting", default=None)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--col-ratio", type=float, default=0.3)
    ap.add_argument("--eps", type=float, default=0.03)
    ap.add_argument("--top-k", type=int, default=2)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device if args.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    loaders, client_models, device, shared_dim = build_experiment(
        cfg, setting=args.setting, device_spec=str(device))
    ckpt = torch.load(os.path.join(args.run_dir, "best.pt"), map_location="cpu",
                      weights_only=False)
    mcfg = ckpt.get("config_effective", {}).get("motif") or {}
    bank = PersistentMotifBank(shared_dim, int(mcfg.get("num_slots", 16)), seed=0)
    if ckpt.get("motif") is not None:
        bank.load_state_dict(ckpt["motif"])
    slots = unit_rows(bank.slots.to(device))

    def comp_of(residual):
        comp = sinkhorn_with_dustbin(ot_cost(residual, slots), col_ratio=args.col_ratio,
                                     eps=args.eps, iters=10)
        if args.top_k and args.top_k < comp.shape[1]:
            vals, idx = torch.topk(comp, args.top_k, dim=1)
            sp = torch.zeros_like(comp)
            sp.scatter_(1, idx, vals)
            comp = sp / sp.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return comp

    data, groups = {}, {}
    for cid in sorted(loaders):
        model = client_models[cid].to(device)
        st = ckpt["clients"][cid]
        load_state(model, st["shared"])
        load_state(model, st["private"])
        desc = load_client_desc(os.path.dirname(loaders[cid]["train"].dataset.inputs_path))
        K = len(desc["class_names"])
        ftr, ytr = embed_only(model, loaders[cid]["train"], device)
        fva, lva, yva = embed_and_logits(model, loaders[cid]["val"], device)
        fte, lte, yte = embed_and_logits(model, loaders[cid]["test"], device)
        means, ids, counts = class_means(ftr, ytr, K)
        d = two_level_decompose(means, ids, counts, 0)
        e = {"desc": desc, "K": K, "fva": fva, "lva": lva, "yva": yva,
             "fte": fte, "lte": lte, "yte": yte,
             "means": dict(zip(ids, [m.clone() for m in means])),
             "counts": dict(zip(ids, [int(c) for c in counts])),
             "seen": set(desc.get("seen_class_ids") or list(range(K)))}
        if d is not None:
            e.update({"normal": d["normal"], "dir": d["d"],
                      "gamma": dict(zip(d["fault_ids"], [float(v) for v in d["gamma"]])),
                      "comp": dict(zip(d["fault_ids"], comp_of(d["residual"])))})
        data[cid] = e
        groups.setdefault(tuple(desc["class_names"]), []).append(cid)

    def peers_of(cid):
        return [p for p in groups[tuple(data[cid]["desc"]["class_names"])] if p != cid]

    def peer_mix(cid, cls):
        """peer 的 (full 均值, 差分均值, a 均值, gamma 均值, 权重和)。"""
        full = torch.zeros(shared_dim)
        diff = torch.zeros(shared_dim)
        a = torch.zeros(bank.num_slots)
        g, w = 0.0, 0.0
        for p in peers_of(cid):
            if cls not in data[p].get("comp", {}):
                continue
            wj = float(data[p]["counts"].get(cls, 1))
            full = full + wj * data[p]["means"][cls]
            diff = diff + wj * (data[p]["means"][cls] - data[p]["normal"])
            a = a + wj * data[p]["comp"][cls].cpu()
            g += wj * data[p]["gamma"][cls]
            w += wj
        if w <= 0:
            return None
        return {"full": full / w, "diff": diff / w, "a": a / w, "gamma": g / w}

    def alpha_of(cid):
        ratios = []
        for c in data[cid].get("comp", {}):
            mix = peer_mix(cid, c)
            if mix is not None and abs(mix["gamma"]) > 1e-6:
                ratios.append(float(data[cid]["gamma"][c]) / mix["gamma"])
        return float(np.median(ratios)) if ratios else 1.0

    def motif_diff(cid, cls, alpha=None):
        mix = peer_mix(cid, cls)
        if mix is None:
            return None
        alpha = alpha_of(cid) if alpha is None else alpha
        return (alpha * mix["gamma"] * data[cid]["dir"].to(device)
                + mix["a"].to(device) @ slots)

    def own_delta(cid, cls):
        return data[cid]["means"][cls] - data[cid]["normal"]

    # ---------- 原型构建 ----------
    def unseen_proto(cid, cls, variant):
        """返回 (space, proto)；space ∈ {full,diff,None}。"""
        space = "diff" if (variant.startswith("diff_") or
                           (variant.startswith("hybrid"))) else "full"
        if variant.endswith("target"):
            pos = torch.where(data[cid]["yte"] == cls)[0]
            if len(pos) < 4:
                return None, None
            half = len(pos) // 2
            m = data[cid]["fte"][pos[:half]].mean(dim=0)
            return space, (m - data[cid]["normal"] if space == "diff" else m).to(device)
        mix = peer_mix(cid, cls)
        if mix is None:
            return None, None
        motif_d = motif_diff(cid, cls)                     # 差分合成（无 q_N）
        motif_full = data[cid]["normal"].to(device) + motif_d
        donor = mix["diff"].to(device) if space == "diff" else mix["full"].to(device)
        if variant.endswith("direct"):
            proto = donor
        elif variant.startswith("hybrid") or variant.startswith("fhybrid"):
            lam = float(variant.split("hybrid")[1]) / 100.0
            base = motif_d if space == "diff" else motif_full
            proto = donor + lam * unit_rows(base.unsqueeze(0)).squeeze(0)
        else:
            proto = motif_d if space == "diff" else motif_full
        return space, unit_rows(proto.unsqueeze(0)).squeeze(0).to(device)

    def local_seen_proto(cid):
        e = data[cid]
        seen = sorted(e["seen"])
        full = torch.stack([e["means"][c].to(device) for c in seen])
        diff = unit_rows(torch.stack([(e["means"][c] - e["normal"]).to(device)
                                      for c in seen]))
        return {"full": unit_rows(full), "diff": diff}, seen

    # 伪未见 fold 的 proto（VAL 上用 target 时取前半）
    def fold_proto(cid, cls, variant):
        if variant in ("diff_target", "full_target"):
            e = data[cid]
            pos = torch.where(e["yva"] == cls)[0]
            if len(pos) < 4:
                return None
            half = len(pos) // 2
            m = e["fva"][pos[:half]].mean(dim=0)
            space = "diff" if variant.startswith("diff") else "full"
            return (m - e["normal"] if space == "diff" else m).to(device), space
        space, proto = unseen_proto(cid, cls, variant)
        return (proto, space) if proto is not None else None

    # ---------- 路由评测 ----------
    rows = {}
    for cid in sorted(data):
        e = data[cid]
        y = e["yte"].numpy()
        seen = sorted(e["seen"])
        unseen = [c for c in range(e["K"]) if c not in e["seen"]]
        lproto, seen_keys = local_seen_proto(cid)
        local_cos = {sp: unit_rows(e["fte"].to(device)) @ lproto[sp].t()
                     for sp in ("full", "diff")}
        head_pred_all = e["lte"].argmax(dim=1).numpy()
        head_mask = torch.full_like(e["lte"], -1e9)
        head_mask[:, seen] = 0.0
        head_pred = (e["lte"] + head_mask).argmax(dim=1).numpy()
        # 预计算各 variant 的 unseen 原型与余弦
        variants = ["diff_motif", "diff_direct", "diff_target", "full_motif",
                    "full_direct", "full_target", "hybrid50", "fhybrid50",
                    "fhybrid100"]
        pre = {}
        for v in variants:
            protos, spaces = {}, None
            for c in unseen:
                sp, p = unseen_proto(cid, c, v)
                if p is None:
                    continue
                protos[c], spaces = p, sp
            if not protos:
                continue
            keys = sorted(protos)
            mat = torch.stack([protos[c] for c in keys])
            cos = unit_rows(e["fte"].to(device)) @ unit_rows(mat).t()
            pre[v] = {"keys": keys, "cos": cos, "space": spaces}
        # fold 校准 m（balanced acc）
        def calibrate(v):
            folds = []
            for holdout in [c for c in seen if c != 0]:
                fp = fold_proto(cid, holdout, v)
                if fp is None:
                    continue
                proto, space = fp
                other = [c for c in seen if c != holdout]
                lp = local_seen_proto(cid)[0][space][[seen.index(c) for c in other]]
                seen_cos = unit_rows(e["fva"].to(device)) @ unit_rows(lp).t()
                un_cos = (unit_rows(e["fva"].to(device))
                          @ unit_rows(proto.unsqueeze(0)).t()).squeeze(1)
                r = un_cos - seen_cos.max(dim=1).values
                yy = e["yva"].numpy()
                lab = yy == holdout
                best = None
                for m in M_GRID:
                    pred = r.cpu().numpy() > m
                    if lab.sum() == 0 or (~lab).sum() == 0:
                        continue
                    tpr = float((pred & lab).sum()) / float(lab.sum())
                    tnr = float((~pred & ~lab).sum()) / float((~lab).sum())
                    bacc = 0.5 * (tpr + tnr)
                    if best is None or bacc > best[1]:
                        best = (float(m), bacc)
                if best:
                    folds.append(best[0])
            return float(np.median(folds)) if folds else 0.0

        def apply_variant(v, extra=None):
            info = pre[v]
            keys, cos = info["keys"], info["cos"]
            space = info["space"]
            r = cos.max(dim=1).values - local_cos[space].max(dim=1).values
            r = r.cpu().numpy()
            if extra is not None:
                r = r + extra
            m = calib_map[v]
            route = r > m
            pred = head_pred.copy()
            un_pred = np.array(keys)[cos.argmax(dim=1).cpu().numpy()]
            pred[route] = un_pred[route]
            lab = np.isin(y, unseen)
            return pred, r, lab, m

        calib_map = {v: calibrate(v) for v in pre}
        # 全空间 margin（用于融合）
        r_full = None
        if "full_motif" in pre:
            info = pre["full_motif"]
            r_full = (info["cos"].max(dim=1).values
                      - local_cos["full"].max(dim=1).values).cpu().numpy()
        out = {}
        for v in pre:
            pred, r, lab, m = apply_variant(v)
            if v.endswith("target"):
                keep = np.ones(len(y), bool)
                for c in unseen:
                    pos = np.where(y == c)[0]
                    if len(pos) >= 4:
                        keep[pos[:len(pos) // 2]] = False
                yev, pev, rev, lev = y[keep], pred[keep], r[keep], lab[keep]
            else:
                yev, pev, rev, lev = y, pred, r, lab
            out[v] = {"all": round(macro_f1(yev, pev, list(range(e["K"]))), 4),
                      "seen": round(macro_f1(yev, pev, seen), 4),
                      "unseen": (round(macro_f1(yev, pev, unseen), 4)
                                 if unseen else None),
                      "m": round(m, 3),
                      "auroc": round(auroc(rev, lev), 4) if not np.isnan(auroc(rev, lev)) else None}
            if v == "diff_motif" and r_full is not None:
                for beta in BETAS[1:]:
                    rf = r + beta * r_full
                    route = rf > m
                    pred2 = head_pred.copy()
                    un_pred = np.array(pre[v]["keys"])[pre[v]["cos"].argmax(dim=1).cpu().numpy()]
                    pred2[route] = un_pred[route]
                    out["fuse%d" % int(beta * 100)] = {
                        "all": round(macro_f1(y, pred2, list(range(e["K"]))), 4),
                        "seen": round(macro_f1(y, pred2, seen), 4),
                        "unseen": (round(macro_f1(y, pred2, unseen), 4)
                                   if unseen else None),
                        "auroc": round(auroc(rf, lab), 4),
                        "m": round(m, 3), "beta": beta}
        rows[cid] = {"rows": out, "group": group_label(tuple(e["desc"]["class_names"])),
                     "n_seen": len(seen), "n_unseen": len(unseen)}

    names = ["diff_motif", "diff_direct", "diff_target", "full_motif",
             "full_direct", "full_target", "hybrid50", "fhybrid50",
             "fhybrid100", "fuse25", "fuse50", "fuse100"]
    summary, group_summary = {}, {}
    for name in names:
        vals = {k: [] for k in ("all", "seen", "unseen", "auroc")}
        for cid, r in rows.items():
            v = r["rows"].get(name)
            if not v:
                continue
            for k in vals:
                if v.get(k) is not None:
                    vals[k].append(v[k])
        if vals["all"]:
            summary[name] = {k: round(float(np.mean(v)), 4) for k, v in vals.items() if v}
    for g in sorted(set(r["group"] for r in rows.values())):
        group_summary[g] = {}
        for name in names:
            vals = {k: [] for k in ("all", "seen", "unseen")}
            for cid, r in rows.items():
                if r["group"] != g:
                    continue
                v = r["rows"].get(name)
                if not v:
                    continue
                for k in vals:
                    if v.get(k) is not None:
                        vals[k].append(v[k])
            if vals["all"]:
                group_summary[g][name] = {k: round(float(np.mean(v)), 4)
                                          for k, v in vals.items() if v}
    print("== P2 summary (client mean) ==")
    for name, s in summary.items():
        print("%-12s all=%s seen=%s unseen=%s auroc=%s" % (
            name, s.get("all"), s.get("seen"), s.get("unseen"), s.get("auroc")))
    print("== per group ==")
    for g, agg in group_summary.items():
        print(g)
        for name, s in agg.items():
            print("  %-12s all=%s seen=%s unseen=%s" % (name, s.get("all"), s.get("seen"), s.get("unseen")))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "per_group": group_summary,
                       "per_client": rows,
                       "note": "差分空间原型 + 路由融合 + hybrid donor/motif；target 仅诊断"},
                      f, ensure_ascii=False, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
