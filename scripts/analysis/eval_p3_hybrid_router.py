"""P3-hybrid：多视角路由（零样本、纯后处理、不重训）。

路由分数 = 多个视角 margin 的标准化加权：
  r_v(x) = max_{u∈unseen} cos(h(x), q_u^v) − max_{c∈seen} cos(h(x), q_c^local)
  视角 v ∈ {motif, donor, hybrid, ood}：
    motif  : q_N + α·γ̄·d + Σ ā·s
    donor  : 同组其他客户端的真实类均值
    hybrid : normalize(donor + unit(motif))
    ood    : -max softmax(fine head)
权重/阈值在 VAL 上"留一可见故障类"伪未见 fold 校准：
  * 权重候选 = 可用视角的全部非空等权组合；
  * 阈值模式：balanced accuracy / seen 误路由 ≤5% / ≤10% 下最大化 unseen recall。
分类：seen → 本地 head（seen 内 argmax）；unseen → 指定视角原型 argmax。
"""

import argparse
import itertools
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

M_GRID = np.round(np.arange(-3.0, 3.0001, 0.05), 2)
VIEWS = ("motif", "donor", "hybrid", "ood")
THRESH_MODES = ("bacc", "fpr5", "fpr10")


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
    return float((pos[:, None] > neg[None, :]).mean()
                 + 0.5 * (pos[:, None] == neg[None, :]).mean())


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
        e = {"K": K, "fva": fva, "lva": lva, "yva": yva,
             "fte": fte, "lte": lte, "yte": yte,
             "means": dict(zip(ids, [m.clone() for m in means])),
             "counts": dict(zip(ids, [int(c) for c in counts])),
             "seen": set(desc.get("seen_class_ids") or list(range(K))),
             "group": group_label(tuple(desc["class_names"]))}
        if d is not None:
            e.update({"normal": d["normal"], "d": d["d"],
                      "gamma": dict(zip(d["fault_ids"], [float(v) for v in d["gamma"]])),
                      "comp": dict(zip(d["fault_ids"], comp_of(d["residual"])))})
        data[cid] = e
        groups.setdefault(tuple(desc["class_names"]), []).append(cid)
        e["names"] = tuple(desc["class_names"])

    def peer_mix(cid, cls):
        a = torch.zeros(bank.num_slots, device=device)
        full = torch.zeros(shared_dim, device=device)
        g, w = 0.0, 0.0
        for p in groups[data[cid]["names"]]:
            if p == cid or cls not in data[p].get("comp", {}):
                continue
            wj = float(data[p]["counts"].get(cls, 1))
            a = a + wj * data[p]["comp"][cls].to(device)
            full = full + wj * data[p]["means"][cls].to(device)
            g += wj * data[p]["gamma"][cls]
            w += wj
        if w <= 0:
            return None
        return {"a": a / w, "gamma": g / w, "full": full / w}

    def alpha_of(cid):
        ratios = []
        for c in data[cid].get("comp", {}):
            m = peer_mix(cid, c)
            if m is not None and abs(m["gamma"]) > 1e-6:
                ratios.append(float(data[cid]["gamma"][c]) / m["gamma"])
        return float(np.median(ratios)) if ratios else 1.0

    def motif_proto(cid, cls):
        m = peer_mix(cid, cls)
        if m is None:
            return None
        return (data[cid]["normal"].to(device)
                + alpha_of(cid) * m["gamma"] * data[cid]["d"].to(device)
                + m["a"] @ slots)

    def make_proto(cid, cls, view):
        mix = peer_mix(cid, cls)
        if mix is None:
            return None
        if view == "donor":
            return unit_rows(mix["full"].unsqueeze(0)).squeeze(0)
        mot = motif_proto(cid, cls)
        if mot is None:
            return None
        if view == "motif":
            return unit_rows(mot.unsqueeze(0)).squeeze(0)
        h = mix["full"] + unit_rows(mot.unsqueeze(0)).squeeze(0)
        return unit_rows(h.unsqueeze(0)).squeeze(0)

    def local_seen(cid, exclude=None):
        e = data[cid]
        seen = [c for c in sorted(e["seen"]) if c != exclude]
        return unit_rows(torch.stack([e["means"][c].to(device) for c in seen])), seen

    def ood_margin(logits):
        p = torch.softmax(logits.float(), dim=1)
        return (-p.max(dim=1).values).cpu().numpy()

    def margins(cid, feat, protos, seen_max):
        """给定 unseen 原型 dict，返回 margin；空返回 None。"""
        keys = sorted(protos)
        if not keys:
            return None, None
        mat = torch.stack([protos[c] for c in keys])
        un_cos = (unit_rows(feat.to(device)) @ unit_rows(mat).t()).max(dim=1).values
        return (un_cos - seen_max).cpu().numpy(), keys

    results = {}
    for cid in sorted(data):
        e = data[cid]
        seen = sorted(e["seen"])
        unseen = [c for c in range(e["K"]) if c not in e["seen"]]
        lp, _ = local_seen(cid)
        seen_cos_te = (unit_rows(e["fte"].to(device)) @ lp.t()).max(dim=1).values
        seen_cos_va = (unit_rows(e["fva"].to(device)) @ lp.t()).max(dim=1).values
        # TEST 各视角 margin + 分类原型
        test_margin, test_protos = {}, {}
        for view in ("motif", "donor", "hybrid"):
            protos = {}
            for c in unseen:
                p = make_proto(cid, c, view)
                if p is not None:
                    protos[c] = p
            r, keys = margins(cid, e["fte"], protos, seen_cos_te)
            if r is None:
                continue
            test_margin[view] = r
            test_protos[view] = (keys, torch.stack([protos[c] for c in keys]))
        test_margin["ood"] = ood_margin(e["lte"])
        # VAL margins：用与 TEST 相同的 unseen 原型，衡量 seen 样本的误路由分布
        val_margin = {}
        for view in ("motif", "donor", "hybrid"):
            if view not in test_protos:
                continue
            keys, mat = test_protos[view]
            un_cos = unit_rows(e["fva"].to(device)) @ unit_rows(mat).t()
            val_margin[view] = (un_cos.max(dim=1).values - seen_cos_va).cpu().numpy()
        val_margin["ood"] = ood_margin(e["lva"])
        available = [v for v in VIEWS if v == "ood" or v in test_margin]
        # VAL fold
        fold_data = []
        for holdout in [c for c in seen if c != 0]:
            lp_h, _ = local_seen(cid, exclude=holdout)
            seen_cos_h = (unit_rows(e["fva"].to(device)) @ lp_h.t()).max(dim=1).values
            row = {"ood": ood_margin(e["lva"])}
            ok = True
            for view in ("motif", "donor", "hybrid"):
                proto = make_proto(cid, holdout, view)
                if proto is None:
                    if view in available:
                        ok = False
                        break
                    continue
                un_cos = unit_rows(e["fva"].to(device)) @ unit_rows(proto.unsqueeze(0)).t()
                row[view] = (un_cos.squeeze(1) - seen_cos_h).cpu().numpy()
            if not ok:
                continue
            fold_data.append((row, e["yva"].numpy(), holdout))
        if not fold_data:
            results[cid] = {"rows": {}, "group": e["group"], "note": "no fold"}
            continue
        stats = {}
        for v in available:
            arr = np.concatenate([row[v] for row, _y, _h in fold_data])
            stats[v] = (float(arr.mean()), float(arr.std() + 1e-6))
        candidates = []
        for r in range(1, len(available) + 1):
            for combo in itertools.combinations(available, r):
                w = {v: (1.0 / len(combo) if v in combo else 0.0) for v in available}
                candidates.append((combo, w))
        head_mask = torch.full_like(e["lte"], -1e9)
        head_mask[:, seen] = 0.0
        head_pred = (e["lte"] + head_mask).argmax(dim=1).numpy()
        y = e["yte"].numpy()
        lab = np.isin(y, unseen)
        # 按 fold AUROC 选择视角组合（AUROC 与阈值无关，适合后续分位数阈值）
        best_auc, best_combo_auc, best_w_auc = -1.0, None, None
        for combo, w in candidates:
            aucs = []
            for row, yv, holdout in fold_data:
                z = sum(w[v] * (row[v] - stats[v][0]) / stats[v][1]
                        for v in available if w[v] > 0)
                lb = yv == holdout
                a = auroc(z, lb)
                if not np.isnan(a):
                    aucs.append(a)
            if aucs and float(np.mean(aucs)) > best_auc:
                best_auc, best_combo_auc, best_w_auc = float(np.mean(aucs)), combo, w
        rows = {}
        for mode in THRESH_MODES:
            best_score, best_combo, best_w, best_ms = -1e9, None, None, []
            for combo, w in candidates:
                fold_scores = []
                for row, yv, holdout in fold_data:
                    z = sum(w[v] * (row[v] - stats[v][0]) / stats[v][1]
                            for v in available if w[v] > 0)
                    lb = yv == holdout
                    best_fold = None
                    for m in M_GRID:
                        pred = z > m
                        tpr = float((pred & lb).sum()) / max(1, int(lb.sum()))
                        fpr = float((pred & ~lb).sum()) / max(1, int((~lb).sum()))
                        if mode == "bacc":
                            sc = 0.5 * (tpr + (1 - fpr))
                        elif mode == "fpr5":
                            if fpr > 0.05:
                                continue
                            sc = tpr
                        else:
                            if fpr > 0.10:
                                continue
                            sc = tpr
                        if best_fold is None or sc > best_fold[0]:
                            best_fold = (sc, float(m))
                    if best_fold is None:
                        fold_scores = []
                        break
                    fold_scores.append(best_fold)
                if not fold_scores:
                    continue
                score = float(np.mean([s for s, _m in fold_scores]))
                if score > best_score:
                    best_score, best_combo, best_w = score, combo, w
                    best_ms = [m for _s, m in fold_scores]
            if best_combo is None:
                continue
            m_star = float(np.median(best_ms))
            z = sum(best_w[v] * (test_margin[v] - stats[v][0]) / stats[v][1]
                    for v in available if best_w[v] > 0)
            route = z > m_star
            for cls_view in ("motif", "donor", "hybrid"):
                if cls_view not in test_protos:
                    continue
                keys, mat = test_protos[cls_view]
                un_pred = np.array(keys)[(unit_rows(e["fte"].to(device))
                                          @ unit_rows(mat).t()).argmax(dim=1).cpu().numpy()]
                pred = head_pred.copy()
                pred[route] = un_pred[route]
                au = auroc(z, lab)
                rows["%s+%s" % (mode, cls_view)] = {
                    "all": round(macro_f1(y, pred, list(range(e["K"]))), 4),
                    "seen": round(macro_f1(y, pred, seen), 4),
                    "unseen": (round(macro_f1(y, pred, unseen), 4) if unseen else None),
                    "auroc": None if np.isnan(au) else round(au, 4),
                    "misroute_seen": round(float(((route) & ~lab).sum())
                                           / max(1, int((~lab).sum())), 4),
                    "miss_unseen": round(float(((~route) & lab).sum())
                                         / max(1, int(lab.sum())), 4),
                    "combo": "+".join(best_combo), "m": round(m_star, 3)}
        # fprq：权重按 fold AUROC，阈值按 VAL seen 分位数（控制 seen 误路由率）
        if best_combo_auc is not None:
            z_val = sum(best_w_auc[v] * (val_margin[v] - stats[v][0]) / stats[v][1]
                        for v in available if best_w_auc[v] > 0)
            z_te = sum(best_w_auc[v] * (test_margin[v] - stats[v][0]) / stats[v][1]
                       for v in available if best_w_auc[v] > 0)
            for alpha in (0.02, 0.05, 0.10):
                m_q = float(np.quantile(z_val, 1.0 - alpha))
                route = z_te > m_q
                au = auroc(z_te, lab)
                for cls_view in ("motif", "donor", "hybrid"):
                    if cls_view not in test_protos:
                        continue
                    keys, mat = test_protos[cls_view]
                    un_pred = np.array(keys)[(unit_rows(e["fte"].to(device))
                                              @ unit_rows(mat).t()).argmax(dim=1).cpu().numpy()]
                    pred = head_pred.copy()
                    pred[route] = un_pred[route]
                    rows["fprq%d+%s" % (int(alpha * 100), cls_view)] = {
                        "all": round(macro_f1(y, pred, list(range(e["K"]))), 4),
                        "seen": round(macro_f1(y, pred, seen), 4),
                        "unseen": (round(macro_f1(y, pred, unseen), 4) if unseen else None),
                        "auroc": None if np.isnan(au) else round(au, 4),
                        "misroute_seen": round(float((route & ~lab).sum())
                                               / max(1, int((~lab).sum())), 4),
                        "miss_unseen": round(float(((~route) & lab).sum())
                                             / max(1, int(lab.sum())), 4),
                        "combo": "+".join(best_combo_auc), "m": round(m_q, 3),
                        "fold_auroc": round(best_auc, 4)}
        results[cid] = {"rows": rows, "group": e["group"],
                        "n_seen": len(seen), "n_unseen": len(unseen)}

    names = sorted(set(k for r in results.values() for k in r["rows"]))
    summary, group_sum = {}, {}
    for name in names:
        vals = {k: [] for k in ("all", "seen", "unseen", "auroc",
                                "misroute_seen", "miss_unseen")}
        for r in results.values():
            v = r["rows"].get(name)
            if not v:
                continue
            for k in vals:
                if v.get(k) is not None:
                    vals[k].append(v[k])
        if vals["all"]:
            summary[name] = {k: round(float(np.mean(v)), 4) for k, v in vals.items() if v}
    for g in sorted(set(r["group"] for r in results.values())):
        group_sum[g] = {}
        for name in names:
            vals = {k: [] for k in ("all", "seen", "unseen")}
            for r in results.values():
                if r["group"] != g:
                    continue
                v = r["rows"].get(name)
                if not v:
                    continue
                for k in vals:
                    if v.get(k) is not None:
                        vals[k].append(v[k])
            if vals["all"]:
                group_sum[g][name] = {k: round(float(np.mean(v)), 4)
                                      for k, v in vals.items() if v}
    print("== P3-hybrid 多视角路由（client mean）==")
    for name, v in summary.items():
        print("%-22s all=%.4f seen=%.4f unseen=%.4f auroc=%s mis_seen=%s miss_un=%s"
              % (name, v["all"], v["seen"], v.get("unseen", -1), v.get("auroc"),
                 v.get("misroute_seen"), v.get("miss_unseen")))
    print("== per group ==")
    for g, agg in group_sum.items():
        print(g)
        for name in names:
            if name in agg:
                print("  %-22s all=%.4f seen=%.4f unseen=%.4f"
                      % (name, agg[name].get("all", -1), agg[name].get("seen", -1),
                         agg[name].get("unseen", -1)))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "per_group": group_sum,
                       "per_client": results,
                       "note": "多视角路由；阈值 VAL 伪未见 fold 校准；target 仅诊断"},
                      f, ensure_ascii=False, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
