"""Line B：one-shot 支持集读出（零训练，纯后处理）。

每客户端每个隐藏类有 shots 个目标域标注样本（来自被掩掉的原始 TRAIN，不碰 TEST）。
- 支持原型：支持样本 + 多视图增强（循环移位/小幅噪声）的平均嵌入；
- 与 donor（peer 类均值）、motif（匿名组合合成）按权重融合；
- 路由：同空间 margin，阈值用客户端 VAL seen 样本的分位数（fprq）控制误路由；
- 分类：seen → 本地 head；unseen → 融合原型 argmax。

用法：
  python -m scripts.analysis.eval_oneshot_readout \
    --config configs/v2/setting1_local.json --setting Setting1_M \
    --run-dir outputs/v2/setting1_m/M_mask_shared \
    --support-dir /home/fwl/Project/dataset/RotateBearing/00Base/Setting1_M1S \
    --out outputs/v2/setting1_m/oneshot.json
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

WEIGHT_SETS = {
    "support_only": (1.0, 0.0, 0.0),
    "support+donor": (0.5, 0.5, 0.0),
    "support+motif": (0.5, 0.0, 0.5),
    "all": (0.5, 0.25, 0.25),
    "donor+motif": (0.0, 0.5, 0.5),
}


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
def embed_batch(model, x, device):
    mask = torch.ones((x.shape[0], 1), dtype=torch.int64, device=device)
    x = x.to(device)
    if hasattr(model, "embed_prototype"):
        return model.embed_prototype(x, mask).cpu()
    return model.embed(x, mask)[0].cpu()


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
    ap.add_argument("--setting", default="Setting1_M")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--support-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--views", type=int, default=8)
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
        client_dir = os.path.dirname(loaders[cid]["train"].dataset.inputs_path)
        desc = load_client_desc(client_dir)
        K = len(desc["class_names"])
        ftr, ytr = [], []
        for inputs, local_y, _sem, mask in loaders[cid]["train"]:
            with torch.no_grad():
                feat = (model.embed_prototype(inputs.to(device), mask.to(device))
                        if hasattr(model, "embed_prototype")
                        else model.embed(inputs.to(device), mask.to(device))[0])
            ftr.append(feat.cpu())
            ytr.append(local_y.reshape(-1).long())
        ftr, ytr = torch.cat(ftr, 0), torch.cat(ytr, 0)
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
        # one-shot 支持集原型（多视图增强）
        sup_inputs = np.load(os.path.join(args.support_dir, cid, "SUPPORT_inputs.npy"))
        sup_labels = np.load(os.path.join(args.support_dir, cid, "SUPPORT_labels.npy"))
        sup_feats = {int(c): [] for c in np.unique(sup_labels)}
        rng = np.random.default_rng(0)
        for v in range(args.views):
            x = torch.from_numpy(np.array(sup_inputs, dtype=np.float32))
            if v > 0:
                shift = int(rng.integers(-64, 65))
                x = torch.roll(x, shifts=shift, dims=1)
                x = x + torch.from_numpy(rng.normal(0, 0.01, size=x.shape).astype(np.float32))
            feats = embed_batch(model, x, device)
            for i, c in enumerate(sup_labels):
                sup_feats[int(c)].append(feats[i])
        e["support"] = {}
        for c, fs in sup_feats.items():
            e["support"][c] = unit_rows(torch.stack(fs).mean(dim=0).unsqueeze(0)).squeeze(0)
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

    def motif_of(cid, cls):
        m = peer_mix(cid, cls)
        if m is None:
            return None
        return (data[cid]["normal"].to(device)
                + alpha_of(cid) * m["gamma"] * data[cid]["d"].to(device)
                + m["a"] @ slots)

    results = {}
    for cid in sorted(data):
        e = data[cid]
        seen = sorted(e["seen"])
        unseen = [c for c in range(e["K"]) if c not in e["seen"]]
        lp = unit_rows(torch.stack([e["means"][c].to(device) for c in seen]))
        seen_cos_va = (unit_rows(e["fva"].to(device)) @ lp.t()).max(dim=1).values
        seen_cos_te = (unit_rows(e["fte"].to(device)) @ lp.t()).max(dim=1).values
        donor, motif = {}, {}
        for c in unseen:
            mix = peer_mix(cid, c)
            if mix is not None:
                donor[c] = unit_rows(mix["full"].unsqueeze(0)).squeeze(0)
            mot = motif_of(cid, c)
            if mot is not None:
                motif[c] = unit_rows(mot.unsqueeze(0)).squeeze(0)
        head_mask = torch.full_like(e["lte"], -1e9)
        head_mask[:, seen] = 0.0
        head_pred = (e["lte"] + head_mask).argmax(dim=1).numpy()
        y = e["yte"].numpy()
        lab = np.isin(y, unseen)
        rows = {}
        for name, (w_sv, w_dn, w_mt) in WEIGHT_SETS.items():
            protos = {}
            for c in unseen:
                vals, ws = [], []
                if w_sv > 0 and c in e["support"]:
                    vals.append(e["support"][c].to(device)); ws.append(w_sv)
                if w_dn > 0 and c in donor:
                    vals.append(donor[c]); ws.append(w_dn)
                if w_mt > 0 and c in motif:
                    vals.append(motif[c]); ws.append(w_mt)
                if not vals:
                    continue
                tot = sum(ws)
                fused = sum(wi * vi for wi, vi in zip(ws, vals)) / tot
                protos[c] = unit_rows(fused.unsqueeze(0)).squeeze(0)
            if not protos:
                continue
            keys = sorted(protos)
            mat = torch.stack([protos[c] for c in keys])
            un_cos_te = unit_rows(e["fte"].to(device)) @ unit_rows(mat).t()
            un_cos_va = unit_rows(e["fva"].to(device)) @ unit_rows(mat).t()
            z_val = (un_cos_va.max(dim=1).values - seen_cos_va).cpu().numpy()
            z_te = (un_cos_te.max(dim=1).values - seen_cos_te).cpu().numpy()
            un_pred = np.array(keys)[un_cos_te.argmax(dim=1).cpu().numpy()]
            for alpha in (0.02, 0.05, 0.10):
                m_q = float(np.quantile(z_val, 1.0 - alpha))
                route = z_te > m_q
                pred = head_pred.copy()
                pred[route] = un_pred[route]
                au = auroc(z_te, lab)
                rows["%s@fprq%d" % (name, int(alpha * 100))] = {
                    "all": round(macro_f1(y, pred, list(range(e["K"]))), 4),
                    "seen": round(macro_f1(y, pred, seen), 4),
                    "unseen": (round(macro_f1(y, pred, unseen), 4) if unseen else None),
                    "auroc": None if np.isnan(au) else round(au, 4),
                    "misroute_seen": round(float((route & ~lab).sum())
                                           / max(1, int((~lab).sum())), 4),
                    "miss_unseen": round(float(((~route) & lab).sum())
                                         / max(1, int(lab.sum())), 4)}
            # 单路读出（支持原型直接对所有类 argmax，作参考）
            q_all = torch.zeros(e["K"], shared_dim, device=device)
            for c in seen:
                q_all[c] = unit_rows(e["means"][c].to(device).unsqueeze(0)).squeeze(0)
            for c in keys:
                q_all[c] = protos[c]
            un_pred_all = (unit_rows(e["fte"].to(device)) @ unit_rows(q_all).t()).argmax(dim=1).cpu().numpy()
            rows["%s@single" % name] = {
                "all": round(macro_f1(y, un_pred_all, list(range(e["K"]))), 4),
                "seen": round(macro_f1(y, un_pred_all, seen), 4),
                "unseen": (round(macro_f1(y, un_pred_all, unseen), 4) if unseen else None)}
        results[cid] = {"rows": rows, "group": e["group"],
                        "n_seen": len(seen), "n_unseen": len(unseen)}

    names = sorted(set(k for r in results.values() for k in r["rows"]))
    summary, group_sum = {}, {}
    for name in names:
        vals = {k: [] for k in ("all", "seen", "unseen", "auroc", "misroute_seen")}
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
    print("== one-shot 读出（client mean）==")
    for name, v in summary.items():
        print("%-24s all=%.4f seen=%.4f unseen=%.4f auroc=%s miseen=%s"
              % (name, v["all"], v["seen"], v.get("unseen", -1), v.get("auroc"),
                 v.get("misroute_seen")))
    print("== per group ==")
    for g, agg in group_sum.items():
        print(g)
        for name in names:
            if name in agg:
                print("  %-24s all=%.4f seen=%.4f unseen=%.4f"
                      % (name, agg[name].get("all", -1), agg[name].get("seen", -1),
                         agg[name].get("unseen", -1)))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "per_group": group_sum,
                       "per_client": results,
                       "note": "one-shot 支持原型 + 多视图增强 + fprq 路由；"
                               "支持样本来自被掩掉 TRAIN，不碰 TEST"},
                      f, ensure_ascii=False, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
