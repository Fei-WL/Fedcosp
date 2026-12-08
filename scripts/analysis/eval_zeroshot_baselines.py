"""0-shot 同类方法对照（无支持样本）：

  local_head        : 本地 fine head
  fedproto_0shot    : 全局可见类原型（counts 加权），缺失类无原型
  fedgp_0shot       : 全局可见类原型（counts × 与共识余弦 迭代）
  donor_transfer    : 已见类用自身均值，缺失类用同组 peer 均值（跨客户端原型迁移）
  motif_synth       : 已见类用自身均值，缺失类用匿名 motif 组合合成
  ours_0shot_route  : donor+motif 混合原型 + fprq5 同空间路由（本地头管 seen）

所有方法都不使用 Setting1_M1S 支持样本。

用法：
  python -m scripts.analysis.eval_zeroshot_baselines \
    --config configs/v2/setting1_local.json --setting Setting1_M \
    --run-dir outputs/v2/setting1_m/M_base_shared --out outputs/v2/setting1_m/zeroshot_baselines.json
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
from scripts.analysis.backbone_eval import (check_backbone_coverage, check_backbone_load,
                                            restore_backbone)  # noqa: E402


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


def group_label(key):
    if any("0.2" in n for n in key):
        return "SDUST"
    if any("Medium" in n for n in key):
        return "HUST"
    if any(n == "Health" for n in key):
        return "SEU"
    return "CWRU"


@torch.no_grad()
def embed_and_logits(model, loader, device):
    model.eval()
    feats, logits, labels = [], [], []
    for inputs, local_y, _sem, mask in loader:
        inputs, mask = inputs.to(device), mask.to(device)
        out = model(inputs, mask)
        feat = (model.embed_prototype(inputs, mask)
                if hasattr(model, "embed_prototype") else out["shared_embedding"])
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--setting", default="Setting1_M")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--backbone", default=None,
                    help="override/restore backbone; default reads run_dir/summary.json")
    ap.add_argument("--col-ratio", type=float, default=0.3)
    ap.add_argument("--eps", type=float, default=0.03)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--skip-motif", action="store_true",
                    help="无 motif 的基线 checkpoint：跳过 motif 合成，hybrid=donor")
    ap.add_argument("--readout-anchor", default="none",
                    choices=["none", "normal", "fault"],
                    help="ADPR 读出空间：none=绝对原型；normal/fault=减去本地父锚后再算相似度")
    ap.add_argument("--use-saved-protos", action="store_true",
                    help="优先使用 best.pt 中保存的服务器全局原型（原型基线）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device if args.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    restore_backbone(cfg, args.run_dir, override=args.backbone)
    loaders, client_models, device, shared_dim = build_experiment(
        cfg, setting=args.setting, device_spec=str(device))
    ckpt = torch.load(os.path.join(args.run_dir, "best.pt"), map_location="cpu",
                      weights_only=False)
    mcfg = ckpt.get("config_effective", {}).get("motif") or {}
    bank = PersistentMotifBank(shared_dim, int(mcfg.get("num_slots", 16)), seed=0)
    if ckpt.get("motif") is not None:
        bank.load_state_dict(ckpt["motif"])
    saved_protos = None
    if args.use_saved_protos and ckpt.get("protos") is not None:
        saved_protos = ckpt["protos"][0]
        print("[use-saved-protos] groups=%d" % len(saved_protos))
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
        check_backbone_coverage(model, st["shared"], st["private"])
        check_backbone_load(load_state(model, st["shared"]))
        check_backbone_load(load_state(model, st["private"]))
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
             "group": group_label(tuple(desc["class_names"])),
             "names": tuple(desc["class_names"])}
        if d is not None:
            e.update({"normal": d["normal"], "d": d["d"],
                      "gamma": dict(zip(d["fault_ids"], [float(v) for v in d["gamma"]])),
                      "comp": dict(zip(d["fault_ids"], comp_of(d["residual"])))})
        data[cid] = e
        groups.setdefault(e["names"], []).append(cid)

    def metrics(y, pred, e):
        seen = sorted(e["seen"])
        unseen = [c for c in range(e["K"]) if c not in e["seen"]]
        return {"all": round(macro_f1(y, pred, list(range(e["K"]))), 4),
                "seen": round(macro_f1(y, pred, seen), 4),
                "unseen": (round(macro_f1(y, pred, unseen), 4) if unseen else None)}

    def peer_mean(cid, cls):
        if saved_protos is not None:
            saved = saved_protos.get(data[cid]["names"], {})
            if cls in saved:
                return saved[cls].to(device)
        num = torch.zeros(shared_dim, device=device)
        den = 0.0
        for p in groups[data[cid]["names"]]:
            if p == cid or cls not in data[p]["means"]:
                continue
            w = float(data[p]["counts"][cls])
            num = num + w * data[p]["means"][cls].to(device)
            den += w
        if den <= 0:
            return None
        return num / den

    def local_anchor(cid, kind):
        if kind == "none":
            return None
        e = data[cid]
        if kind == "normal":
            return e["means"].get(0)
        vals = [e["means"][c] for c in e["seen"] if c != 0 and c in e["means"]]
        return torch.stack(vals).mean(0) if vals else None

    def peer_anchor_agg(cid, kind):
        if kind == "none":
            return None
        vals, ws = [], []
        for p in groups[data[cid]["names"]]:
            if p == cid:
                continue
            e = data[p]
            if kind == "normal":
                if 0 in e["means"]:
                    vals.append(e["means"][0]); ws.append(1.0)
            else:
                rows = [e["means"][c] for c in e["seen"] if c != 0 and c in e["means"]]
                if rows:
                    n = sum(float(e["counts"].get(c, 1)) for c in e["seen"] if c != 0)
                    vals.append(torch.stack(rows).mean(0)); ws.append(n)
        if not vals:
            return None
        w = torch.tensor(ws)
        return (torch.stack(vals) * w.unsqueeze(1)).sum(0) / w.sum()

    def shift(x, anchor):
        return x if anchor is None else x - anchor

    def alpha_of(cid):
        ratios = []
        for c in data[cid].get("comp", {}):
            num = 0.0
            ws = 0.0
            for p in groups[data[cid]["names"]]:
                if p == cid or c not in data[p].get("gamma", {}):
                    continue
                w = float(data[p]["counts"][c])
                num += w * data[p]["gamma"][c]
                ws += w
            if ws > 0:
                ratios.append(float(data[cid]["gamma"][c]) / (num / ws))
        return float(np.median(ratios)) if ratios else 1.0

    def motif_of(cid, cls):
        a = torch.zeros(bank.num_slots, device=device)
        g, w = 0.0, 0.0
        for p in groups[data[cid]["names"]]:
            if p == cid or cls not in data[p].get("comp", {}):
                continue
            wj = float(data[p]["counts"][cls])
            a = a + wj * data[p]["comp"][cls].to(device)
            g += wj * data[p]["gamma"][cls]
            w += wj
        if w <= 0:
            return None
        return (data[cid]["normal"].to(device)
                + alpha_of(cid) * (g / w) * data[cid]["d"].to(device)
                + (a / w) @ slots)

    rows = {name: {} for name in ("local_head", "fedproto_0shot", "fedgp_0shot",
                                  "donor_transfer", "motif_synth", "ours_0shot_route")}
    for cid in sorted(data):
        e = data[cid]
        seen = sorted(e["seen"])
        unseen = [c for c in range(e["K"]) if c not in e["seen"]]
        y = e["yte"].numpy()
        rows["local_head"][cid] = metrics(y, e["lte"].argmax(dim=1).numpy(), e)
        # 全局可见类原型（FedProto / FedGP）
        protos = {}
        for names, cids in groups.items():
            K = data[cids[0]]["K"]
            for c in range(K):
                entries = [(data[x]["means"][c].to(device), float(data[x]["counts"][c]))
                           for x in cids if c in data[x]["means"]]
                if not entries:
                    continue
                tot = sum(w for _p, w in entries)
                pr = sum(w * p for p, w in entries) / tot
                for x in cids:
                    if c in data[x]["means"]:
                        protos.setdefault(x, {})[c] = unit_rows(pr.unsqueeze(0)).squeeze(0)
        for method in ("fedproto_0shot", "fedgp_0shot"):
            if method == "fedgp_0shot":
                for _ in range(2):
                    new = {}
                    for names, cids in groups.items():
                        K = data[cids[0]]["K"]
                        for c in range(K):
                            entries = []
                            for x in cids:
                                if c not in data[x]["means"]:
                                    continue
                                p = data[x]["means"][c].to(device)
                                kappa = max(0.0, float(torch.dot(
                                    unit_rows(p.unsqueeze(0)).squeeze(0),
                                    unit_rows(protos[x][c].unsqueeze(0)).squeeze(0))))
                                entries.append((p, float(data[x]["counts"][c]) * kappa))
                            if not entries:
                                continue
                            tot = sum(w for _p, w in entries) or 1.0
                            pr = sum(w * p for p, w in entries) / tot
                            for x in cids:
                                if c in data[x]["means"]:
                                    new.setdefault(x, {})[c] = unit_rows(pr.unsqueeze(0)).squeeze(0)
                    protos = new
            q = torch.zeros(e["K"], shared_dim)
            for c, p in protos.get(cid, {}).items():
                q[c] = p.cpu()
            pred = (unit_rows(e["fte"]) @ unit_rows(q).t()).argmax(dim=1).numpy()
            rows[method][cid] = metrics(y, pred, e)
        # donor / motif（已见用自身均值）
        q_donor = torch.zeros(e["K"], shared_dim)
        q_motif = torch.zeros(e["K"], shared_dim)
        for c in seen:
            q_donor[c] = unit_rows(e["means"][c].unsqueeze(0)).squeeze(0)
            q_motif[c] = q_donor[c]
        protos_hybrid = {}
        for c in unseen:
            pm = peer_mean(cid, c)
            mo = None if args.skip_motif else motif_of(cid, c)
            if pm is not None:
                q_donor[c] = unit_rows(pm.unsqueeze(0)).squeeze(0)
                q_motif[c] = q_donor[c]
            if mo is not None:
                q_motif[c] = unit_rows(mo.unsqueeze(0)).squeeze(0)
            vals = []
            if pm is not None:
                vals.append(unit_rows(pm.unsqueeze(0)).squeeze(0).cpu())
            if mo is not None:
                vals.append(unit_rows(mo.unsqueeze(0)).squeeze(0).cpu())
            if vals:
                hy = sum(vals) / len(vals)
                protos_hybrid[c] = unit_rows(hy.unsqueeze(0)).squeeze(0).to(device)
        pred = (unit_rows(e["fte"]) @ unit_rows(q_donor).t()).argmax(dim=1).numpy()
        rows["donor_transfer"][cid] = metrics(y, pred, e)
        if args.skip_motif:
            rows["motif_synth"][cid] = rows["donor_transfer"][cid]
        else:
            pred = (unit_rows(e["fte"]) @ unit_rows(q_motif).t()).argmax(dim=1).numpy()
            rows["motif_synth"][cid] = metrics(y, pred, e)
        # ours：hybrid + fprq5 路由（可选 parent-anchor 读出空间）
        if protos_hybrid:
            a_local = local_anchor(cid, args.readout_anchor)
            a_peer = peer_anchor_agg(cid, args.readout_anchor)
            lp = unit_rows(torch.stack([
                shift(e["means"][c].to(device), None if a_local is None else a_local.to(device))
                for c in seen]))
            fva_t = shift(e["fva"].to(device), None if a_local is None else a_local.to(device))
            fte_t = shift(e["fte"].to(device), None if a_local is None else a_local.to(device))
            seen_va = (unit_rows(fva_t) @ lp.t()).max(dim=1).values
            seen_te = (unit_rows(fte_t) @ lp.t()).max(dim=1).values
            keys = sorted(protos_hybrid)
            mat = torch.stack([
                shift(protos_hybrid[c].to(device),
                      None if a_peer is None else a_peer.to(device)) for c in keys])
            un_va = unit_rows(fva_t) @ unit_rows(mat).t()
            un_te = unit_rows(fte_t) @ unit_rows(mat).t()
            z_va = (un_va.max(dim=1).values - seen_va).cpu().numpy()
            z_te = (un_te.max(dim=1).values - seen_te).cpu().numpy()
            m_q = float(np.quantile(z_va, 0.95))
            route = z_te > m_q
            head_mask = torch.full_like(e["lte"], -1e9)
            head_mask[:, seen] = 0.0
            pred = (e["lte"] + head_mask).argmax(dim=1).numpy()
            un_pred = np.array(keys)[un_te.argmax(dim=1).cpu().numpy()]
            pred[route] = un_pred[route]
            rows["ours_0shot_route"][cid] = metrics(y, pred, e)

    summary = {}
    for name, per in rows.items():
        agg = {k: [] for k in ("all", "seen", "unseen")}
        for v in per.values():
            for k in agg:
                if v.get(k) is not None:
                    agg[k].append(v[k])
        if agg["all"]:
            summary[name] = {k: round(float(np.mean(v)), 4) for k, v in agg.items()}
    print("== 0-shot 同类方法（client mean）==")
    for name, s in summary.items():
        print("%-20s all=%.4f seen=%.4f unseen=%s"
              % (name, s["all"], s["seen"], s.get("unseen")))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "per_client": rows,
                       "note": "0-shot：不使用支持样本；fedproto/fedgp 缺失类无原型"},
                      f, ensure_ascii=False, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
