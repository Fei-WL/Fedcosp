"""One-shot 公平基线（Line B 对照）：

在 Setting1_M1S（每缺失类 1 个目标域标注样本）上比较：
  1) local_head              : 原始 fine head（零样本）
  2) support_only           : 原型分类（自身 TRAIN 类均值 + 支持样本原型）
  3) OURS                   : 支持原型 + donor 融合（0.5/0.5）+ fprq5 路由
  4) local+1shot(finetune)  : 冻结主干，仅用支持样本（+回放）微调 fine head
  5) FedProto-style         : 全局类原型聚合（counts 加权）后最近邻
  6) FedGP-style            : 可靠性加权（count × 与共识余弦）迭代的球面共识
  7) FedProto-support-heavy : 支持原型按"等效样本数"加权（给 1-shot 更多权重）

用法：
  python -m scripts.analysis.eval_oneshot_baselines \
    --config configs/v2/setting1_local.json --setting Setting1_M \
    --run-dir outputs/v2/setting1_m/M_base_shared \
    --support-dir .../Setting1_M1S --out outputs/v2/setting1_m/baselines_oneshot.json
"""

import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data_provider.federated_data import load_config  # noqa: E402
from data_provider.federated_dataset import load_client_desc  # noqa: E402
from v2.motif_module import (PersistentMotifBank, ot_cost, sinkhorn_with_dustbin,
                             two_level_decompose, unit_rows)
from v2.pipeline import build_experiment, load_state  # noqa: E402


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


@torch.no_grad()
def embed_and_logits(model, loader, device):
    model.eval()
    feats, logits, labels = [], [], []
    for inputs, local_y, _sem, mask in loader:
        inputs, mask = inputs.to(device), mask.to(device)
        out = model(inputs, mask)
        feat = (out.get("shared_embedding") if not hasattr(model, "embed_prototype")
                else model.embed_prototype(inputs, mask))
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


def augment(x, views, rng):
    """对 numpy [N, L, C] 做循环移位 + 小噪声。"""
    out = []
    for _ in range(views):
        shift = int(rng.integers(-64, 65))
        arr = np.roll(x, shift=shift, axis=1)
        arr = arr + rng.normal(0.0, 0.01, size=arr.shape).astype(np.float32)
        out.append(arr)
    return np.concatenate(out, axis=0)


def fixed_support_augment(sup_x, views, seed):
    """固定增强协议（所有方法共用）：v=0 原始，v>0 循环移位±64 + N(0,0.01) 噪声。"""
    rng = np.random.default_rng(seed)
    outs = []
    for v in range(views):
        arr = np.array(sup_x, dtype=np.float32)
        if v > 0:
            shift = int(rng.integers(-64, 65))
            arr = np.roll(arr, shift=shift, axis=1)
            arr = arr + rng.normal(0.0, 0.01, size=arr.shape).astype(np.float32)
        outs.append(arr)
    return np.concatenate(outs, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--setting", default="Setting1_M")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--support-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--ft-steps", type=int, default=150)
    ap.add_argument("--ft-lr", type=float, default=1e-3)
    ap.add_argument("--replay-per-class", type=int, default=8)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--upper-run-dir", default=None,
                    help="全标签 local 上限 checkpoint 目录（可选）")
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

    rng = np.random.default_rng(0)
    data, groups = {}, {}
    for cid in sorted(loaders):
        model = client_models[cid].to(device)
        st = ckpt["clients"][cid]
        load_state(model, st["shared"])
        load_state(model, st["private"])
        client_dir = os.path.dirname(loaders[cid]["train"].dataset.inputs_path)
        desc = load_client_desc(client_dir)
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
        # 支持集原型
        sup_inputs = np.load(os.path.join(args.support_dir, cid, "SUPPORT_inputs.npy"))
        sup_labels = np.load(os.path.join(args.support_dir, cid, "SUPPORT_labels.npy"))
        # 固定增强协议（seed=0；所有方法共用同一支持原型）
        sup_aug = fixed_support_augment(sup_inputs, args.views, seed=args.seed)
        sup_lab_aug = np.tile(sup_labels, args.views)
        with torch.no_grad():
            x_t = torch.from_numpy(sup_aug)
            mask_t = torch.from_numpy((sup_lab_aug != 0).astype(np.int64))
            feats = torch.cat([(model.embed_prototype(x_t[i:i + 64].to(device),
                                                      mask_t[i:i + 64].to(device))
                                if hasattr(model, "embed_prototype")
                                else model.embed(x_t[i:i + 64].to(device),
                                                 mask_t[i:i + 64].to(device))[0]).cpu()
                               for i in range(0, x_t.shape[0], 64)], dim=0)
        e["support"] = {}
        e["support_n"] = {}
        for c in np.unique(sup_labels):
            pos = np.where(sup_lab_aug == c)[0]
            e["support"][int(c)] = unit_rows(feats[pos].mean(dim=0).unsqueeze(0)).squeeze(0)
            e["support_n"][int(c)] = int((sup_labels == c).sum())
        data[cid] = e
        groups.setdefault(e["names"], []).append(cid)

    # ---------- 辅助：peer / motif ----------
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

    WEIGHT_SETS = {"w100": (1.0, 0.0), "w80": (0.8, 0.2), "w50": (0.5, 0.5),
               "w20": (0.2, 0.8)}


    WEIGHT_SETS = {"w100": (1.0, 0.0), "w80": (0.8, 0.2), "w50": (0.5, 0.5),
                   "w20": (0.2, 0.8)}

    def metrics(y, pred, e):
        seen = sorted(e["seen"])
        unseen = [c for c in range(e["K"]) if c not in e["seen"]]
        return {"all": round(macro_f1(y, pred, list(range(e["K"]))), 4),
                "seen": round(macro_f1(y, pred, seen), 4),
                "unseen": (round(macro_f1(y, pred, unseen), 4) if unseen else None)}

    rows = {}
    # ---------- 1) local head ----------
    per = {}
    for cid in sorted(data):
        e = data[cid]
        pred = e["lte"].argmax(dim=1).cpu().numpy()
        per[cid] = metrics(e["yte"].numpy(), pred, e)
    rows["local_head"] = per

    # ---------- 2) support_only / 3) OURS ----------
    per_sup = {}
    per_fuse = {name: {} for name in WEIGHT_SETS}
    for cid in sorted(data):
        e = data[cid]
        seen = sorted(e["seen"])
        unseen = [c for c in range(e["K"]) if c not in e["seen"]]
        lp = unit_rows(torch.stack([e["means"][c].to(device) for c in seen]))
        seen_cos_va = (unit_rows(e["fva"].to(device)) @ lp.t()).max(dim=1).values
        seen_cos_te = (unit_rows(e["fte"].to(device)) @ lp.t()).max(dim=1).values
        q = torch.zeros(e["K"], shared_dim, device=device)
        for c in seen:
            q[c] = unit_rows(e["means"][c].to(device).unsqueeze(0)).squeeze(0)
        for c in unseen:
            if c in e["support"]:
                q[c] = e["support"][c].to(device)
        pred = (unit_rows(e["fte"].to(device)) @ unit_rows(q).t()).argmax(dim=1).cpu().numpy()
        per_sup[cid] = metrics(e["yte"].numpy(), pred, e)
        head_mask = torch.full_like(e["lte"], -1e9)
        head_mask[:, seen] = 0.0
        head_pred = (e["lte"] + head_mask).argmax(dim=1).numpy()
        for name, (w_sv, w_dn) in WEIGHT_SETS.items():
            protos = {}
            for c in unseen:
                vals, ws = [], []
                if w_sv > 0 and c in e["support"]:
                    vals.append(e["support"][c].to(device)); ws.append(w_sv)
                mix = peer_mix(cid, c)
                if w_dn > 0 and mix is not None:
                    vals.append(unit_rows(mix["full"].unsqueeze(0)).squeeze(0)); ws.append(w_dn)
                if not vals:
                    continue
                fused = sum(w * v for w, v in zip(ws, vals)) / sum(ws)
                protos[c] = unit_rows(fused.unsqueeze(0)).squeeze(0)
            if not protos:
                continue
            keys = sorted(protos)
            mat = torch.stack([protos[c] for c in keys])
            un_cos_te = unit_rows(e["fte"].to(device)) @ unit_rows(mat).t()
            un_cos_va = unit_rows(e["fva"].to(device)) @ unit_rows(mat).t()
            q2 = q.clone()
            for c in keys:
                q2[c] = protos[c]
            pred_single = (unit_rows(e["fte"].to(device)) @ unit_rows(q2).t()).argmax(dim=1).cpu().numpy()
            z_va = (un_cos_va.max(dim=1).values - seen_cos_va).cpu().numpy()
            z_te = (un_cos_te.max(dim=1).values - seen_cos_te).cpu().numpy()
            m_q = float(np.quantile(z_va, 0.95))
            route = z_te > m_q
            pred = head_pred.copy()
            un_pred = np.array(keys)[un_cos_te.argmax(dim=1).cpu().numpy()]
            pred[route] = un_pred[route]
            per_fuse[name][cid] = {"single": metrics(e["yte"].numpy(), pred_single, e),
                                   "route": metrics(e["yte"].numpy(), pred, e)}
    rows["support_only"] = per_sup
    for name in WEIGHT_SETS:
        rows["fuse_%s_single" % name] = {cid: v["single"] for cid, v in per_fuse[name].items()}
        rows["fuse_%s_route" % name] = {cid: v["route"] for cid, v in per_fuse[name].items()}


    # ---------- 4) local + 1shot finetune ----------
    per_ft = {}
    for cid in sorted(data):
        e = data[cid]
        model = client_models[cid].to(device)
        st = ckpt["clients"][cid]
        load_state(model, st["shared"])
        load_state(model, st["private"])
        for name, param in model.named_parameters():
            param.requires_grad_(name.startswith("fine_head."))
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(trainable, lr=args.ft_lr)
        # 支持样本 + 回放
        sup_inputs = np.load(os.path.join(args.support_dir, cid, "SUPPORT_inputs.npy"))
        sup_labels = np.load(os.path.join(args.support_dir, cid, "SUPPORT_labels.npy"))
        tr_inputs = np.load(os.path.join(os.path.dirname(loaders[cid]["train"].dataset.inputs_path),
                                         "TRAIN_inputs.npy"), mmap_mode="r")
        tr_labels = np.load(os.path.join(os.path.dirname(loaders[cid]["train"].dataset.inputs_path),
                                         "TRAIN_labels.npy"))
        rep_idx = []
        for c in np.unique(tr_labels):
            pos = np.flatnonzero(tr_labels == c)
            take = min(args.replay_per_class, pos.size)
            if take:
                rep_idx.extend(rng.choice(pos, size=take, replace=False).tolist())
        rep_idx = np.array(rep_idx, dtype=np.int64)
        rep_x = np.asarray(tr_inputs[rep_idx]) if rep_idx.size else np.zeros((0, sup_inputs.shape[1], sup_inputs.shape[2]))
        rep_y = tr_labels[rep_idx]
        model.train()
        for step in range(args.ft_steps):
            ax = fixed_support_augment(np.asarray(sup_inputs, dtype=np.float32), 4,
                                       seed=args.seed * 10 + step)
            ay = np.tile(sup_labels, 4)
            x = np.concatenate([ax.astype(np.float32), rep_x.astype(np.float32)], axis=0)
            y = np.concatenate([ay, rep_y], axis=0)
            order = rng.permutation(len(y))
            x, y = x[order], y[order]
            xt = torch.from_numpy(x).to(device)
            yt = torch.from_numpy(y.astype(np.int64)).to(device)
            mask = (yt != 0).long()
            out = model(xt, mask)
            loss = nn.functional.cross_entropy(out["fine_logits"], yt)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        preds = []
        with torch.no_grad():
            for inputs, _ly, _sem, mask in loaders[cid]["test"]:
                out = model(inputs.to(device), mask.to(device))
                preds.append(out["fine_logits"].argmax(dim=1).cpu())
        pred = torch.cat(preds).numpy()
        per_ft[cid] = metrics(e["yte"].numpy(), pred, e)
    rows["local_1shot_finetune"] = per_ft

    # ---------- 5/6/7) FedProto / FedGP / support-heavy ----------
    def global_protos(weight_mode):
        """返回 {cid: tensor K x D}；hidden 类原型 = 支持原型与 peers 均值聚合。"""
        out = {}
        for cid in sorted(data):
            e = data[cid]
            out[cid] = torch.zeros(e["K"], shared_dim)
        for names, cids in groups.items():
            class_k = data[cids[0]]["K"]
            for c in range(class_k):
                entries = []  # (proto, weight)
                for cid in cids:
                    e = data[cid]
                    if c in e["means"]:
                        entries.append((e["means"][c], float(e["counts"].get(c, 1))))
                    elif c in e["support"]:
                        w = 1.0 if weight_mode != "support_heavy" else float(
                            np.median([v for v in e["counts"].values()] or [100.0]))
                        entries.append((e["support"][c], w))
                if not entries:
                    continue
                if weight_mode == "uniform":
                    W = [1.0 for _ in entries]
                else:
                    W = [w for _p, w in entries]
                tot = sum(W)
                proto = sum(w * p for w, (p, _w) in zip(W, entries)) / tot
                proto = unit_rows(proto.unsqueeze(0)).squeeze(0)
                for cid in cids:
                    out[cid][c] = proto
        return out

    def eval_proto_classifier(protos):
        per = {}
        for cid in sorted(data):
            e = data[cid]
            q = unit_rows(protos[cid].to(device))
            pred = (unit_rows(e["fte"].to(device)) @ q.t()).argmax(dim=1).cpu().numpy()
            per[cid] = metrics(e["yte"].numpy(), pred, e)
        return per

    rows["fedproto_counts"] = eval_proto_classifier(global_protos("counts"))
    rows["fedproto_uniform"] = eval_proto_classifier(global_protos("uniform"))
    rows["fedproto_support_heavy"] = eval_proto_classifier(global_protos("support_heavy"))

    # FedGP-style：可靠性=count×cos(本地, 共识) 迭代两次
    protos = global_protos("counts")
    for _ in range(2):
        new = {}
        for cid in sorted(data):
            new[cid] = protos[cid].clone()
        for names, cids in groups.items():
            k = data[cids[0]]["K"]
            for c in range(k):
                entries = []
                for cid in cids:
                    e = data[cid]
                    if c in e["means"]:
                        p, w = e["means"][c], float(e["counts"].get(c, 1))
                    elif c in e["support"]:
                        p, w = e["support"][c], 1.0
                    else:
                        continue
                    kappa = max(0.0, float(torch.dot(unit_rows(p.unsqueeze(0)).squeeze(0),
                                                     unit_rows(protos[cid][c].unsqueeze(0)).squeeze(0))))
                    entries.append((p, w * kappa))
                if not entries:
                    continue
                tot = sum(w for _p, w in entries) or 1.0
                proto = sum(w * p for p, w in entries) / tot
                proto = unit_rows(proto.unsqueeze(0)).squeeze(0)
                for cid in cids:
                    new[cid][c] = proto
        protos = new
    rows["fedgp_consensus"] = eval_proto_classifier(protos)

    # ---------- base 上限：target oracle 原型（诊断，禁止进主表） ----------
    per_upper = {}
    for cid in sorted(data):
        e = data[cid]
        seen = sorted(e["seen"])
        unseen = [c for c in range(e["K"]) if c not in e["seen"]]
        q = torch.zeros(e["K"], shared_dim)
        for c in seen:
            q[c] = torch.nn.functional.normalize(e["means"][c], dim=0)
        keep = np.ones(len(e["yte"]), dtype=bool)
        ok = True
        for c in unseen:
            pos = np.where(e["yte"].numpy() == c)[0]
            if len(pos) < 4:
                ok = False
                break
            half = len(pos) // 2
            q[c] = torch.nn.functional.normalize(e["fte"][pos[:half]].mean(dim=0), dim=0)
            keep[pos[:half]] = False
        if not ok:
            continue
        pred = (torch.nn.functional.normalize(e["fte"], dim=1) @ q.t()).argmax(dim=1).numpy()
        y = e["yte"].numpy()[keep]
        pr = pred[keep]
        per_upper[cid] = {"all": round(macro_f1(y, pr, list(range(e["K"]))), 4),
                          "seen": round(macro_f1(y, pr, seen), 4),
                          "unseen": (round(macro_f1(y, pr, unseen), 4) if unseen else None)}
    rows["target_oracle_upper_diagnostic"] = per_upper

    # ---------- 汇总 ----------
    summary = {}
    for name, per in rows.items():
        agg = {k: [] for k in ("all", "seen", "unseen")}
        for cid, v in per.items():
            for k in agg:
                if v.get(k) is not None:
                    agg[k].append(v[k])
        if agg["all"]:
            summary[name] = {k: round(float(np.mean(v)), 4) for k, v in agg.items()}
    # base 上限：全标签 local checkpoint（信息上限）
    if args.upper_run_dir:
        up = torch.load(os.path.join(args.upper_run_dir, "best.pt"), map_location="cpu",
                        weights_only=False)
        per_up = {}
        for cid in sorted(data):
            e = data[cid]
            model = client_models[cid].to(device)
            load_state(model, up["clients"][cid]["shared"])
            load_state(model, up["clients"][cid]["private"])
            model.eval()
            preds = []
            with torch.no_grad():
                for inputs, _ly, _sem, mask in loaders[cid]["test"]:
                    out = model(inputs.to(device), mask.to(device))
                    preds.append(out["fine_logits"].argmax(dim=1).cpu())
            pred = torch.cat(preds).numpy()
            per_up[cid] = metrics(e["yte"].numpy(), pred, e)
        rows["base_upper_full_label_local"] = per_up
        agg = {k: [] for k in ("all", "seen", "unseen")}
        for v in per_up.values():
            for k in agg:
                if v.get(k) is not None:
                    agg[k].append(v[k])
        summary["base_upper_full_label_local"] = {
            k: round(float(np.mean(v)), 4) for k, v in agg.items() if v}

    # 四线汇总
    baseline_names = [n for n in summary
                      if n not in ("local_head", "target_oracle_upper_diagnostic")
                      and not n.startswith("fuse_")]
    ours_names = [n for n in summary if n.startswith("fuse_") and n.endswith("_route")]
    same_kind = [n for n in summary if n in ("support_only", "fedproto_counts",
                                             "fedproto_uniform", "fedproto_support_heavy",
                                             "fedgp_consensus")]
    best_same = max(((n, summary[n]) for n in same_kind),
                    key=lambda kv: kv[1]["all"]) if same_kind else None
    best_ours = max(((n, summary[n]) for n in ours_names),
                    key=lambda kv: kv[1]["all"]) if ours_names else None
    print("== 四线汇总（seed=%d）==" % args.seed)
    for label, item in (("base 下限 local_head+1shot", ("local_1shot_finetune",
                                                         summary.get("local_1shot_finetune"))),
                        ("base 上限 全标签local", ("base_upper_full_label_local",
                                                   summary.get("base_upper_full_label_local"))),
                        ("同类最好 baseline", best_same),
                        ("我们当前方法", best_ours)):
        if item is None or item[1] is None:
            print("%-30s n/a" % label)
            continue
        s = item[1]
        print("%-30s %-28s all=%.4f seen=%.4f unseen=%s"
              % (label, item[0], s["all"], s["seen"], s.get("unseen")))
    print("== one-shot 公平基线（client mean）==")
    for name, s in summary.items():
        print("%-30s all=%.4f seen=%.4f unseen=%s"
              % (name, s["all"], s["seen"], s.get("unseen")))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "per_client": rows,
                       "note": "one-shot 公平基线：local finetune / FedProto-style / FedGP-style / ours"},
                      f, ensure_ascii=False, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
