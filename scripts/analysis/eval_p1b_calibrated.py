"""P1b：双路读出校准（true-class z-score + 单 bias，双温度对照）+ γ 校准变体 + shuffled 修复。

关键设计（综合 Gemini/Codex）：
  * 两路各用"真类分数"估计均值/方差做 z-score：
      seen 类：z_h = (logit - mu_h) / sigma_h
      unseen 类：z_p = (cos_transferred - mu_p) / sigma_p + b
    mu_h/sigma_h 用 VAL 上真类 logits（故障类）；mu_p/sigma_p 用 VAL 上真类"迁移原型"余弦分。
  * 单 bias b 网格搜索（[-1,1] 步长 0.05），留一可见故障类做 pseudo-unseen fold；
    目标 0.5*seenF1 + 0.5*pseudoUnseenF1；同时报 b=0 结果。
  * Normal（类 0）恒为 seen，不参与 fold；只走本地头。
  * 双温度对照：score/T_h（seen）与 cos/T_p + b（unseen）网格搜索。
  * γ 校准变体：median / trimmed-mean / 可靠性加权 的幅值比例 alpha。
  * shuffled 对照：unseen 用 peer 合成原型、再打乱类映射（不是复制 motif）。

用法：
  python -m scripts.analysis.eval_p1b_calibrated \
    --config configs/v2/setting1_local.json --setting Setting1_B \
    --run-dir outputs/v2/setting1/m1/B_motif_shared --out outputs/v2/setting1/m1/p1b.json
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

B_GRID = np.round(np.arange(-1.0, 1.0001, 0.05), 2)
B_COARSE = np.round(np.arange(-1.0, 1.0001, 0.10), 2)
T_GRID = (0.5, 1.0, 2.0, 5.0)


def f1_score(y_true, y_pred, cls):
    tp = int(((y_pred == cls) & (y_true == cls)).sum())
    fp = int(((y_pred == cls) & (y_true != cls)).sum())
    fn = int(((y_pred != cls) & (y_true == cls)).sum())
    denom = 2 * tp + fp + fn
    return 2.0 * tp / denom if denom else float("nan")


def macro_f1(y_true, y_pred, classes):
    vals = [f1_score(y_true, y_pred, c) for c in classes]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


@torch.no_grad()
def embed_and_logits(model, loader, device):
    model.eval()
    feats, logits, labels = [], [], []
    for inputs, local_y, _semantic, mask in loader:
        inputs = inputs.to(device)
        mask = mask.to(device)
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
    for inputs, local_y, _semantic, mask in loader:
        inputs = inputs.to(device)
        mask = mask.to(device)
        feat = (model.embed_prototype(inputs, mask)
                if hasattr(model, "embed_prototype") else model.embed(inputs, mask)[0])
        feats.append(feat.cpu())
        labels.append(local_y.reshape(-1).long())
    return torch.cat(feats, 0), torch.cat(labels, 0)


def class_means(feat, labels, num_classes):
    means, ids, counts = [], [], []
    for c in range(num_classes):
        pos = labels == c
        n = int(pos.sum())
        if n == 0:
            continue
        means.append(feat[pos].mean(dim=0))
        ids.append(c)
        counts.append(n)
    return torch.stack(means), ids, torch.tensor(counts, dtype=torch.float32)


def cos_rows(feat, protos):
    return (unit_rows(feat.to(protos.device)) @ unit_rows(protos).t()).cpu()


def main():
    parser = argparse.ArgumentParser(description="P1b 校准探针")
    parser.add_argument("--config", required=True)
    parser.add_argument("--setting", default=None)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--col-ratio", type=float, default=0.3)
    parser.add_argument("--eps", type=float, default=0.03)
    parser.add_argument("--top-k", type=int, default=2)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device if args.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    loaders, client_models, device, shared_dim = build_experiment(
        cfg, setting=args.setting, device_spec=str(device))
    ckpt = torch.load(os.path.join(args.run_dir, "best.pt"), map_location="cpu",
                      weights_only=False)
    motif_cfg = ckpt.get("config_effective", {}).get("motif") or {}
    bank = PersistentMotifBank(shared_dim, int(motif_cfg.get("num_slots", 16)), seed=0)
    if ckpt.get("motif") is not None:
        bank.load_state_dict(ckpt["motif"])
    slots = unit_rows(bank.slots.to(device))

    def sinkhorn_comp(residual):
        comp = sinkhorn_with_dustbin(ot_cost(residual, slots), col_ratio=args.col_ratio,
                                     eps=args.eps, iters=10)
        if args.top_k and args.top_k < comp.shape[1]:
            vals, idx = torch.topk(comp, args.top_k, dim=1)
            sparse = torch.zeros_like(comp)
            sparse.scatter_(1, idx, vals)
            comp = sparse / sparse.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return comp

    # ---------------- 数据准备 ----------------
    data, groups = {}, {}
    for cid in sorted(loaders):
        model = client_models[cid].to(device)
        state = ckpt["clients"][cid]
        load_state(model, state["shared"])
        load_state(model, state["private"])
        desc = load_client_desc(os.path.dirname(loaders[cid]["train"].dataset.inputs_path))
        K = len(desc["class_names"])
        feat_tr, y_tr = embed_only(model, loaders[cid]["train"], device)
        feat_va, logit_va, y_va = embed_and_logits(model, loaders[cid]["val"], device)
        feat_te, logit_te, y_te = embed_and_logits(model, loaders[cid]["test"], device)
        means, ids, counts = class_means(feat_tr, y_tr, K)
        decomp = two_level_decompose(means, ids, counts, 0)
        entry = {"desc": desc, "K": K, "feat_va": feat_va, "logit_va": logit_va,
                 "y_va": y_va, "feat_te": feat_te, "logit_te": logit_te, "y_te": y_te,
                 "means": dict(zip(ids, means)),
                 "counts": dict(zip(ids, [int(c) for c in counts])),
                 "seen": set(desc.get("seen_class_ids") or list(range(K)))}
        if decomp is not None:
            comp = sinkhorn_comp(decomp["residual"])
            entry.update({
                "normal": decomp["normal"], "d": decomp["d"],
                "gamma": dict(zip(decomp["fault_ids"], [float(v) for v in decomp["gamma"]])),
                "comp": dict(zip(decomp["fault_ids"], comp)),
                "fault_ids": list(decomp["fault_ids"])})
        data[cid] = entry
        groups.setdefault(tuple(desc["class_names"]), []).append(cid)

    def peers_of(cid):
        return [p for p in groups[tuple(data[cid]["desc"]["class_names"])] if p != cid]

    def peer_stats(cid, cls):
        a_num = torch.zeros(bank.num_slots, device=device)
        g_num, w_sum, q_num = 0.0, 0.0, torch.zeros(shared_dim, device=device)
        for p in peers_of(cid):
            if cls not in data[p].get("comp", {}):
                continue
            w = float(data[p]["counts"].get(cls, 1))
            a_num = a_num + w * data[p]["comp"][cls].to(device)
            g_num += w * float(data[p]["gamma"][cls])
            q_num = q_num + w * data[p]["means"][cls].to(device)
            w_sum += w
        if w_sum <= 0:
            return None
        return {"a": a_num / w_sum, "gamma": g_num / w_sum, "q_mean": q_num / w_sum}

    def alpha_variants(cid):
        """返回三种幅值比例 alpha（median / trimmed / 可靠性加权）。"""
        e = data[cid]
        ratios = []
        for c in e.get("comp", {}):
            peer = peer_stats(cid, c)
            if peer is None or abs(peer["gamma"]) < 1e-6:
                continue
            ratios.append(float(e["gamma"][c]) / peer["gamma"])
        if not ratios:
            return {"median": 1.0, "trimmed": 1.0, "weighted": 1.0}
        arr = np.array(ratios, dtype=float)
        median = float(np.median(arr))
        if len(arr) >= 3:
            s = np.sort(arr)[1:-1]
            trimmed = float(np.mean(s))
        else:
            trimmed = float(np.mean(arr))
        weighted = float(np.mean(arr))  # 占位，稍后用权重覆盖
        return {"median": median, "trimmed": trimmed, "weighted": weighted}

    def synth_peer(cid, cls, alpha):
        peer = peer_stats(cid, cls)
        if peer is None:
            return None
        e = data[cid]
        return (e["normal"].to(device) + alpha * peer["gamma"] * e["d"].to(device)
                + peer["a"] @ slots)

    def synth_own(cid, cls):
        e = data[cid]
        return (e["normal"].to(device) + float(e["gamma"][cls]) * e["d"].to(device)
                + e["comp"][cls].to(device) @ slots)

    # ---------------- 原型构造 ----------------
    def build_protos(cid, alpha_name="median"):
        e = data[cid]
        K, seen = e["K"], e["seen"]
        unseen = [c for c in range(K) if c not in seen]
        alpha = alpha_variants(cid)[alpha_name]
        protos = {}
        # direct / donor
        q = torch.zeros(K, shared_dim)
        for c in range(K):
            if c in e["means"]:
                q[c] = e["means"][c]
            else:
                peer = peer_stats(cid, c)
                if peer is not None:
                    q[c] = peer["q_mean"].cpu()
        protos["direct"] = q.to(device)
        # motif
        q = protos["direct"].clone()
        for c in range(K):
            if c in e.get("comp", {}):
                q[c] = synth_own(cid, c).cpu()
            elif c not in seen:
                proto = synth_peer(cid, c, alpha)
                if proto is not None:
                    q[c] = proto.cpu()
        protos["motif"] = q.to(device)
        # target oracle（诊断用）
        q = protos["direct"].clone()
        for c in unseen:
            pos = torch.where(e["y_te"] == c)[0]
            if len(pos) >= 4:
                half = len(pos) // 2
                q[c] = e["feat_te"][pos[:half]].mean(dim=0)
        protos["target"] = q.to(device)
        # shuffled：unseen 用 peer 合成、再打乱类映射
        q = protos["motif"].clone()
        perm = np.random.RandomState(7).permutation(len(unseen))
        for pos, c in enumerate(unseen):
            src = unseen[int(perm[pos])]
            if src == c:
                continue
            proto = synth_peer(cid, src, alpha)
            if proto is not None:
                q[c] = proto.cpu()
        protos["shuffled"] = q.to(device)
        return protos

    protos = {cid: {name: build_protos(cid, name)[name]
                    for name in ("direct", "motif", "target", "shuffled")}
              for cid in data}
    # gamma 变体：median/trimmed 两版 motif 原型
    for name in ("median", "trimmed"):
        for cid in data:
            e = data[cid]
            alpha = alpha_variants(cid)[name]
            q = protos[cid]["direct"].clone()
            for c in range(e["K"]):
                if c in e.get("comp", {}):
                    q[c] = synth_own(cid, c).cpu()
                elif c not in e["seen"]:
                    proto = synth_peer(cid, c, alpha)
                    if proto is not None:
                        q[c] = proto.cpu()
            protos[cid]["motif_" + name] = q.to(device)

    # ---------------- 校准与评测 ----------------
    def transferred_proto(cid, cls, variant):
        """用于 z-score / fold 的"迁移原型"：donor 或目标域 oracle。"""
        e = data[cid]
        if variant == "direct":
            peer = peer_stats(cid, cls)
            return None if peer is None else peer["q_mean"].to(device)
        if variant == "target":
            pos = torch.where(e["y_va"] == cls)[0]
            if len(pos) < 4:
                return None
            half = len(pos) // 2
            return e["feat_va"][pos[:half]].mean(dim=0).to(device)
        # motif 系：用 peer 合成
        alpha = alpha_variants(cid).get(variant.replace("motif_", ""), 1.0) \
            if variant.startswith("motif_") else alpha_variants(cid)["median"]
        return synth_peer(cid, cls, alpha)

    def head_moments(e):
        """VAL 真类 logits（故障类）的均值/方差。"""
        vals = []
        for c in sorted(e["seen"]):
            if c == 0:
                continue
            pos = torch.where(e["y_va"] == c)[0]
            if len(pos) == 0:
                continue
            vals.append(e["logit_va"][pos, c])
        if not vals:
            return 0.0, 1.0
        v = torch.cat(vals).float()
        return float(v.mean()), float(v.std().clamp_min(1e-3))

    def proto_moments(cid, variant):
        """VAL 上真类'迁移原型'余弦分的均值/方差（只取有 donor 的可见故障类）。"""
        e = data[cid]
        vals, classes = [], []
        for c in sorted(e["seen"]):
            if c == 0:
                continue
            proto = transferred_proto(cid, c, variant)
            if proto is None:
                continue
            pos = torch.where(e["y_va"] == c)[0]
            if len(pos) == 0:
                continue
            cos = unit_rows(e["feat_va"][pos].to(device)) @ unit_rows(proto).to(device)
            vals.append(cos.cpu())
            classes.append(c)
        if not vals:
            return (0.0, 1.0), classes
        v = torch.cat(vals).float()
        return (float(v.mean()), float(v.std().clamp_min(1e-3))), classes

    def calibrate_zscore(cid, variant):
        """留一可见故障类，网格搜索单 bias b；返回 b*, fold F1, b=0 F1。"""
        e = data[cid]
        mu_h, sig_h = head_moments(e)
        fold_classes = []
        for c in sorted(e["seen"]):
            if c == 0:
                continue
            if transferred_proto(cid, c, variant) is not None:
                fold_classes.append(c)
        if not fold_classes:
            return None
        z_head = (e["logit_va"] - mu_h) / sig_h
        per_class_cos = {}
        for c in fold_classes:
            proto = transferred_proto(cid, c, variant)
            per_class_cos[c] = unit_rows(e["feat_va"].to(device)) @ unit_rows(proto).to(device)
        results = {b: [] for b in B_GRID}
        for holdout in fold_classes:
            others = [c for c in fold_classes if c != holdout]
            if not others:
                mu_p, sig_p = 0.0, 1.0
            else:
                vals = []
                for c in others:
                    pos = torch.where(e["y_va"] == c)[0]
                    vals.append(per_class_cos[c][pos].cpu())
                v = torch.cat(vals).float()
                mu_p, sig_p = float(v.mean()), float(v.std().clamp_min(1e-3))
            base = z_head.clone()
            z_unseen = (per_class_cos[holdout].cpu() - mu_p) / sig_p
            allowed = sorted(e["seen"])
            for b in B_GRID:
                scores = base.clone()
                scores[:, holdout] = z_unseen + b
                allowed_mask = torch.full_like(scores, -1e9)
                allowed_mask[:, allowed] = 0.0
                pred = (scores + allowed_mask).argmax(dim=1).numpy()
                y = e["y_va"].numpy()
                seen_f1 = macro_f1(y, pred, [c for c in allowed if c != holdout])
                un_f1 = f1_score(y, pred, holdout)
                obj = 0.5 * seen_f1 + 0.5 * un_f1 if not np.isnan(un_f1) else seen_f1
                results[b].append(obj)
        mean_obj = {b: float(np.mean(v)) for b, v in results.items()}
        best_b = max(mean_obj, key=mean_obj.get)
        return {"b": best_b, "fold_obj": round(mean_obj[best_b], 4),
                "b0_obj": round(mean_obj[0.0], 4), "folds": fold_classes,
                "mu_h": mu_h, "sig_h": sig_h}

    def calibrate_two_temp(cid, variant):
        """双温度 + 单 bias 网格（对照）。"""
        e = data[cid]
        fold_classes = [c for c in sorted(e["seen"]) if c != 0
                        and transferred_proto(cid, c, variant) is not None]
        if not fold_classes:
            return None
        per_class_cos = {}
        for c in fold_classes:
            proto = transferred_proto(cid, c, variant)
            per_class_cos[c] = unit_rows(e["feat_va"].to(device)) @ unit_rows(proto).to(device)
        best = None
        allowed = sorted(e["seen"])
        for t_h in T_GRID:
            head = e["logit_va"] / t_h
            for t_p in T_GRID:
                prot = per_class_cos
                for b in B_COARSE:
                    objs = []
                    for holdout in fold_classes:
                        scores = head.clone()
                        scores[:, holdout] = prot[holdout].cpu() / t_p + b
                        mask = torch.full_like(scores, -1e9)
                        mask[:, allowed] = 0.0
                        pred = (scores + mask).argmax(dim=1).numpy()
                        y = e["y_va"].numpy()
                        seen_f1 = macro_f1(y, pred, [c for c in allowed if c != holdout])
                        un_f1 = f1_score(y, pred, holdout)
                        objs.append(0.5 * seen_f1 + 0.5 * un_f1
                                    if not np.isnan(un_f1) else seen_f1)
                    obj = float(np.mean(objs))
                    if best is None or obj > best["obj"]:
                        best = {"T_h": t_h, "T_p": t_p, "b": float(b),
                                "obj": round(obj, 4), "folds": fold_classes}
        return best

    def dual_predict(cid, variant, b, zscore=True, t_h=1.0, t_p=1.0, mask_target=False):
        e = data[cid]
        if zscore:
            mu_h, sig_h = head_moments(e)
            (mu_p, sig_p), classes = proto_moments(cid, variant)
            head = (e["logit_te"] - mu_h) / sig_h
            scores = head.clone()
            proto_scores = cos_rows(e["feat_te"], protos[cid][variant])
            for c in range(e["K"]):
                if c in e["seen"]:
                    continue
                scores[:, c] = (proto_scores[:, c] - mu_p) / sig_p + b
        else:
            scores = e["logit_te"] / t_h
            proto_scores = cos_rows(e["feat_te"], protos[cid][variant])
            for c in range(e["K"]):
                if c in e["seen"]:
                    continue
                scores[:, c] = proto_scores[:, c] / t_p + b
        pred = scores.argmax(dim=1).numpy()
        y = e["y_te"].numpy()
        seen = sorted(e["seen"])
        unseen = [c for c in range(e["K"]) if c not in e["seen"]]
        if mask_target:
            m = np.ones(len(y), dtype=bool)
            for c in unseen:
                pos = np.where(y == c)[0]
                if len(pos) >= 4:
                    m[pos[:len(pos) // 2]] = False
            pred, y = pred[m], y[m]
        return {"all": round(macro_f1(y, pred, list(range(e["K"]))), 4),
                "seen": round(macro_f1(y, pred, seen), 4),
                "unseen": (round(macro_f1(y, pred, unseen), 4) if unseen else None)}

    clients_with_fold, rows = [], {}
    for cid in sorted(data):
        e = data[cid]
        res = {"alpha": {k: round(v, 3) for k, v in alpha_variants(cid).items()},
               "rows": {}}
        # 单路读出（原始 cosine）
        for name in ("direct", "motif", "motif_median", "motif_trimmed", "target", "shuffled"):
            if name not in protos[cid]:
                continue
            cos = cos_rows(e["feat_te"], protos[cid][name])
            pred = cos.argmax(dim=1).numpy()
            y = e["y_te"].numpy()
            seen = sorted(e["seen"])
            unseen = [c for c in range(e["K"]) if c not in e["seen"]]
            if name == "target":
                m = np.ones(len(y), dtype=bool)
                for c in unseen:
                    pos = np.where(y == c)[0]
                    if len(pos) >= 4:
                        m[pos[:len(pos) // 2]] = False
                y_eval, pred_eval = y[m], pred[m]
            else:
                y_eval, pred_eval = y, pred
            res["rows"]["read_" + name] = {
                "all": round(macro_f1(y_eval, pred_eval, list(range(e["K"]))), 4),
                "seen": round(macro_f1(y_eval, pred_eval, seen), 4),
                "unseen": (round(macro_f1(y_eval, pred_eval, unseen), 4)
                           if unseen else None)}
        # 双路：每个 variant 用 z-score 校准
        for variant, name in (("direct", "dual_z_direct"), ("motif", "dual_z_motif"),
                              ("motif_median", "dual_z_motif_median"),
                              ("motif_trimmed", "dual_z_motif_trimmed"),
                              ("target", "dual_z_target"), ("shuffled", "dual_z_shuffled")):
            if variant not in protos[cid]:
                continue
            calib = calibrate_zscore(cid, variant)
            if calib is None:
                res["rows"][name] = {"all": None, "seen": None, "unseen": None,
                                     "note": "no donor fold"}
                continue
            if variant == "target":
                metrics = dual_predict(cid, variant, calib["b"], mask_target=True)
            else:
                metrics = dual_predict(cid, variant, calib["b"])
            metrics.update({"b": calib["b"], "fold_obj": calib["fold_obj"],
                            "b0_fold_obj": calib["b0_obj"]})
            b0 = dual_predict(cid, variant, 0.0)
            metrics["b0_all"] = b0["all"]
            metrics["b0_seen"] = b0["seen"]
            metrics["b0_unseen"] = b0["unseen"]
            res["rows"][name] = metrics
        # 双温度对照（motif）
        if "motif" in protos[cid]:
            tt = calibrate_two_temp(cid, "motif")
            if tt is not None:
                m = dual_predict(cid, "motif", tt["b"], zscore=False,
                                 t_h=tt["T_h"], t_p=tt["T_p"])
                m.update({"T_h": tt["T_h"], "T_p": tt["T_p"], "b": tt["b"],
                          "fold_obj": tt["obj"]})
                res["rows"]["dual_2temp_motif"] = m
                clients_with_fold.append(cid)
        rows[cid] = res

    # ---------------- 汇总 ----------------
    names = ["read_direct", "read_motif", "read_motif_median", "read_motif_trimmed",
             "read_target", "read_shuffled",
             "dual_z_direct", "dual_z_motif", "dual_z_motif_median",
             "dual_z_motif_trimmed", "dual_z_target", "dual_z_shuffled",
             "dual_2temp_motif"]
    summary = {}
    for name in names:
        vals = {k: [] for k in ("all", "seen", "unseen")}
        for cid in rows:
            r = rows[cid]["rows"].get(name)
            if not r:
                continue
            for k in vals:
                if r.get(k) is not None:
                    vals[k].append(r[k])
        if not vals["all"]:
            continue
        summary[name] = {k: (round(float(np.mean(v)), 4) if v else None)
                         for k, v in vals.items()}
    print("== P1b summary (client mean, n=%d; folds=%d clients) ==" %
          (len(rows), len(clients_with_fold)))
    for name, s in summary.items():
        print("%-22s all=%s seen=%s unseen=%s"
              % (name, s["all"], s["seen"], s["unseen"]))
    print("== per client ==")
    for cid in sorted(rows):
        line = "%-9s " % cid
        for name in names:
            r = rows[cid]["rows"].get(name)
            if r and r.get("all") is not None:
                line += "%s:%.3f/%.3f/%s " % (
                    name.replace("dual_z_", "dz_").replace("read_", "r_"),
                    r["all"], r["seen"],
                    "n/a" if r["unseen"] is None else "%.3f" % r["unseen"])
        print(line)

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        payload = {"summary": summary,
                   "per_client": {cid: rows[cid] for cid in rows},
                   "clients_with_fold": clients_with_fold,
                   "ot": {"col_ratio": args.col_ratio, "eps": args.eps,
                          "top_k": args.top_k},
                   "note": "target oracle 仅诊断上界；Normal 恒为 seen"}
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
