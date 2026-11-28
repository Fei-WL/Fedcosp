"""P1c：同空间原型路由（seen/unseen gating），避免 head logits 与余弦分数硬比。

路由：r(x) = max_{u∈unseen} cos(h(x), q̂_u) − max_{c∈seen} cos(h(x), q_c^local)
      r(x) > m → 走 unseen 分支（argmax 未见原型），否则走本地 head（argmax seen logits）。
m 用"留一可见故障类"pseudo-unseen fold 在 VAL 上按 balanced accuracy 校准；
无 fold 的客户端用全局 fallback，并单独报告。

四条：gate_target（路由上限）/ gate_direct / gate_motif / gate_shuffled（20 次置换）。
诊断：路由 AUROC、seen→unseen 误路由率、unseen→seen 漏路由率、完美路由参考。

用法：
  python -m scripts.analysis.eval_p1c_gate \
    --config configs/v2/setting1_local.json --setting Setting1_B \
    --run-dir outputs/v2/setting1/m1/B_motif_shared --out outputs/v2/setting1/m1/p1c.json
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


def macro_f1(y_true, y_pred, classes):
    vals = []
    for c in classes:
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        den = 2 * tp + fp + fn
        vals.append(2.0 * tp / den if den else float("nan"))
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def auroc(scores, labels):
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    pos, neg = scores[labels], scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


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
    parser = argparse.ArgumentParser(description="P1c 同空间原型路由")
    parser.add_argument("--config", required=True)
    parser.add_argument("--setting", default=None)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--col-ratio", type=float, default=0.3)
    parser.add_argument("--eps", type=float, default=0.03)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--shuffles", type=int, default=20)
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
            entry.update({"normal": decomp["normal"], "d": decomp["d"],
                          "gamma": dict(zip(decomp["fault_ids"],
                                            [float(v) for v in decomp["gamma"]])),
                          "comp": dict(zip(decomp["fault_ids"], comp)),
                          "fault_ids": list(decomp["fault_ids"])})
        data[cid] = entry
        groups.setdefault(tuple(desc["class_names"]), []).append(cid)

    def peers_of(cid):
        return [p for p in groups[tuple(data[cid]["desc"]["class_names"])] if p != cid]

    def peer_stats(cid, cls):
        a = torch.zeros(bank.num_slots, device=device)
        g, w, q = 0.0, 0.0, torch.zeros(shared_dim, device=device)
        for p in peers_of(cid):
            if cls not in data[p].get("comp", {}):
                continue
            wj = float(data[p]["counts"].get(cls, 1))
            a = a + wj * data[p]["comp"][cls].to(device)
            g += wj * float(data[p]["gamma"][cls])
            q = q + wj * data[p]["means"][cls].to(device)
            w += wj
        if w <= 0:
            return None
        return {"a": a / w, "gamma": g / w, "q_mean": q / w}

    def alpha_of(cid):
        e = data[cid]
        ratios = []
        for c in e.get("comp", {}):
            p = peer_stats(cid, c)
            if p is None or abs(p["gamma"]) < 1e-6:
                continue
            ratios.append(float(e["gamma"][c]) / p["gamma"])
        return float(np.median(ratios)) if ratios else 1.0

    def own_proto(cid, cls):
        return data[cid]["means"][cls].to(device)

    def synth_peer(cid, cls, alpha=None):
        p = peer_stats(cid, cls)
        if p is None:
            return None
        e = data[cid]
        alpha = alpha_of(cid) if alpha is None else alpha
        return (e["normal"].to(device) + alpha * p["gamma"] * e["d"].to(device)
                + p["a"] @ slots)

    def build_unseen_protos(cid, variant, seed=0):
        """返回 {unseen_cls: proto tensor}。"""
        e = data[cid]
        unseen = [c for c in range(e["K"]) if c not in e["seen"]]
        out = {}
        if variant == "target":
            for c in unseen:
                pos = torch.where(e["y_te"] == c)[0]
                if len(pos) >= 4:
                    out[c] = e["feat_te"][pos[:len(pos) // 2]].mean(dim=0).to(device)
            return out
        if variant == "direct":
            for c in unseen:
                p = peer_stats(cid, c)
                if p is not None:
                    out[c] = p["q_mean"].to(device)
            return out
        # motif / shuffled
        perm = np.random.RandomState(seed).permutation(len(unseen))
        for pos, c in enumerate(unseen):
            src = c if variant == "motif" else unseen[int(perm[pos])]
            proto = synth_peer(cid, src)
            if proto is not None:
                out[c] = proto
        return out

    def seen_scores(feat, cid):
        e = data[cid]
        seen = sorted(e["seen"])
        protos = torch.stack([own_proto(cid, c) for c in seen])
        cos = unit_rows(feat.to(device)) @ unit_rows(protos).t()
        return cos, seen

    def unseen_scores(feat, protos):
        keys = sorted(protos)
        if not keys:
            return None, []
        mat = torch.stack([protos[c] for c in keys])
        cos = unit_rows(feat.to(device)) @ unit_rows(mat).t()
        return cos, keys

    # ---- 路由阈值校准（留一可见故障类）----
    def calibrate_gate(cid, variant):
        e = data[cid]
        cos_va, seen = seen_scores(e["feat_va"], cid)
        # 每个可见故障类在"自身本地原型"下的分数用于构造 seen 侧
        # fold：把 holdout 当作 unseen，其原型用迁移/合成
        fold_vals = []
        for holdout in [c for c in seen if c != 0]:
            if variant == "target":
                pos = torch.where(e["y_va"] == holdout)[0]
                if len(pos) < 4:
                    continue
                proto = e["feat_va"][pos[:len(pos) // 2]].mean(dim=0).to(device)
                # 评估用后半段
                eval_idx = torch.zeros(len(e["y_va"]), dtype=torch.bool)
                eval_idx[pos[len(pos) // 2:]] = True
            else:
                proto = (synth_peer(cid, holdout, alpha_of(cid))
                         if variant != "direct" else
                         (peer_stats(cid, holdout)["q_mean"].to(device)
                          if peer_stats(cid, holdout) is not None else None))
                if proto is None:
                    continue
                eval_idx = torch.ones(len(e["y_va"]), dtype=torch.bool)
            # seen 侧：其余可见类本地原型
            other_seen = [c for c in seen if c != holdout]
            seen_cos = unit_rows(e["feat_va"].to(device)) @ unit_rows(
                torch.stack([own_proto(cid, c) for c in other_seen])).t()
            un_cos = (unit_rows(e["feat_va"].to(device))
                      @ unit_rows(proto.unsqueeze(0)).t()).squeeze(1)
            r = un_cos.max(dim=1).values - seen_cos.max(dim=1).values
            y = e["y_va"].numpy()
            label = (y == holdout)
            r_np, label = r.cpu().numpy()[eval_idx.numpy()], label[eval_idx.numpy()]
            best = None
            for m in M_GRID:
                pred = r_np > m
                if label.sum() == 0 or (~label).sum() == 0:
                    continue
                tpr = float((pred & label).sum()) / float(label.sum())
                tnr = float((~pred & ~label).sum()) / float((~label).sum())
                bacc = 0.5 * (tpr + tnr)
                if best is None or bacc > best[1]:
                    best = (float(m), bacc)
            if best is not None:
                fold_vals.append(best[0])
        if not fold_vals:
            return None
        return {"m": float(np.median(fold_vals)), "folds": len(fold_vals)}

    # ---- 预先校准所有客户端（供全局/组级 fallback 与收缩）----
    all_calib, key_of = {}, {}
    for cid in sorted(data):
        all_calib[cid] = {v: calibrate_gate(cid, v) for v in ("target", "direct", "motif")}
        key_of[cid] = tuple(data[cid]["desc"]["class_names"])
    global_medians, group_medians = {}, {}
    for variant in ("target", "direct", "motif"):
        vals = [all_calib[cid][variant]["m"] for cid in data
                if all_calib[cid][variant] is not None]
        global_medians[variant] = float(np.median(vals)) if vals else 0.0
        gm = {}
        for key, cids in groups.items():
            vv = [all_calib[cid][variant]["m"] for cid in cids
                  if all_calib[cid][variant] is not None]
            if len(vv) >= 2:
                gm[key] = float(np.median(vv))
        group_medians[variant] = gm
    print("global fallback m:", {k: round(v, 3) for k, v in global_medians.items()})

    # ---- 客户端评测 ----
    client_rows = {}
    for cid in sorted(data):
        e = data[cid]
        y = e["y_te"].numpy()
        seen = sorted(e["seen"])
        unseen = [c for c in range(e["K"]) if c not in e["seen"]]
        label_unseen = np.isin(y, unseen)
        rows = {}
        # 本地头（seen 内 argmax）
        seen_mask = torch.full_like(e["logit_te"], -1e9)
        seen_mask[:, seen] = 0.0
        head_pred = (e["logit_te"] + seen_mask).argmax(dim=1).numpy()
        head_pred_all = e["logit_te"].argmax(dim=1).numpy()
        rows["head"] = {"all": macro_f1(y, head_pred_all, list(range(e["K"]))),
                        "seen": macro_f1(y, head_pred_all, seen),
                        "unseen": macro_f1(y, head_pred_all, unseen) if unseen else None}
        variants = {"target": "gate_target", "direct": "gate_direct",
                    "motif": "gate_motif"}
        calib = {}
        for variant in variants:
            base = all_calib[cid][variant]
            prior = group_medians[variant].get(key_of[cid],
                                               global_medians[variant])
            if base is not None:
                calib[variant] = {"m": 0.5 * base["m"] + 0.5 * prior,
                                  "raw_m": base["m"], "folds": base["folds"],
                                  "source": "fold+shrink"}
            else:
                calib[variant] = {"m": prior, "raw_m": None, "folds": 0,
                                  "source": "group/global fallback"}
        for variant, name in variants.items():
            protos = build_unseen_protos(cid, variant)
            if not protos:
                rows[name] = {"all": None, "seen": None, "unseen": None,
                              "note": "no prototypes"}
                continue
            un_cos, un_keys = unseen_scores(e["feat_te"], protos)
            seen_cos, seen_keys = seen_scores(e["feat_te"], cid)
            r = (un_cos.max(dim=1).values - seen_cos.max(dim=1).values).cpu().numpy()
            m = calib[variant]["m"]
            route = r > m
            pred = head_pred.copy()
            un_pred = np.array(un_keys)[un_cos.argmax(dim=1).cpu().numpy()]
            pred[route] = un_pred[route]
            if variant == "target":
                m_eval = np.ones(len(y), dtype=bool)
                for c in unseen:
                    pos = np.where(y == c)[0]
                    if len(pos) >= 4:
                        m_eval[pos[:len(pos) // 2]] = False
                y_e, pred_e, r_e, lab_e = y[m_eval], pred[m_eval], r[m_eval], label_unseen[m_eval]
            else:
                y_e, pred_e, r_e, lab_e = y, pred, r, label_unseen
            a = auroc(r_e, lab_e)
            # 误路由
            seen_samples = ~lab_e
            un_samples = lab_e
            mis_seen = float(((r_e > m) & seen_samples).sum()) / max(1, int(seen_samples.sum()))
            miss_un = float(((r_e <= m) & un_samples).sum()) / max(1, int(un_samples.sum()))
            rows[name] = {"all": round(macro_f1(y_e, pred_e, list(range(e["K"]))), 4),
                          "seen": round(macro_f1(y_e, pred_e, seen), 4),
                          "unseen": (round(macro_f1(y_e, pred_e, unseen), 4)
                                     if unseen else None),
                          "m": round(m, 3),
                          "m_raw": (None if calib[variant]["raw_m"] is None
                                    else round(calib[variant]["raw_m"], 3)),
                          "m_source": calib[variant]["source"],
                          "folds": calib[variant]["folds"],
                          "auroc": None if np.isnan(a) else round(a, 4),
                          "misroute_seen": round(mis_seen, 4),
                          "miss_unseen": round(miss_un, 4)}
            # 完美路由参考：只用于对比路由损失（同样做 target 掩码）
            pred_ideal = head_pred.copy()
            pred_ideal[label_unseen] = un_pred[label_unseen]
            if variant == "target":
                rows[name + "_ideal"] = {
                    "all": round(macro_f1(y_e, pred_ideal[m_eval], list(range(e["K"]))), 4),
                    "seen": round(macro_f1(y_e, pred_ideal[m_eval], seen), 4),
                    "unseen": (round(macro_f1(y_e, pred_ideal[m_eval], unseen), 4)
                               if unseen else None)}
            else:
                rows[name + "_ideal"] = {
                    "all": round(macro_f1(y, pred_ideal, list(range(e["K"]))), 4),
                    "seen": round(macro_f1(y, pred_ideal, seen), 4),
                    "unseen": (round(macro_f1(y, pred_ideal, unseen), 4)
                               if unseen else None)}
        # shuffled：多次置换
        vals = {"all": [], "seen": [], "unseen": []}
        calib_s = calib["motif"]
        for seed in range(args.shuffles):
            protos = build_unseen_protos(cid, "shuffled", seed=seed)
            if not protos:
                continue
            un_cos, un_keys = unseen_scores(e["feat_te"], protos)
            seen_cos, _ = seen_scores(e["feat_te"], cid)
            r = (un_cos.max(dim=1).values - seen_cos.max(dim=1).values).cpu().numpy()
            m = calib_s["m"]
            route = r > m
            pred = head_pred.copy()
            un_pred = np.array(un_keys)[un_cos.argmax(dim=1).cpu().numpy()]
            pred[route] = un_pred[route]
            vals["all"].append(macro_f1(y, pred, list(range(e["K"]))))
            vals["seen"].append(macro_f1(y, pred, seen))
            vals["unseen"].append(macro_f1(y, pred, unseen) if unseen else float("nan"))
        rows["gate_shuffled"] = {k: (round(float(np.nanmean(v)), 4) if v else None)
                                 for k, v in vals.items()}
        rows["gate_shuffled_std"] = {k: (round(float(np.nanstd(v)), 4) if v else None)
                                     for k, v in vals.items()}
        client_rows[cid] = {"rows": rows, "n_seen": len(seen), "n_unseen": len(unseen)}

    names = ["head", "gate_target", "gate_target_ideal", "gate_direct",
             "gate_motif", "gate_motif_ideal", "gate_shuffled"]
    summary = {}
    for name in names:
        agg = {k: [] for k in ("all", "seen", "unseen")}
        for cid in client_rows:
            r = client_rows[cid]["rows"].get(name)
            if not r or r.get("all") is None:
                continue
            for k in agg:
                if r.get(k) is not None:
                    agg[k].append(r[k])
        summary[name] = {k: (round(float(np.mean(v)), 4) if v else None)
                         for k, v in agg.items()}
    print("== P1c summary (client mean) ==")
    for name, s in summary.items():
        print("%-14s all=%s seen=%s unseen=%s" % (name, s["all"], s["seen"], s["unseen"]))
    # 逐组汇总
    group_summary = {}
    for key, cids in groups.items():
        agg = {}
        for name in names:
            vals = {k: [] for k in ("all", "seen", "unseen")}
            for cid in cids:
                r = client_rows[cid]["rows"].get(name)
                if not r or r.get("all") is None:
                    continue
                for k in vals:
                    if r.get(k) is not None:
                        vals[k].append(r[k])
            if vals["all"]:
                agg[name] = {k: round(float(np.mean(v)), 4)
                             for k, v in vals.items() if v}
        group_summary[str(key)] = agg
    print("== per group ==")
    for key, agg in group_summary.items():
        print(key[0].split(",")[0] if key else "group")
        for name in names:
            if name in agg:
                print("  %-18s all=%s seen=%s unseen=%s"
                      % (name, agg[name].get("all"), agg[name].get("seen"),
                         agg[name].get("unseen")))

    print("== per client ==")
    for cid in sorted(client_rows):
        line = "%-9s " % cid
        for name in names:
            r = client_rows[cid]["rows"].get(name)
            if r and r.get("all") is not None:
                extra = ""
                if r.get("auroc") is not None:
                    extra = " auroc=%.2f m=%s" % (r["auroc"], r.get("m"))
                line += "%s:%.3f/%.3f/%s%s " % (
                    name.replace("gate_", ""), r["all"], r["seen"],
                    "n/a" if r["unseen"] is None else "%.3f" % r["unseen"], extra)
        print(line)

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        payload = {"summary": summary, "per_group": group_summary,
                   "per_client": client_rows,
                   "note": "同空间余弦路由；target 仅诊断上界；shuffled=20 次置换均值；"
                           "m 向组级/全局先验收缩"}
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
