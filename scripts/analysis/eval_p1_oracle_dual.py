"""P1：三级 oracle + 双路读出（ADPR）探针。

不重训，在已有 best.pt 上做后处理：
  * 单路读出：本地头 / 直接类均值 / motif 合成 / target oracle
  * 三级 oracle：target（目标客户端隐藏类数据算原型）/ donor（同组真实类原型）/ motif（合成）
  * 双路读出：已见类用本地头 logits，缺失类用原型分数 cos/τ + b；
    τ、b 用"留一可见类"在 VAL 上模拟缺失类校准（真实 VAL 只有已见类）。
  * 对照：直接类均值双路、shuffled 组合双路、target oracle 双路（上界）。

用法：
  python -m scripts.analysis.eval_p1_oracle_dual \
    --config configs/v2/setting1_local.json --setting Setting1_B \
    --run-dir outputs/v2/setting1/m1/B_motif_shared --out outputs/v2/setting1/m1/p1.json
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

TAUS = (0.05, 0.1, 0.2, 0.35, 0.5, 1.0)
BIASES = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)


def macro_f1(y_true, y_pred, classes):
    f1s = []
    for c in classes:
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append(2.0 * tp / denom if denom else float("nan"))
    vals = [v for v in f1s if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


@torch.no_grad()
def embed_and_logits(model, loader, device):
    model.eval()
    feats, logits, labels = [], [], []
    for inputs, local_y, _semantic, mask in loader:
        inputs = inputs.to(device)
        mask = mask.to(device)
        out = model(inputs, mask)
        if hasattr(model, "embed_prototype"):
            feat = model.embed_prototype(inputs, mask)
        else:
            feat, _private = model.embed(inputs, mask)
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
        if hasattr(model, "embed_prototype"):
            feat = model.embed_prototype(inputs, mask)
        else:
            feat, _private = model.embed(inputs, mask)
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


def decompose(means, ids, counts, normal_index=0):
    decomp = two_level_decompose(means, ids, counts, normal_index)
    if decomp is None:
        return None
    return decomp


def main():
    parser = argparse.ArgumentParser(description="P1 三级 oracle + 双路读出")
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
    num_slots = int(motif_cfg.get("num_slots", 16))
    bank = PersistentMotifBank(shared_dim, num_slots, seed=0)
    if ckpt.get("motif") is not None:
        bank.load_state_dict(ckpt["motif"])
    slots = unit_rows(bank.slots.to(device))

    def sinkhorn_comp(residual):
        cost = ot_cost(residual, slots)
        comp = sinkhorn_with_dustbin(cost, col_ratio=args.col_ratio, eps=args.eps,
                                     iters=10)
        if args.top_k and args.top_k < comp.shape[1]:
            vals, idx = torch.topk(comp, args.top_k, dim=1)
            sparse = torch.zeros_like(comp)
            sparse.scatter_(1, idx, vals)
            comp = sparse / sparse.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return comp

    # ---------------- 1) 每个客户端的 TRAIN/VAL/TEST 表征 ----------------
    data = {}
    groups = {}
    for client_id in sorted(loaders):
        model = client_models[client_id].to(device)
        state = ckpt["clients"][client_id]
        load_state(model, state["shared"])
        load_state(model, state["private"])
        desc = load_client_desc(os.path.dirname(loaders[client_id]["train"].dataset.inputs_path))
        num_classes = len(desc["class_names"])
        feat_train, y_train = embed_only(model, loaders[client_id]["train"], device)
        feat_val, logit_val, y_val = embed_and_logits(model, loaders[client_id]["val"], device)
        feat_test, logit_test, y_test = embed_and_logits(model, loaders[client_id]["test"], device)
        means, ids, counts = class_means(feat_train, y_train, num_classes)
        decomp = decompose(means, ids, counts)
        entry = {"desc": desc, "num_classes": num_classes, "model": model,
                 "feat_val": feat_val, "logit_val": logit_val, "y_val": y_val,
                 "feat_test": feat_test, "logit_test": logit_test, "y_test": y_test,
                 "means_all": dict(zip(ids, [m for m in means])),
                 "counts_all": dict(zip(ids, [int(c) for c in counts])),
                 "seen": set(desc.get("seen_class_ids") or list(range(num_classes))),
                 "bank_slots": slots}
        if decomp is not None:
            comp = sinkhorn_comp(decomp["residual"])
            entry.update({
                "normal": decomp["normal"], "d": decomp["d"],
                "gamma": dict(zip(decomp["fault_ids"],
                                  [float(v) for v in decomp["gamma"]])),
                "comp": dict(zip(decomp["fault_ids"], comp)),
                "fault_ids": list(decomp["fault_ids"])})
        data[client_id] = entry
        groups.setdefault(tuple(desc["class_names"]), []).append(client_id)

    def peers_of(client_id):
        key = tuple(data[client_id]["desc"]["class_names"])
        return [p for p in groups[key] if p != client_id]

    def peer_class_stats(client_id, cls):
        """同组其它客户端对类 cls 的加权 (a_bar, gamma_bar, q_mean)。"""
        a_num = torch.zeros(num_slots, device=device)
        g_num, w_sum, q_num = 0.0, 0.0, torch.zeros(shared_dim, device=device)
        for p in peers_of(client_id):
            if cls not in data[p]["comp"]:
                continue
            w = float(data[p]["counts_all"].get(cls, 1))
            a_num = a_num + w * data[p]["comp"][cls].to(device)
            g_num += w * float(data[p]["gamma"][cls])
            q_num = q_num + w * data[p]["means_all"][cls].to(device)
            w_sum += w
        if w_sum <= 0:
            return None
        return {"a": a_num / w_sum, "gamma": g_num / w_sum, "q_mean": q_num / w_sum}

    def alpha_calibration(client_id, exclude=None):
        ratios = []
        for c in [c for c in data[client_id].get("comp", {})
                  if c in data[client_id]["seen"] and c != exclude]:
            peer = peer_class_stats(client_id, c)
            if peer is None or abs(peer["gamma"]) < 1e-6:
                continue
            ratios.append(float(data[client_id]["gamma"][c]) / peer["gamma"])
        return float(np.median(ratios)) if ratios else 1.0

    def synth_from_peers(client_id, cls, alpha=None, exclude=None):
        peer = peer_class_stats(client_id, cls)
        if peer is None:
            return None
        if alpha is None:
            alpha = alpha_calibration(client_id, exclude=exclude)
        normal = data[client_id]["normal"].to(device)
        d = data[client_id]["d"].to(device)
        return normal + alpha * peer["gamma"] * d + peer["a"] @ slots

    def synth_own(client_id, cls):
        normal = data[client_id]["normal"].to(device)
        d = data[client_id]["d"].to(device)
        return (normal + float(data[client_id]["gamma"][cls]) * d
                + data[client_id]["comp"][cls].to(device) @ slots)

    # ---------------- 2) 构造各类原型（TEST 用） ----------------
    def build_prototypes(client_id):
        e = data[client_id]
        K = e["num_classes"]
        seen = e["seen"]
        unseen = [c for c in range(K) if c not in seen]
        out = {}

        # direct: seen = own mean, unseen = peer mean
        q = torch.zeros(K, shared_dim)
        for c in range(K):
            if c in e["means_all"]:
                q[c] = e["means_all"][c]
            else:
                peer = peer_class_stats(client_id, c)
                if peer is not None:
                    q[c] = peer["q_mean"]
        out["direct"] = q.to(device)

        # motif: seen = own synth, unseen = peer synth (alpha calibrated)
        alpha = alpha_calibration(client_id)
        q = torch.zeros(K, shared_dim)
        for c in range(K):
            if c in e.get("comp", {}):
                q[c] = synth_own(client_id, c)
            elif c in seen:
                continue
            else:
                proto = synth_from_peers(client_id, c, alpha=alpha)
                if proto is not None:
                    q[c] = proto
        out["motif"] = q.to(device)

        # target oracle: seen = own mean, unseen = 目标客户端缺失类数据（TEST 前半）原型
        q = out["direct"].clone()
        for c in unseen:
            pos = torch.where(e["y_test"] == c)[0]
            if len(pos) < 4:
                continue
            half = len(pos) // 2
            q[c] = e["feat_test"][pos[:half]].mean(dim=0).to(device)
        out["target"] = q.to(device)

        # shuffled: 把 unseen 类的组合权重在 unseen 类之间打乱（同组对照）
        q = out["motif"].clone()
        perm = np.random.RandomState(123).permutation(len(unseen))
        for pos, c in enumerate(unseen):
            src = unseen[int(perm[pos])]
            if src == c or src not in e.get("comp", {}):
                continue
            normal = e["normal"].to(device)
            d = e["d"].to(device)
            peer = peer_class_stats(client_id, src)
            if peer is None:
                continue
            q[c] = normal + alpha * peer["gamma"] * d + peer["a"] @ slots
        out["shuffled"] = q
        return out

    protos = {cid: build_prototypes(cid) for cid in data}

    # ---------------- 3) 单路读出 ----------------
    def readout_scores(feat, proto, tau=1.0, bias=0.0):
        return (unit_rows(feat.to(device)) @ unit_rows(proto.to(device)).t()) / tau + bias

    def predict(scores, allowed=None):
        if allowed is not None:
            mask = torch.full_like(scores, -1e9)
            mask[:, allowed] = 0.0
            scores = scores + mask
        return scores.argmax(dim=1).cpu().numpy()

    results = {}
    for cid in data:
        e = data[cid]
        y = e["y_test"].numpy()
        seen = sorted(e["seen"])
        unseen = [c for c in range(e["num_classes"]) if c not in e["seen"]]
        rows = {}

        # 本地头
        pred = e["logit_test"].argmax(dim=1).numpy()
        rows["local_head"] = {"all": macro_f1(y, pred, list(range(e["num_classes"]))),
                              "seen": macro_f1(y, pred, seen),
                              "unseen": macro_f1(y, pred, unseen) if unseen else None}
        # 单路原型读出
        eval_mask = np.ones(len(y), dtype=bool)
        for c in unseen:
            pos = np.where(y == c)[0]
            if len(pos) >= 4:
                eval_mask[pos[:len(pos) // 2]] = False
        for name in ("direct", "motif", "target", "shuffled"):
            pred = predict(readout_scores(e["feat_test"], protos[cid][name]))
            if name == "target":
                pred_eval, y_eval = pred[eval_mask], y[eval_mask]
            else:
                pred_eval, y_eval = pred, y
            rows["read_" + name] = {"all": macro_f1(y_eval, pred_eval,
                                                    list(range(e["num_classes"]))),
                                    "seen": macro_f1(y_eval, pred_eval, seen),
                                    "unseen": (macro_f1(y_eval, pred_eval, unseen)
                                               if unseen else None)}
        results[cid] = {"rows": rows, "n_seen": len(seen), "n_unseen": len(unseen),
                        "alpha": round(alpha_calibration(cid), 3),
                        "eval_mask": eval_mask}

    # ---------------- 4) 双路读出 + 留一可见类校准 ----------------
    def pseudo_unseen_proto(client_id, holdout, variant):
        """模拟：把 holdout 类当作缺失，构造它的原型（不同 variant）。"""
        e = data[client_id]
        if variant == "target":
            # VAL 前半段真实原型
            pos = torch.where(e["y_val"] == holdout)[0]
            if len(pos) < 4:
                return None
            half = len(pos) // 2
            return e["feat_val"][pos[:half]].mean(dim=0).to(device), e["y_val"]
        if variant == "direct":
            peer = peer_class_stats(client_id, holdout)
            return (peer["q_mean"] if peer is not None else None), e["y_val"]
        # motif：用"去掉 holdout 后"的自身分解 + 同组 peer 统计
        remaining = [c for c in e.get("fault_ids", []) if c != holdout]
        if len(remaining) < 2:
            return None
        ids = [0] + remaining
        means = torch.stack([e["means_all"][c] for c in ids])
        counts = torch.tensor([float(e["counts_all"][c]) for c in ids])
        decomp = decompose(means, ids, counts)
        if decomp is None:
            return None
        comp = sinkhorn_comp(decomp["residual"])
        peer = peer_class_stats(client_id, holdout)
        if peer is None:
            return None
        ratios = []
        for pos, c in enumerate(remaining):
            p = peer_class_stats(client_id, c)
            if p is None or abs(p["gamma"]) < 1e-6:
                continue
            ratios.append(float(decomp["gamma"][pos]) / p["gamma"])
        alpha = float(np.median(ratios)) if ratios else 1.0
        proto = (decomp["normal"].to(device) + alpha * peer["gamma"] * decomp["d"].to(device)
                 + peer["a"].to(device) @ slots)
        return proto, e["y_val"]

    def calibrate_dual(client_id, variant):
        """留一可见类校准 τ/b；返回 (tau, bias, folds_used)。"""
        e = data[client_id]
        fold_classes = [c for c in sorted(e["seen"]) if c != 0]
        best = (None, None, 0.0, 0)
        for tau in TAUS:
            for bias in BIASES:
                scores_total = 0.0
                used = 0
                for holdout in fold_classes:
                    pseudo = pseudo_unseen_proto(client_id, holdout, variant)
                    if pseudo is None or pseudo[0] is None:
                        continue
                    proto, y_val = pseudo
                    scores = e["logit_val"].clone()
                    cos = unit_rows(e["feat_val"].to(device)) @ unit_rows(proto.to(device))
                    scores[:, holdout] = (cos / tau + bias).cpu()
                    allowed = [c for c in sorted(e["seen"])]
                    pred = predict(scores, allowed=allowed)
                    f1 = macro_f1(y_val.numpy(), pred, allowed)
                    scores_total += f1
                    used += 1
                if used and (best[2] is None or scores_total / used > best[2]):
                    best = (tau, bias, scores_total / used, used)
        return best

    for cid in data:
        e = data[cid]
        y = e["y_test"].numpy()
        seen = sorted(e["seen"])
        unseen = [c for c in range(e["num_classes"]) if c not in e["seen"]]
        proto_set = protos[cid]
        for variant in ("direct", "motif", "target", "shuffled"):
            tau, bias, fold_score, used = calibrate_dual(cid, variant)
            if tau is None:
                continue
            scores = e["logit_test"].clone()
            if variant == "shuffled":
                tau, bias, _, _ = calibrate_dual(cid, "motif") or (0.35, 0.0, 0.0, 0)
            cos = unit_rows(e["feat_test"].to(device)) @ unit_rows(proto_set[variant].to(device)).t()
            for c in unseen:
                scores[:, c] = (cos[:, c] / tau + bias).cpu()
            pred = predict(scores)
            if variant == "target":
                mask = results[cid]["eval_mask"]
                pred_eval, y_eval = pred[mask], y[mask]
            else:
                pred_eval, y_eval = pred, y
            results[cid]["rows"]["dual_" + variant] = {
                "all": macro_f1(y_eval, pred_eval, list(range(e["num_classes"]))),
                "seen": macro_f1(y_eval, pred_eval, seen),
                "unseen": (macro_f1(y_eval, pred_eval, unseen) if unseen else None),
                "tau": tau, "bias": bias, "folds": used,
                "fold_f1": round(float(fold_score), 4)}

    # ---------------- 5) 汇总 ----------------
    row_names = ["local_head", "read_direct", "read_motif", "read_target", "read_shuffled",
                 "dual_direct", "dual_motif", "dual_target", "dual_shuffled"]
    summary = {}
    for name in row_names:
        vals = {k: [results[c]["rows"][name][k] for c in results
                    if name in results[c]["rows"]] for k in ("all", "seen", "unseen")}
        summary[name] = {
            "all": round(float(np.mean([v for v in vals["all"] if v is not None])), 4),
            "seen": round(float(np.mean([v for v in vals["seen"] if v is not None])), 4),
            "unseen": (round(float(np.mean([v for v in vals["unseen"]
                                            if v is not None])), 4)
                       if any(v is not None for v in vals["unseen"]) else None)}
    print("== summary (client mean) ==")
    for name, s in summary.items():
        print("%-14s all=%.4f seen=%.4f unseen=%s"
              % (name, s["all"], s["seen"],
                 "n/a" if s["unseen"] is None else "%.4f" % s["unseen"]))
    print("== per client ==")
    for cid in sorted(results):
        r = results[cid]["rows"]
        line = "%-9s " % cid
        for name in row_names:
            if name in r:
                line += "%s:%.3f/%.3f/%s " % (
                    name.split("_")[-1], r[name]["all"], r[name]["seen"],
                    "n/a" if r[name]["unseen"] is None else "%.3f" % r[name]["unseen"])
        print(line)

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        payload = {"summary": summary,
                   "per_client": {cid: {"rows": results[cid]["rows"],
                                        "n_seen": results[cid]["n_seen"],
                                        "n_unseen": results[cid]["n_unseen"],
                                        "alpha": results[cid]["alpha"]}
                                  for cid in results},
                   "ot": {"col_ratio": args.col_ratio, "eps": args.eps,
                          "top_k": args.top_k}}
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
