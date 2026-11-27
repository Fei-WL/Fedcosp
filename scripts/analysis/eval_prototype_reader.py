"""M1b-R：无重训的原型读出探针（在已有 best.pt 上做后处理分类）。

对比四种读出（都只用原型，不与 fine head 融合）：
  * proto_direct_full : 直接组内类均值原型（叶子基线：只传类原型够不够）
  * proto_motif_full  : motif 合成原型，全空间余弦
  * proto_motif_diff  : motif 合成原型，差分空间距离
  * proto_motif_shuffle: 打乱"类↔组合权重"映射（对照：提升是否来自正确的组合关系）

协议 B 下：目标客户端缺失类 c 的 (a, gamma) 从同组其它客户端 LOOCV 估计：
  a_bar = Σ_j ρ_j a_j,c / Σ_j ρ_j,  gamma_bar 同理,  ρ_j = 该类在 j 的样本数
  alpha_i = median_{c seen} gamma_i,c / gamma_bar_{g,c}
  合成:  q_hat_c = q_N + alpha * gamma_bar * d_i + Σ_m a_bar_m * s_m
  差分:  delta_hat_c = alpha * gamma_bar * d_i + Σ_m a_bar_m * s_m

用法：
  python -m scripts.analysis.eval_prototype_reader \
    --config configs/v2/setting1_local.json --setting Setting1_B \
    --run-dir outputs/v2/setting1/m1/B_motif_shared --out outputs/v2/setting1/m1/proto_reader.json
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

SPLIT_KEY = {"TRAIN": "train", "VAL": "val", "TEST": "test"}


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
def embeddings(model, loader, device, batch=512):
    model.eval()
    xs, ys = [], []
    for inputs, local_y, _semantic, mask in loader:
        inputs = inputs.to(device)
        mask = mask.to(device)
        if hasattr(model, "embed_prototype"):
            feat = model.embed_prototype(inputs, mask)
        else:
            feat, _private = model.embed(inputs, mask)
        xs.append(feat.cpu())
        ys.append(local_y.reshape(-1).long())
    return torch.cat(xs, 0), torch.cat(ys, 0)


def class_stats(feat, labels, num_classes):
    means, ids, counts = [], [], []
    for c in range(num_classes):
        pos = (labels == c)
        n = int(pos.sum())
        if n == 0:
            continue
        means.append(feat[pos].mean(dim=0))
        ids.append(c)
        counts.append(n)
    return torch.stack(means), ids, torch.tensor(counts, dtype=torch.float32)


def main():
    parser = argparse.ArgumentParser(description="M1b-R 原型读出探针")
    parser.add_argument("--config", required=True)
    parser.add_argument("--setting", default=None)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--col-ratio", type=float, default=None)
    parser.add_argument("--eps", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--tag", type=str, default="")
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
    else:
        print("[warn] best.pt 没有 motif 状态，槽位用初始化值（只能看读出是否可工作）")
    slots = unit_rows(bank.slots.to(device))
    eps = float(args.eps if args.eps is not None else motif_cfg.get("eps", 0.05))
    iters = int(motif_cfg.get("ot_iters", 10))
    col_ratio = float(args.col_ratio if args.col_ratio is not None
                      else motif_cfg.get("col_ratio", 0.8))

    # 1) 每个客户端的 TRAIN 统计
    stats = {}
    groups = {}
    for client_id in sorted(loaders):
        model = client_models[client_id].to(device)
        state = ckpt["clients"][client_id]
        load_state(model, state["shared"])
        load_state(model, state["private"])
        desc = load_client_desc(os.path.dirname(loaders[client_id]["train"].dataset.inputs_path))
        feat, labels = embeddings(model, loaders[client_id]["train"], device)
        num_classes = len(desc["class_names"])
        means, ids, counts = class_stats(feat, labels, num_classes)
        normal_index = 0
        decomp = two_level_decompose(means, ids, counts, normal_index)
        if decomp is None:
            continue
        cost = ot_cost(decomp["residual"], slots)
        comp = sinkhorn_with_dustbin(cost, col_ratio=col_ratio, eps=eps, iters=iters)
        if args.top_k and args.top_k > 0 and args.top_k < comp.shape[1]:
            k = int(args.top_k)
            vals, idx = torch.topk(comp, k, dim=1)
            sparse = torch.zeros_like(comp)
            sparse.scatter_(1, idx, vals)
            sparse = sparse / sparse.sum(dim=1, keepdim=True).clamp_min(1e-8)
            comp = sparse
        stats[client_id] = {
            "desc": desc, "model": model, "num_classes": num_classes,
            "normal": decomp["normal"], "d": decomp["d"],
            "means": dict(zip(ids, means)),
            "gamma": dict(zip(decomp["fault_ids"], [float(v) for v in decomp["gamma"]])),
            "comp": dict(zip(decomp["fault_ids"], comp)),
            "counts": dict(zip(ids, [int(v) for v in counts])),
            "seen": set(desc.get("seen_class_ids") or list(range(num_classes))),
        }
        groups.setdefault(tuple(desc["class_names"]), []).append(client_id)

    def peer_stats(client_id, cls):
        group_key = tuple(stats[client_id]["desc"]["class_names"])
        peers = [p for p in groups[group_key] if p != client_id]
        a_num = torch.zeros(num_slots, device=device)
        g_num, w_sum, q_num = 0.0, 0.0, torch.zeros(shared_dim, device=device)
        for p in peers:
            if cls not in stats[p]["comp"]:
                continue
            w = float(stats[p]["counts"].get(cls, 1))
            a_num = a_num + w * stats[p]["comp"][cls].to(device)
            g_num += w * float(stats[p]["gamma"][cls])
            q_num = q_num + w * stats[p]["means"][cls].to(device)
            w_sum += w
        if w_sum <= 0:
            return None
        return {"a": a_num / w_sum, "gamma": g_num / w_sum, "q_mean": q_num / w_sum}

    results = {}
    for client_id in sorted(stats):
        st = stats[client_id]
        model = st["model"]
        desc = st["desc"]
        num_classes = st["num_classes"]
        seen = st["seen"]
        # alpha_i：用"自己见过且组内也有"的故障类做中位数校准
        ratios = []
        for c in [c for c in st["comp"] if c in seen]:
            peer = peer_stats(client_id, c)
            if peer is None or abs(peer["gamma"]) < 1e-6:
                continue
            ratios.append(float(st["gamma"][c]) / peer["gamma"])
        alpha = float(np.median(ratios)) if ratios else 1.0

        feat, labels = embeddings(model, loaders[client_id]["test"], device)
        y = labels.numpy()
        normal = st["normal"].to(device)
        dvec = st["d"].to(device)
        # 2) 逐类合成原型
        q_full = torch.zeros(num_classes, shared_dim, device=device)
        q_diff = torch.zeros(num_classes, shared_dim, device=device)
        valid = torch.zeros(num_classes, dtype=torch.bool, device=device)
        q_full[0] = normal
        valid[0] = True
        for c in range(1, num_classes):
            if c in st["comp"]:
                a = st["comp"][c].to(device)
                gamma = float(st["gamma"][c])
                q_full[c] = normal + gamma * dvec + a @ slots
                q_diff[c] = gamma * dvec + a @ slots
                valid[c] = True
            elif c in seen:
                continue
            else:
                peer = peer_stats(client_id, c)
                if peer is None:
                    continue
                q_full[c] = normal + alpha * peer["gamma"] * dvec + peer["a"] @ slots
                q_diff[c] = alpha * peer["gamma"] * dvec + peer["a"] @ slots
                valid[c] = True

        # 3) 各种读出的预测
        preds = {}
        hn = unit_rows(feat.to(device))
        # fine head
        model.eval()
        fine_logits = []
        with torch.no_grad():
            for inputs, _ly, _sy, mask in loaders[client_id]["test"]:
                out = model(inputs.to(device), mask.to(device))
                fine_logits.append(out["fine_logits"].cpu())
        preds["fine_head"] = torch.cat(fine_logits, 0).argmax(dim=1).numpy()
        # 全空间余弦（直接类均值）
        q_direct = torch.zeros(num_classes, shared_dim, device=device)
        v_direct = torch.zeros(num_classes, dtype=torch.bool, device=device)
        for c in range(num_classes):
            if c in st["means"]:
                q_direct[c] = st["means"][c].to(device)
                v_direct[c] = True
            else:
                peer = peer_stats(client_id, c)
                if peer is not None:
                    q_direct[c] = peer["q_mean"]
                    v_direct[c] = True
        cos_all = hn @ unit_rows(q_full).t()
        preds["proto_direct_full"] = (hn @ unit_rows(q_direct).t()).argmax(dim=1).cpu().numpy()
        preds["proto_motif_full"] = cos_all.argmax(dim=1).cpu().numpy()
        # 差分空间距离
        delta = hn - normal.unsqueeze(0)
        dist_n = delta.norm(dim=1)
        dist_c = torch.cdist(delta, q_diff)
        dist_c = torch.where(v_direct[:num_classes].unsqueeze(0), dist_c,
                             torch.full_like(dist_c, 1e6))
        dist_all = torch.cat([dist_n.unsqueeze(1), dist_c], dim=1)  # [N, 1+K]
        preds["proto_motif_diff"] = dist_all.argmin(dim=1).cpu().numpy() - 1
        preds["proto_motif_diff"] = np.where(preds["proto_motif_diff"] < 0, 0,
                                             preds["proto_motif_diff"])
        # shuffled 组合映射（同一组内打乱 a 与类的关系）
        perm = np.random.RandomState(0).permutation(num_classes)
        q_shuf = q_full.clone()
        for c in range(num_classes):
            q_shuf[c] = q_full[perm[c]]
        preds["proto_motif_shuffle"] = (hn @ unit_rows(q_shuf).t()).argmax(dim=1).cpu().numpy()

        rows = {}
        for name, pred in preds.items():
            rows[name] = {
                "all": round(macro_f1(y, pred, list(range(num_classes))), 4),
                "seen": round(macro_f1(y, pred, sorted(seen)), 4),
                "unseen": (round(macro_f1(y, pred, [c for c in range(num_classes)
                                                    if c not in seen]), 4)
                           if any(c not in seen for c in range(num_classes)) else None),
                "pred_hist": [int((pred == c).sum()) for c in range(num_classes)],
            }
        results[client_id] = {"alpha": round(alpha, 3), "readouts": rows,
                              "num_seen": len(seen), "num_unseen": num_classes - len(seen)}
        print("%-10s alpha=%.2f  " % (client_id, alpha)
              + "  ".join("%s: all=%.3f seen=%.3f unseen=%s"
                          % (k, v["all"], v["seen"],
                             "n/a" if v["unseen"] is None else "%.3f" % v["unseen"])
                          for k, v in rows.items()))

    # 汇总
    summary = {}
    for name in ("fine_head", "proto_direct_full", "proto_motif_full",
                 "proto_motif_diff", "proto_motif_shuffle"):
        vals_all = [results[c]["readouts"][name]["all"] for c in results]
        vals_seen = [results[c]["readouts"][name]["seen"] for c in results]
        vals_un = [results[c]["readouts"][name]["unseen"] for c in results
                   if results[c]["readouts"][name]["unseen"] is not None]
        summary[name] = {"client_mean_all": round(float(np.mean(vals_all)), 4),
                         "client_mean_seen": round(float(np.mean(vals_seen)), 4),
                         "client_mean_unseen": (round(float(np.mean(vals_un)), 4)
                                                if vals_un else None)}
        print("[%s] all=%.4f seen=%.4f unseen=%s"
              % (name, summary[name]["client_mean_all"], summary[name]["client_mean_seen"],
                 "n/a" if not vals_un else "%.4f" % summary[name]["client_mean_unseen"]))

    # 组合一致性 Δ_comp 与稀疏度统计
    comp_metrics = {}
    for group_key, gclients in groups.items():
        rows = []
        for cid in gclients:
            for c, vec in stats[cid]["comp"].items():
                rows.append((c, vec.detach().cpu()))
        if len(rows) < 2:
            continue
        same, diff = [], []
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                ci, vi = rows[i]
                cj, vj = rows[j]
                u = float(vi @ vj / (vi.norm() * vj.norm() + 1e-8))
                (same if ci == cj else diff).append(u)
        if same and diff:
            comp_metrics[str(group_key)] = {
                "same_class_sim": round(float(np.mean(same)), 4),
                "cross_class_sim": round(float(np.mean(diff)), 4),
                "delta_comp": round(float(np.mean(same) - np.mean(diff)), 4)}
    if comp_metrics:
        print("[composition] " + json.dumps(comp_metrics, ensure_ascii=False))

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump({"per_client": results, "summary": summary,
                       "composition": comp_metrics,
                       "ot": {"col_ratio": col_ratio, "eps": eps,
                              "top_k": args.top_k}},
                      handle, ensure_ascii=False, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
