"""E4：跨域原型几何诊断（零重训）。

对四个阶段的原型分别计算跨客户端几何：
  1) raw      : q_c（类均值）
  2) center   : delta_c = q_c − q_N
  3) residual : r_c = unit(delta_c − gamma_c * d)
  4) motif    : 合成原型 q_hat_c = q_N + alpha*gamma_bar_c*d + a_bar_c @ S
指标：
  * S_same / S_diff / Δ_proto（同类跨客户端余弦 − 异类跨客户端余弦），分来源组；
  * donor 最近邻分类准确率（原始 vs 中心化 vs 残差 vs motif；跨客户端用 peer 可见类原型）；
  * donor 数量统计；
  * Procrustes 正交对齐探针（仅当两客户端共享 ≥2 个故障类）：对齐后 donor NN 准确率变化。
判别：
  * 同类/异类距离重叠 → 需要规范空间/服务器精炼；
  * NN 对但 donor F1 低 → 读出/尺度问题；
  * 中心化/残差 Δ_proto 明显提升 → 父语义分解有效；
  * 只有个别组差 → 组级域偏移。

用法：
  python -m scripts.analysis.eval_e4_geometry \
    --config configs/v2/setting1_local.json --setting Setting1_B \
    --run-dir outputs/v2/setting1/m1/B_motif_shared --out outputs/v2/setting1/m1/e4.json
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data_provider.federated_data import load_config  # noqa: E402
from data_provider.federated_dataset import load_client_desc  # noqa: E402
from v2.motif_module import (PersistentMotifBank, ot_cost, sinkhorn_with_dustbin,
                             two_level_decompose, unit_rows)
from v2.pipeline import build_experiment, load_state  # noqa: E402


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


def group_label(key):
    """把 class_names 元组映射成数据集短名（避免 CWRU/HUST/SDUST 的 'Normal' 撞名）。"""
    names = "|".join(key)
    if any("0.2" in n for n in key):
        return "SDUST"
    if any("Medium" in n for n in key):
        return "HUST"
    if any(n == "Health" for n in key):
        return "SEU"
    return "CWRU"


def cos(a, b):
    return float(unit_rows(a.unsqueeze(0)) @ unit_rows(b.unsqueeze(0)).t())


def procrustes(x, y):
    """求正交 R 使 x ≈ y @ R（x,y 都是 n×D 行向量矩阵）。"""
    a = x.t() @ y
    u, _s, vt = torch.linalg.svd(a)
    return u @ vt


def main():
    parser = argparse.ArgumentParser(description="E4 跨域原型几何诊断")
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

    data, groups = {}, {}
    for cid in sorted(loaders):
        model = client_models[cid].to(device)
        state = ckpt["clients"][cid]
        load_state(model, state["shared"])
        load_state(model, state["private"])
        desc = load_client_desc(os.path.dirname(loaders[cid]["train"].dataset.inputs_path))
        K = len(desc["class_names"])
        feat_tr, y_tr = embed_only(model, loaders[cid]["train"], device)
        feat_te, y_te = embed_only(model, loaders[cid]["test"], device)
        means, ids, counts = class_means(feat_tr, y_tr, K)
        decomp = two_level_decompose(means, ids, counts, 0)
        entry = {"desc": desc, "K": K, "feat_te": feat_te, "y_te": y_te,
                 "means": dict(zip(ids, means)),
                 "counts": dict(zip(ids, [int(c) for c in counts])),
                 "seen": set(desc.get("seen_class_ids") or list(range(K))),
                 "fault_ids": [c for c in ids if c != 0]}
        if decomp is not None:
            comp = sinkhorn_comp(decomp["residual"])
            entry.update({"normal": decomp["normal"], "d": decomp["d"],
                          "gamma": dict(zip(decomp["fault_ids"],
                                            [float(v) for v in decomp["gamma"]])),
                          "comp": dict(zip(decomp["fault_ids"], comp))})
        data[cid] = entry
        groups.setdefault(tuple(desc["class_names"]), []).append(cid)

    def peers_of(cid):
        return [p for p in groups[tuple(data[cid]["desc"]["class_names"])] if p != cid]

    def alpha_of(cid):
        e = data[cid]
        ratios = []
        for c in e.get("comp", {}):
            peer_vals = []
            for p in peers_of(cid):
                if c in data[p].get("gamma", {}):
                    peer_vals.append(data[p]["gamma"][c])
            if peer_vals:
                ratios.append(float(e["gamma"][c]) / float(np.mean(peer_vals)))
        return float(np.median(ratios)) if ratios else 1.0

    def peer_motif(cid, cls):
        """用 peer 合成 cls 的原型。"""
        e = data[cid]
        a_num, g_num, w_sum = torch.zeros(bank.num_slots, device=device), 0.0, 0.0
        for p in peers_of(cid):
            if cls not in data[p].get("comp", {}):
                continue
            w = float(data[p]["counts"].get(cls, 1))
            a_num = a_num + w * data[p]["comp"][cls].to(device)
            g_num += w * data[p]["gamma"][cls]
            w_sum += w
        if w_sum <= 0:
            return None
        return (e["normal"].to(device) + alpha_of(cid) * (g_num / w_sum) * e["d"].to(device)
                + (a_num / w_sum) @ slots)

    def own_synth(cid, cls):
        e = data[cid]
        return (e["normal"].to(device) + float(e["gamma"][cls]) * e["d"].to(device)
                + e["comp"][cls].to(device) @ slots)

    # 构造各阶段原型（fault 类）
    for cid in data:
        e = data[cid]
        K, seen = e["K"], e["seen"]
        stage = {name: {} for name in ("raw", "center", "residual", "motif")}
        for c in range(1, K):
            if c in e.get("comp", {}):
                q = e["means"][c].to(device)
                delta = q - e["normal"].to(device)
                stage["raw"][c] = q
                stage["center"][c] = delta
                stage["residual"][c] = unit_rows((delta - float(e["gamma"][c]) * e["d"].to(device)).unsqueeze(0)).squeeze(0)
                stage["motif"][c] = own_synth(cid, c)
            elif c not in seen:
                proto = peer_motif(cid, c)
                if proto is not None:
                    stage["motif"][c] = proto
        e["stage"] = stage

    # ---- 1) 跨客户端同类/异类余弦 ----
    stage_stats = {name: defaultdict(lambda: {"same": [], "diff": []})
                   for name in ("raw", "center", "residual", "motif")}
    for key, cids in groups.items():
        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                ci, cj = cids[i], cids[j]
                for name in ("raw", "center", "residual", "motif"):
                    vi, vj = data[ci]["stage"][name], data[cj]["stage"][name]
                    common = sorted(set(vi) & set(vj))
                    if not common:
                        continue
                    for c in common:
                        stage_stats[name][key]["same"].append(cos(vi[c], vj[c]))
                    for c in common:
                        for c2 in common:
                            if c != c2:
                                stage_stats[name][key]["diff"].append(
                                    cos(vi[c], vj[c2]))
    stage_summary = {}
    for name, per_group in stage_stats.items():
        agg = {"groups": {}, "overall": {}}
        all_same, all_diff = [], []
        for key, vals in per_group.items():
            if not vals["same"]:
                agg["groups"][group_label(key)] = {"n": 0}
                continue
            same, diff = float(np.mean(vals["same"])), float(np.mean(vals["diff"]))
            agg["groups"][group_label(key)] = {
                "n": len(vals["same"]), "S_same": round(same, 4),
                "S_diff": round(diff, 4), "delta_proto": round(same - diff, 4),
                "same_std": round(float(np.std(vals["same"])), 4),
                "diff_std": round(float(np.std(vals["diff"])), 4)}
            all_same += vals["same"]
            all_diff += vals["diff"]
        if all_same:
            agg["overall"] = {
                "n": len(all_same),
                "S_same": round(float(np.mean(all_same)), 4),
                "S_diff": round(float(np.mean(all_diff)), 4),
                "delta_proto": round(float(np.mean(all_same) - np.mean(all_diff)), 4)}
        stage_summary[name] = agg

    # ---- 2) donor 最近邻准确率（unseen 类）----
    def donor_nn(client_id, stage_name, mapped=None):
        """unseen 类样本用 peer 原型做最近邻，返回 (正确数, 总数, 逐类)。"""
        e = data[client_id]
        peers = peers_of(client_id)
        protos, labels = [], []
        for p in peers:
            v = data[p]["stage"][stage_name]
            for c, proto in v.items():
                if mapped is not None and p in mapped and c in mapped[p]:
                    proto = mapped[p][c]
                protos.append(proto)
                labels.append(c)
        if not protos:
            return None
        mat = torch.stack([unit_rows(p) for p in protos])
        correct, total, per_class = 0, 0, {}
        for c in [c for c in range(1, e["K"]) if c not in e["seen"]]:
            pos = torch.where(e["y_te"] == c)[0]
            if len(pos) == 0:
                continue
            feat = unit_rows(e["feat_te"][pos].to(device))
            pred = (feat @ mat.t()).argmax(dim=1).cpu().numpy()
            hit = sum(1 for idx in pred if labels[int(idx)] == c)
            correct += hit
            total += len(pred)
            per_class[c] = hit / len(pred)
        return {"correct": correct, "total": total, "per_class": per_class}

    nn_summary = {}
    for key, cids in groups.items():
        rows = {}
        for name in ("raw", "center", "residual", "motif"):
            correct = total = 0
            for cid in cids:
                res = donor_nn(cid, name)
                if res:
                    correct += res["correct"]
                    total += res["total"]
            rows[name] = {"acc": round(correct / total, 4) if total else None,
                          "n": total}
        nn_summary[group_label(key)] = rows

    # ---- 3) donor 数量统计 ----
    donor_counts = {}
    for key, cids in groups.items():
        counts = defaultdict(list)
        for cid in cids:
            for c in [c for c in range(1, data[cid]["K"]) if c not in data[cid]["seen"]]:
                n = sum(1 for p in peers_of(cid) if c in data[p].get("comp", {}))
                counts[c].append(n)
        donor_counts[group_label(key)] = {str(c): sorted(set(v)) for c, v in sorted(counts.items())}

    # ---- 4) Procrustes 对齐探针（仅共享 >=2 个故障类的对）----
    proc_rows = []
    for key, cids in groups.items():
        for i in cids:
            for j in cids:
                if i == j:
                    continue
                common = sorted(set(data[i].get("comp", {})) & set(data[j].get("comp", {})))
                if len(common) < 2:
                    continue
                x = torch.stack([data[i]["stage"]["center"][c] for c in common])
                y = torch.stack([data[j]["stage"]["center"][c] for c in common])
                R = procrustes(x, y).to(device)
                res_raw = donor_nn(i, "raw")
                # 用映射后的 j 原型 + 未映射的其他 peer
                e = data[i]
                protos, labels = [], []
                for p in peers_of(i):
                    for c, proto in data[p]["stage"]["raw"].items():
                        if p == j:
                            proto = proto.to(device) @ R
                        protos.append(proto)
                        labels.append(c)
                if not protos:
                    continue
                mat = torch.stack([unit_rows(p) for p in protos])
                correct = total = 0
                for c in [c for c in range(1, e["K"]) if c not in e["seen"]]:
                    pos = torch.where(e["y_te"] == c)[0]
                    if len(pos) == 0:
                        continue
                    pred = (unit_rows(e["feat_te"][pos].to(device)) @ mat.t()).argmax(dim=1).cpu().numpy()
                    correct += sum(1 for idx in pred if labels[int(idx)] == c)
                    total += len(pred)
                proc_rows.append({"group": group_label(key), "target": i, "donor": j,
                                  "overlap": len(common),
                                  "acc_before": (round(res_raw["correct"] / res_raw["total"], 4)
                                                 if res_raw and res_raw["total"] else None),
                                  "acc_after": round(correct / total, 4) if total else None})

    # ---- 输出 ----
    print("== 跨客户端原型几何（Δ_proto = S_same − S_diff）==")
    for name in ("raw", "center", "residual", "motif"):
        s = stage_summary[name]
        print("[%s] overall=%s" % (name, s.get("overall")))
        for g, v in s["groups"].items():
            print("   %-8s n=%-4s S_same=%s S_diff=%s Δ=%s"
                  % (g, v.get("n"), v.get("S_same"), v.get("S_diff"), v.get("delta_proto")))
    print("== donor 最近邻准确率（unseen）==")
    for g, rows in nn_summary.items():
        print("%-8s %s" % (g, {k: v["acc"] for k, v in rows.items()}))
    print("== donor 数量 ==")
    for g, v in donor_counts.items():
        print("%-8s %s" % (g, v))
    print("== Procrustes 探针（对齐前后 donor NN）==")
    for row in proc_rows:
        print(row)
    if not proc_rows:
        print("(无可对齐的客户端对：共享故障类 <2)")

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        payload = {"stage_summary": stage_summary, "donor_nn": nn_summary,
                   "donor_counts": donor_counts, "procrustes": proc_rows,
                   "note": "零重训几何诊断；target 等 oracle 不在本脚本"}
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
