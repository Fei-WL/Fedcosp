"""Parent-Anchor 零复杂度 pilot：比较绝对 donor vs 差分空间读出。

变体（在原型层做，不重训）：
  absolute : q_c 本身
  diff_N   : q_c - p_N（剥离健康基线；p_N=Normal 锚）
  diff_F   : q_c - p_F（剥离 Fault 父锚；p_F=可见 fault 类均值）
关系读出统一用 cosine；对 seen 类与 donor 类在同一变换空间比较。

指标：
  - LOO pseudo-unseen：留一本地可见 fault 类，用 peer 原型作 donor；VAL 上该类样本的 top-1 acc
  - true unseen：本地真实缺失类，用 peer 原型作 donor；TEST 上该类样本的 top-1 acc
  - seen acc：VAL 上 seen 类样本在 (seen+donor) 原型集合上的 acc
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_provider.federated_data import load_config
from v2.pipeline import build_experiment, load_state


@torch.no_grad()
def embed(model, loader, device):
    model.eval(); feats, labels = [], []
    for x, y, _s, mask in loader:
        x, mask = x.to(device), mask.to(device)
        out = model(x, mask)
        f = (model.embed_prototype(x, mask)
             if hasattr(model, "embed_prototype") else out["shared_embedding"])
        feats.append(f.cpu()); labels.append(y.reshape(-1).long())
    return torch.cat(feats), torch.cat(labels)


def unit(x):
    return F.normalize(x, dim=1)


def classify(query, protos):
    q = unit(query.to(protos.device))
    sims = q @ unit(protos).t()
    return sims.argmax(dim=1).cpu().numpy(), sims.cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--setting", default="Setting1_M_clean")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--clients", default="Client5,Client6")
    ap.add_argument("--normal-index", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = torch.device(args.device)
    loaders, client_models, device, _ = build_experiment(cfg, setting=args.setting, device_spec=str(device))
    ckpt = torch.load(os.path.join(REPO, args.run_dir, "best.pt"), map_location="cpu", weights_only=False)
    data = {}
    for cid in sorted(loaders):
        m = client_models[cid].to(device)
        st = ckpt["clients"][cid]
        load_state(m, st["shared"]); load_state(m, st["private"])
        ftr, ytr = embed(m, loaders[cid]["train"], device)
        fva, yva = embed(m, loaders[cid]["val"], device)
        fte, yte = embed(m, loaders[cid]["test"], device)
        data[cid] = dict(ftr=ftr, ytr=ytr, fva=fva, yva=yva, fte=fte, yte=yte,
                         names=list(loaders[cid]["train"].dataset.class_names))

    variants = ["absolute", "diff_N", "diff_F"]
    stats = {v: {"loo": [], "true": [], "seen": []} for v in variants}
    for cid in args.clients.split(","):
        cid = cid.strip()
        if cid not in data:
            continue
        e = data[cid]; K = len(e["names"])
        means = {}
        for c in range(K):
            pos = e["ytr"] == c
            if pos.any():
                means[c] = e["ftr"][pos].mean(0)
        seen = sorted(means)
        fault_seen = [c for c in seen if c != args.normal_index]
        unseen = [c for c in range(K) if c not in means]
        peers = [p for p in data if p != cid and tuple(data[p]["names"]) == tuple(e["names"])]
        peer_means = []
        for p in peers:
            pm = {}
            for c in range(K):
                pos = data[p]["ytr"] == c
                if pos.any():
                    pm[c] = data[p]["ftr"][pos].mean(0)
            if pm:
                peer_means.append(pm)
        if not peer_means:
            continue
        pN_local = means.get(args.normal_index)
        pF_local = torch.stack([means[c] for c in fault_seen]).mean(0) if fault_seen else None
        pN_peers = [pm.get(args.normal_index) for pm in peer_means]
        pF_peers = [torch.stack([pm[c] for c in fault_seen if c in pm]).mean(0)
                    if any(c in pm for c in fault_seen) else None for pm in peer_means]

        def transform(x, variant, side, k=0):
            if variant == "absolute":
                return x
            if variant == "diff_N":
                anchor = pN_local if side == "local" else pN_peers[k]
                return x - anchor if anchor is not None else x
            if variant == "diff_F":
                anchor = pF_local if side == "local" else pF_peers[k]
                return x - anchor if anchor is not None else x
            return x

        # LOO：每个可见 fault 类轮流当 pseudo-unseen
        for h in fault_seen:
            seen_loo = [c for c in seen if c != h]
            donor = None
            for k, pm in enumerate(peer_means):
                if h in pm:
                    donor = pm[h]; break
            if donor is None or not seen_loo:
                continue
            val_mask_h = e["yva"] == h
            val_mask_s = torch.tensor([c in seen_loo for c in e["yva"].tolist()])
            if val_mask_h.sum() == 0:
                continue
            for v in variants:
                q = transform(e["fva"], v, "local")
                proto_local = torch.stack([means[c] for c in seen_loo])
                proto_local = transform(proto_local, v, "local")
                d = transform(donor.unsqueeze(0), v, "peer", k=0).squeeze(0)
                protos = torch.cat([proto_local, d.unsqueeze(0)], 0)
                pred, _ = classify(q, protos)
                h_idx = len(seen_loo)
                loo_acc = float((pred[val_mask_h.numpy()] == h_idx).mean())
                seen_pred = pred[val_mask_s.numpy()]
                y_seen = e["yva"][val_mask_s].numpy()
                y_idx = np.array([seen_loo.index(int(y)) for y in y_seen])
                seen_ok = float((seen_pred == y_idx).mean())
                stats[v]["loo"].append(loo_acc)
                stats[v]["seen"].append(seen_ok)

        # true unseen
        for u in unseen:
            donor = None
            for k, pm in enumerate(peer_means):
                if u in pm:
                    donor = pm[u]; break
            if donor is None:
                continue
            mask_u = e["yte"] == u
            mask_s = torch.tensor([c in seen for c in e["yte"].tolist()])
            if mask_u.sum() == 0:
                continue
            for v in variants:
                q = transform(e["fte"], v, "local")
                proto_local = transform(torch.stack([means[c] for c in seen]), v, "local")
                d = transform(donor.unsqueeze(0), v, "peer", k=0).squeeze(0)
                protos = torch.cat([proto_local, d.unsqueeze(0)], 0)
                pred, _ = classify(q, protos)
                u_idx = len(seen)
                stats[v]["true"].append(float((pred[mask_u.numpy()] == u_idx).mean()))
                y_seen = e["yte"][mask_s].numpy()
                y_idx = np.array([seen.index(int(y)) for y in y_seen])
                seen_ok = float((pred[mask_s.numpy()] == y_idx).mean())
                stats[v]["seen"].append(seen_ok)

    print("== %s ==" % args.run_dir)
    for v in variants:
        s = stats[v]
        if not s["loo"] and not s["true"]:
            continue
        print("  %-9s LOO_pseudo_unseen=%.3f true_unseen=%.3f seen=%.3f"
              % (v, float(np.mean(s["loo"])) if s["loo"] else 0,
                 float(np.mean(s["true"])) if s["true"] else 0,
                 float(np.mean(s["seen"])) if s["seen"] else 0))


if __name__ == "__main__":
    main()
