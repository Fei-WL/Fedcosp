"""诊断 SDUST 为什么弱：路由漏检、严重度混淆、oracle 上界。"""
import os, sys
import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_provider.federated_data import load_config
from v2.pipeline import build_experiment, load_state

cfg = load_config(os.path.join(REPO, "configs/v2/setting1_local.json"))
loaders, client_models, device, shared_dim = build_experiment(
    cfg, setting="Setting1_M", device_spec="cuda:3")
ckpt = torch.load(os.path.join(REPO, "outputs/v2/setting1_m/M_cl_peer_w03/best.pt"),
                  map_location="cpu", weights_only=False)

models = {}
for cid in sorted(loaders):
    m = client_models[cid].to(device)
    st = ckpt["clients"][cid]
    load_state(m, st["shared"]); load_state(m, st["private"])
    models[cid] = m

@torch.no_grad()
def embed(model, loader, with_logits=False):
    model.eval(); feats, labels, logits = [], [], []
    for x, y, _s, mask in loader:
        x, mask = x.to(device), mask.to(device)
        out = model(x, mask)
        f = (model.embed_prototype(x, mask) if hasattr(model, "embed_prototype")
             else out["shared_embedding"])
        feats.append(f.cpu()); labels.append(y.reshape(-1).long())
        if with_logits: logits.append(out["fine_logits"].cpu())
    return torch.cat(feats), torch.cat(labels), (torch.cat(logits) if logits else None)

def group_of(names):
    key = tuple(names)
    if any("0.2" in n or "0.4" in n or "0.6" in n for n in key): return "SDUST"
    if any("Medium" in n or "Severe" in n for n in key): return "HUST"
    if any(n == "Health" for n in key): return "SEU"
    return "CWRU"

def f1(y, p, c):
    tp = int(((p == c) & (y == c)).sum()); fp = int(((p == c) & (y != c)).sum())
    fn = int(((p != c) & (y == c)).sum())
    return 2.0 * tp / (2 * tp + fp + fn) if tp else 0.0

def macro(y, p, classes):
    return float(np.mean([f1(y, p, c) for c in classes]))

# 预计算每个 client 的嵌入
emb = {}
for cid in sorted(loaders):
    names = list(loaders[cid]["train"].dataset.class_names)
    ftr, ytr, _ = embed(models[cid], loaders[cid]["train"])
    fva, yva, _ = embed(models[cid], loaders[cid]["val"])
    fte, yte, _ = embed(models[cid], loaders[cid]["test"])
    emb[cid] = dict(ftr=ftr, ytr=ytr, fva=fva, yva=yva, fte=fte, yte=yte, names=names)

results = {}
for cid in sorted(loaders):
    e = emb[cid]; names = e["names"]; K = len(names)
    means = {}
    for c in range(K):
        pos = e["ytr"] == c
        if pos.any(): means[c] = e["ftr"][pos].mean(0)
    seen = sorted(means)
    unseen = [c for c in range(K) if c not in means]
    peers = [x for x in models if x != cid
             and tuple(emb[x]["names"]) == tuple(names)]
    donor = {}
    for c in unseen:
        num, den = 0.0, 0.0
        for p in peers:
            pos = emb[p]["ytr"] == c
            if pos.any():
                w = float(pos.sum()); num = num + w * emb[p]["ftr"][pos].mean(0); den += w
        if den > 0: donor[c] = num / den
    seen_mat = F.normalize(torch.stack([means[c] for c in seen]), dim=1).to(device)
    dkeys = sorted(donor)
    donor_mat = F.normalize(torch.stack([donor[c] for c in dkeys]), dim=1).to(device)
    fva_d = F.normalize(e["fva"].to(device), dim=1)
    seen_cos_va = (fva_d @ seen_mat.t()).max(1).values
    donor_cos_va = (fva_d @ donor_mat.t()).max(1).values
    z_val = (donor_cos_va - seen_cos_va).cpu().numpy()
    thresh = float(np.quantile(z_val, 0.95))
    fte_d = F.normalize(e["fte"].to(device), dim=1)
    sc = (fte_d @ seen_mat.t()); dc = (fte_d @ donor_mat.t())
    seen_pred = torch.tensor(seen)[sc.argmax(1).cpu()].numpy()
    un_pred = torch.tensor(dkeys)[dc.argmax(1).cpu()].numpy()
    z = (dc.max(1).values - sc.max(1).values).cpu().numpy()
    routed = z > thresh
    pred = seen_pred.copy(); pred[routed] = un_pred[routed]
    y = e["yte"].numpy()
    un = np.isin(y, unseen) if unseen else np.zeros_like(y, dtype=bool)
    # oracle upper bound: 用 unseen 类一半 TEST 样本做原型，另一半评估
    oracle_unseen_f1 = []
    if unseen:
        oracle_protos = {}
        keep = np.ones_like(y, dtype=bool)
        for c in unseen:
            idx = np.where(y == c)[0]
            half = len(idx) // 2
            oracle_protos[c] = F.normalize(e["fte"][idx[:half]].mean(0, keepdim=True), dim=1).squeeze(0)
            keep[idx[:half]] = False
        omat = torch.stack([F.normalize(means[c].unsqueeze(0), dim=1).squeeze(0) for c in seen] +
                           [oracle_protos[c] for c in unseen]).to(device)
        okeys = seen + unseen
        o_pred = torch.tensor(okeys)[(F.normalize(e["fte"].to(device), dim=1) @ omat.t()).argmax(1).cpu()].numpy()
        oracle_unseen_f1 = [f1(y[keep], o_pred[keep], c) for c in unseen]
    # 误差类型
    wrong = y != pred
    same_loc_sev = 0; other_loc = 0
    for i in np.where(wrong & un)[0]:
        t, pn = names[y[i]], names[pred[i]]
        def loc(s):
            for pre in ("Inner", "Outer", "Ball"):
                if s.startswith(pre): return pre
            return s
        if loc(t) == loc(pn) and t != pn:
            same_loc_sev += 1
        else:
            other_loc += 1
    results[cid] = {
        "group": group_of(names), "names": names, "seen": seen, "unseen": unseen,
        "thresh": thresh, "unseen_f1": macro(y[un], pred[un], unseen) if unseen else None,
        "seen_f1": macro(y[~un], pred[~un], seen),
        "route_rate_unseen": float(routed[un].mean()) if un.any() else None,
        "miss_rate_unseen": float((~routed[un]).mean()) if un.any() else None,
        "acc_routed_unseen": float((pred[un & routed] == y[un & routed]).mean()) if (un & routed).any() else None,
        "masked_acc_unseen": float((pred[un & ~routed] == y[un & ~routed]).mean()) if (un & ~routed).any() else None,
        "same_loc_sev_wrong": same_loc_sev, "other_loc_wrong": other_loc,
        "oracle_unseen_f1": float(np.mean(oracle_unseen_f1)) if oracle_unseen_f1 else None,
        "per_class_unseen_f1": {names[c]: round(f1(y, pred, c), 3) for c in unseen},
        "n_unseen": int(un.sum()),
    }

print("%-10s %-6s %6s %6s %6s %6s %6s %6s %8s %8s" % (
    "client", "group", "all", "seen", "unseen", "route", "miss", "rAcc", "oracle", "sameLoc"))
for cid in sorted(results):
    r = results[cid]
    print("%-10s %-6s %6.3f %6.3f %6s %6s %6s %6s %8s %3d/%3d" % (
        cid, r["group"],
        0, r["seen_f1"],
        "%.3f" % r["unseen_f1"] if r["unseen_f1"] is not None else "n/a",
        "%.2f" % r["route_rate_unseen"] if r["route_rate_unseen"] is not None else "n/a",
        "%.2f" % r["miss_rate_unseen"] if r["miss_rate_unseen"] is not None else "n/a",
        "%.2f" % r["acc_routed_unseen"] if r["acc_routed_unseen"] is not None else "n/a",
        "%.3f" % r["oracle_unseen_f1"] if r["oracle_unseen_f1"] is not None else "n/a",
        r["same_loc_sev_wrong"], r["other_loc_wrong"]))
print()
for cid in sorted(results):
    r = results[cid]
    if r["group"] == "SDUST":
        print(cid, "unseen classes:", [r["names"][c] for c in r["unseen"]])
        print("  per-class unseen F1:", r["per_class_unseen_f1"])
        print("  thresh=%.3f route_rate=%.2f miss=%.2f acc_routed=%.2f masked_acc=%.2f" % (
            r["thresh"], r["route_rate_unseen"], r["miss_rate_unseen"],
            r["acc_routed_unseen"], r["masked_acc_unseen"]))
