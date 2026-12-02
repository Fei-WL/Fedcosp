"""用 Client1（CWRU，隐藏 Ball）的真实样本演示 ADPR 路由与 CL-peer 的作用。"""
import os, sys, json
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

@torch.no_grad()
def embed(model, loader, with_logits=False):
    model.eval()
    feats, labels, logits = [], [], []
    for x, y, _s, mask in loader:
        x, mask = x.to(device), mask.to(device)
        out = model(x, mask)
        f = (model.embed_prototype(x, mask)
             if hasattr(model, "embed_prototype") else out["shared_embedding"])
        feats.append(f.cpu()); labels.append(y.reshape(-1).long())
        if with_logits:
            logits.append(out["fine_logits"].cpu())
    return (torch.cat(feats), torch.cat(labels),
            (torch.cat(logits) if logits else None))

models = {}
for cid in sorted(loaders):
    m = client_models[cid].to(device)
    st = ckpt["clients"][cid]
    load_state(m, st["shared"]); load_state(m, st["private"])
    models[cid] = m

cid = "Client1"
names = list(loaders[cid]["train"].dataset.class_names)
K = len(names)
m = models[cid]
ftr, ytr, _ = embed(m, loaders[cid]["train"])
fva, yva, _ = embed(m, loaders[cid]["val"])
fte, yte, lte = embed(m, loaders[cid]["test"], with_logits=True)

means = {}
for c in range(K):
    pos = ytr == c
    if pos.any():
        means[c] = ftr[pos].mean(0)
seen = sorted(means)
unseen = [c for c in range(K) if c not in means]
print("Client1 classes:", names)
print("本地可见类:", [names[c] for c in seen], " 缺失类:", [names[c] for c in unseen])

peers = [x for x in models if x != cid
         and tuple(loaders[x]["train"].dataset.class_names) == tuple(names)]
print("同组 donor 客户端:", peers)

def peer_proto(cls):
    num, den = 0.0, 0.0
    for p in peers:
        fp, yp, _ = embed(models[p], loaders[p]["train"])
        pos = yp == cls
        if pos.any():
            w = float(pos.sum())
            num = num + w * fp[pos].mean(0)
            den += w
    return num / den if den > 0 else None

seen_mat = F.normalize(torch.stack([means[c] for c in seen]), dim=1).to(device)
donor = {}
for c in unseen:
    pm = peer_proto(c)
    if pm is not None:
        donor[c] = F.normalize(pm.unsqueeze(0), dim=1).squeeze(0).to(device)
donor_keys = sorted(donor)
donor_mat = F.normalize(torch.stack([donor[c] for c in donor_keys]), dim=1)
print("donor 原型来自:", {names[c]: "peer 均值" for c in donor_keys})

# VAL seen 的 margin 分位数阈值（fprq5）
fva_d = F.normalize(fva.to(device), dim=1)
seen_cos_va = (fva_d @ seen_mat.t()).max(1).values
donor_cos_va = (fva_d @ donor_mat.t()).max(1).values
z_val = (donor_cos_va - seen_cos_va).cpu().numpy()
thr = float(np.quantile(z_val, 0.95))

# TEST 上的 ADPR
fte_d = F.normalize(fte.to(device), dim=1)
sc = fte_d @ seen_mat.t()
dc = fte_d @ donor_mat.t()
seen_pred = torch.tensor(seen)[sc.argmax(1).cpu()].numpy()
un_pred = torch.tensor(donor_keys)[dc.argmax(1).cpu()].numpy()
z = (dc.max(1).values - sc.max(1).values).cpu().numpy()
routed = z > thr
pred = seen_pred.copy()
pred[routed] = un_pred[routed]

def f1(y, p, c):
    tp = int(((p == c) & (y == c)).sum()); fp = int(((p == c) & (y != c)).sum())
    fn = int(((p != c) & (y == c)).sum())
    return 2.0 * tp / (2 * tp + fp + fn) if tp else 0.0

def macro(y, p, classes):
    return float(np.mean([f1(y, p, c) for c in classes]))

y = yte.numpy()
head_pred = lte.argmax(1).numpy()
print()
print("=== TEST 结果对比（Client1） ===")
print("head-only:  all=%.4f unseen(Ball)=%.4f" % (macro(y, head_pred, list(range(K))), f1(y, head_pred, [c for c in unseen][0])))
print("ADPR:       all=%.4f unseen(Ball)=%.4f" % (macro(y, pred, list(range(K))), f1(y, pred, [c for c in unseen][0])))
for c in unseen:
    ball = c
ball = unseen[0]
acc_route = routed[y == ball].mean() if (y == ball).any() else 0
print("Ball 样本被路由到 unseen 的比例: %.3f (阈值 thr=%.3f)" % (acc_route, thr))
print("Ball 样本最终分类正确的比例: %.3f" % (pred[y == ball] == ball).mean())
print("seen 样本被误路由到 unseen 的比例: %.3f" % routed[y != ball].mean())

print()
print("=== 举例：3 个真实 Ball 测试样本 ===")
idx = np.where(y == ball)[0][:5]
seen_names = [names[c] for c in seen]
for i in idx[:3]:
    print("样本 %d: true=Ball" % i)
    print("  max cos to seen 原型 (%s) = %.3f" % (", ".join(seen_names), float(sc[i].max())))
    print("  cos to donor Ball 原型              = %.3f" % float(dc[i, donor_keys.index(ball)] if ball in donor_keys else float('nan')))
    print("  margin z = %.3f, thr = %.3f -> %s" % (float(z[i]), thr, "路由到 unseen" if routed[i] else "走本地头"))
    print("  预测 = %s (%s)" % (names[int(pred[i])], "正确" if pred[i] == ball else "错误"))

print()
print("=== 举例：2 个真实 InnerRace 测试样本（seen） ===")
inner_idx = names.index("InnerRace")
idx2 = np.where(y == inner_idx)[0][:2]
for i in idx2:
    print("样本 %d: true=InnerRace" % i)
    print("  max cos to seen = %.3f, cos to donor Ball = %.3f" % (float(sc[i].max()), float(dc[i, donor_keys.index(ball)] if ball in donor_keys else float('nan'))))
    print("  margin z = %.3f, thr = %.3f -> %s, 预测=%s" % (float(z[i]), thr, "路由到 unseen" if routed[i] else "走本地头", names[int(pred[i])]))
