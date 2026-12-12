"""两阶段：冻结主干，对本地可见类做 head / adapter+head 微调，提升 seen。

用法：
  python -m scripts.analysis.head_finetune --config ... --setting Setting1_M_clean \
    --run-dir outputs/v2/setting1_m_clean/night_fp_only_main_s7777 \
    --out .../head_ft.json --mode head --epochs 10 --lr 1e-3 --device cuda:0
"""

import argparse
import copy
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_provider.federated_data import load_config
from v2.pipeline import build_experiment, load_state
from scripts.analysis.backbone_eval import (check_backbone_coverage, check_backbone_load,
                                            restore_backbone)

GROUPS = {"CWRU": ["Client1", "Client2", "Client3", "Client4"],
          "SEU": ["Client5", "Client6"],
          "SDUST": ["Client7", "Client8", "Client9"],
          "HUST": ["Client10", "Client11", "Client12", "Client13", "Client14"]}


def _fmt(value):
    return "%.4f" % value if value is not None else "  n/a"


def group_of(cid, desc=None):
    """Prefer desc.json::source_group; fall back to legacy bearing groups."""
    if desc and desc.get("source_group"):
        return str(desc["source_group"])
    for g, cids in GROUPS.items():
        if cid in cids:
            return g
    return "?"


def f1(y, p, c):
    tp = int(((p == c) & (y == c)).sum()); fp = int(((p == c) & (y != c)).sum())
    fn = int(((p != c) & (y == c)).sum())
    return 2.0 * tp / (2 * tp + fp + fn) if tp else 0.0


def macro(y, p, classes):
    vals = [f1(y, p, c) for c in classes]
    return float(np.mean(vals)) if vals else 0.0


@torch.no_grad()
def embed(model, loader):
    model.eval()
    feats, labels, logits = [], [], []
    for x, y, _s, mask in loader:
        x, mask = x.to(device), mask.to(device)
        out = model(x, mask)
        f = (model.embed_prototype(x, mask)
             if hasattr(model, "embed_prototype") else out["shared_embedding"])
        feats.append(f.cpu()); labels.append(y.reshape(-1).long())
        logits.append(out["fine_logits"].cpu())
    return torch.cat(feats), torch.cat(labels), torch.cat(logits)


def _seen_only_result(e, seen, K, unseen=None):
    """Complete-donor / no-donor fallback: head-only prediction.

    For a complete donor ``unseen`` is empty and the unseen metric is None.
    For a client with missing classes but no available donor, keep the real
    unseen ids and still score the head-only predictions on those classes;
    excluding them would inflate the aggregate unseen F1.
    """
    unseen = list(unseen or [])
    head_te = e["lte"].clone()
    mask = torch.full_like(head_te, -1e9)
    mask[:, seen] = 0.0
    head_te = (head_te + mask).argmax(dim=1).numpy()
    y = e["yte"].numpy()
    return {"all": macro(y, head_te, list(range(K))),
            "seen": macro(y, head_te, seen),
            "unseen": macro(y, head_te, unseen) if unseen else None,
            "pred_seen": head_te,
            "route": np.zeros(y.shape[0], dtype=bool),
            "seen_ids": seen,
            "unseen_ids": unseen}


def adpr_predict(data, cid, saved_protos=None):
    e = data[cid]
    K = len(e["names"])
    means = {}
    for c in range(K):
        pos = e["ytr"] == c
        if pos.any():
            means[c] = e["ftr"][pos].mean(0)
    seen = sorted(means)
    unseen = [c for c in range(K) if c not in means]
    if not unseen:
        return _seen_only_result(e, seen, K)
    peers = [p for p in data if p != cid and tuple(data[p]["names"]) == tuple(e["names"])]
    donor = {}
    saved = (saved_protos or {}).get(tuple(e["names"]), {})
    for c in unseen:
        if c in saved:
            donor[c] = saved[c].float()
            continue
        vals, ws = [], []
        for p in peers:
            pos = data[p]["ytr"] == c
            if pos.any():
                vals.append(data[p]["ftr"][pos].mean(0))
                ws.append(float(pos.sum()))
        if vals:
            w = torch.tensor(ws)
            donor[c] = (torch.stack(vals) * w.unsqueeze(1)).sum(0) / w.sum()
    if not donor:
        return _seen_only_result(e, seen, K, unseen)
    seen_mat = F.normalize(torch.stack([means[c] for c in seen]), dim=1).to(device)
    dkeys = sorted(donor)
    donor_mat = F.normalize(torch.stack([donor[c] for c in dkeys]), dim=1).to(device)
    head_va = e["lva"].clone()
    mask = torch.full_like(head_va, -1e9); mask[:, seen] = 0.0
    head_va = (head_va + mask).argmax(dim=1).numpy()
    fva = F.normalize(e["fva"].to(device), dim=1)
    s_seen_va = (fva @ seen_mat.t()).max(dim=1).values
    s_un_va = (fva @ donor_mat.t()).max(dim=1).values
    thr = float(np.quantile((s_un_va - s_seen_va).cpu().numpy(), 0.95))
    head_te = e["lte"].clone()
    mask = torch.full_like(head_te, -1e9); mask[:, seen] = 0.0
    head_te = (head_te + mask).argmax(dim=1).numpy()
    fte = F.normalize(e["fte"].to(device), dim=1)
    s_seen_te = (fte @ seen_mat.t()).max(dim=1).values
    dc = fte @ donor_mat.t()
    s_un_te = dc.max(dim=1).values
    route = (s_un_te - s_seen_te).cpu().numpy() > thr
    pred = head_te.copy()
    if dkeys:
        pred[route] = np.array(dkeys)[dc.argmax(dim=1).cpu().numpy()[route]]
    y = e["yte"].numpy()
    return {"all": macro(y, pred, list(range(K))),
            "seen": macro(y, pred, seen),
            "unseen": macro(y, pred, unseen) if unseen else None,
            "pred_seen": head_te, "route": route, "seen_ids": seen, "unseen_ids": unseen}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--setting", default="Setting1_M_clean")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mode", choices=["head", "adapter_head"], default="head")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--use-saved-protos", action="store_true",
                    help="原型基线：使用 best.pt 中保存的服务器原型作为 donor（与主表口径一致）")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--backbone", default=None,
                    help="override/restore backbone; default reads run_dir/summary.json")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    cfg = load_config(args.config)
    restore_backbone(cfg, args.run_dir, override=args.backbone)
    global device
    device = torch.device(args.device if args.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    loaders, client_models, device, _ = build_experiment(
        cfg, setting=args.setting, device_spec=str(device))
    ckpt = torch.load(os.path.join(REPO, args.run_dir, "best.pt"),
                      map_location="cpu", weights_only=False)

    saved_protos = None
    if args.use_saved_protos and ckpt.get("protos") is not None:
        saved_protos = ckpt["protos"][0]
    models = {}
    for cid in sorted(loaders):
        m = client_models[cid].to(device)
        st = ckpt["clients"][cid]
        check_backbone_coverage(m, st["shared"], st["private"])
        check_backbone_load(load_state(m, st["shared"]))
        check_backbone_load(load_state(m, st["private"]))
        models[cid] = m

    before_data, after_data = {}, {}
    for cid in sorted(loaders):
        m = models[cid]
        ftr, ytr, ltr = embed(m, loaders[cid]["train"])
        fva, yva, lva = embed(m, loaders[cid]["val"])
        fte, yte, lte = embed(m, loaders[cid]["test"])
        names = list(loaders[cid]["train"].dataset.class_names)
        desc = loaders[cid]["train"].dataset.desc
        source_group = group_of(cid, desc)
        before_data[cid] = dict(ftr=ftr, ytr=ytr, fva=fva, lva=lva,
                                fte=fte, lte=lte, yte=yte, names=names,
                                source_group=source_group)
        if args.mode == "head":
            params = [p for n, p in m.named_parameters() if n.startswith("fine_head")]
        else:
            params = [p for n, p in m.named_parameters()
                      if n.startswith("fine_head") or n.startswith("private_adapter")]
        for p in m.parameters():
            p.requires_grad = False
        for p in params:
            p.requires_grad = True
        opt = torch.optim.Adam(params, lr=args.lr, weight_decay=args.wd)
        best_state, best_val = None, -1.0
        for epoch in range(args.epochs):
            # 关键：保持 eval（冻结 BN 统计与 dropout），只训练 head 参数
            m.eval()
            for x, y, _s, mask in loaders[cid]["train"]:
                x, y, mask = x.to(device), y.reshape(-1).long().to(device), mask.to(device)
                out = m(x, mask)
                loss = F.cross_entropy(out["fine_logits"], y,
                                       label_smoothing=args.label_smoothing)
                opt.zero_grad(); loss.backward(); opt.step()
            # VAL 只含可见类
            fva, yva, lva = embed(m, loaders[cid]["val"])
            val_f1 = macro(yva.numpy(), lva.argmax(dim=1).numpy(), sorted(set(yva.numpy().tolist())))
            if val_f1 > best_val:
                best_val = val_f1
                best_state = {n: p.detach().clone() for n, p in m.named_parameters()
                              if n.startswith("fine_head") or n.startswith("private_adapter")}
        with torch.no_grad():
            for n, p in m.named_parameters():
                if n in best_state:
                    p.copy_(best_state[n])
        # 主干冻结：嵌入不变，只更新 logits
        _, _, lva_after = embed(m, loaders[cid]["val"])
        _, _, lte_after = embed(m, loaders[cid]["test"])
        after_data[cid] = dict(ftr=ftr, ytr=ytr, fva=fva, lva=lva_after,
                               fte=fte, lte=lte_after, yte=yte, names=names,
                               source_group=source_group)

    before = {cid: adpr_predict(before_data, cid, saved_protos) for cid in before_data}
    after = {cid: adpr_predict(after_data, cid, saved_protos) for cid in after_data}

    grouped = defaultdict(list)
    for cid in sorted(after):
        grouped[after_data[cid].get("source_group", group_of(cid))].append(cid)
    src = {}
    for g, cids in grouped.items():
        src[g] = {}
        for tag, values in (("before", before), ("after", after)):
            agg = {}
            unseen_n = 0
            for k in ("all", "seen", "unseen"):
                vals = [values[c][k] for c in cids if values[c][k] is not None]
                if k == "unseen":
                    unseen_n = len(vals)
                agg[k] = round(float(np.mean(vals)), 4) if vals else None
            agg["unseen_n"] = unseen_n
            src[g][tag] = agg
    print("== %s / %s / mode=%s epochs=%d ==" % (args.setting, args.run_dir, args.mode, args.epochs))
    for g in sorted(src):
        b, a = src[g]["before"], src[g]["after"]
        print("%-6s before all=%s seen=%s unseen=%s | after all=%s seen=%s unseen=%s (unseen_n=%d)"
              % (g, _fmt(b["all"]), _fmt(b["seen"]), _fmt(b["unseen"]),
                 _fmt(a["all"]), _fmt(a["seen"]), _fmt(a["unseen"]), a["unseen_n"]))
    for tag, data in (("before", before), ("after", after)):
        vals = {k: [v[k] for v in data.values() if v[k] is not None]
                for k in ("all", "seen", "unseen")}
        print("%-6s macro all=%.4f seen=%.4f unseen=%.4f"
              % (tag, float(np.mean(vals["all"])), float(np.mean(vals["seen"])),
                 float(np.mean(vals["unseen"]))))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump({"source": src,
                   "before": {c: {k: before[c][k] for k in ("all", "seen", "unseen")} for c in before},
                   "after": {c: {k: after[c][k] for k in ("all", "seen", "unseen")} for c in after},
                   "args": vars(args)}, open(args.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
