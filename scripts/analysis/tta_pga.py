"""Exploratory Parent-Gated Anchored Unseen-Prototype TTA (PGA-TTA).

Protocol note: this is an exploratory ONLINE TRANSDUCTIVE run on the current
TEST stream (unlabeled test features are used for adaptation; labels are only
used for final metrics).  It is NOT directly comparable to the inductive table.
A rigorous ADAPT/TEST split is required before paper reporting.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from data_provider.federated_data import load_config  # noqa: E402
from data_provider.federated_dataset import load_client_desc  # noqa: E402
from federated.metrics import multiclass_metrics  # noqa: E402
from scripts.analysis.head_finetune import macro  # noqa: E402
from v2.pipeline import build_experiment, load_state  # noqa: E402

GROUPS = {"CWRU": ["Client1", "Client2", "Client3", "Client4"],
          "SEU": ["Client5", "Client6"],
          "SDUST": ["Client7", "Client8", "Client9"],
          "HUST": ["Client10", "Client11", "Client12", "Client13", "Client14"]}


@torch.no_grad()
def infer(model, loader, device):
    model.eval()
    feats, fine, coarse, labels = [], [], [], []
    for x, y, _s, mask in loader:
        x = x.to(device); mask = mask.to(device)
        out = model(x, mask)
        feats.append(out["shared_embedding"].detach())
        fine.append(out["fine_logits"].detach())
        coarse.append(torch.softmax(out["coarse_logits"], dim=1)[:, 1].detach())
        labels.append(y.reshape(-1).long())
    return (torch.cat(feats), torch.cat(fine), torch.cat(coarse), torch.cat(labels))


def adpr_eval(fte, fine_te, coarse_te, seen, unseen, seen_mat, unseen_mat, thr, use_parent=False):
    seen_ids = list(seen)
    mask = torch.full_like(fine_te, -1e9); mask[:, seen_ids] = 0.0
    head_pred = (fine_te + mask).argmax(1).cpu().numpy()
    fte = F.normalize(fte, dim=1)
    s_seen = (fte @ seen_mat.t()).max(1).values
    dc = fte @ unseen_mat.t()
    s_un = dc.max(1).values
    route = (s_un - s_seen).cpu().numpy() > thr
    if use_parent:
        route = route & (coarse_te.cpu().numpy() > 0.5)
    pred = head_pred.copy()
    if unseen:
        un_pred = np.array(unseen)[dc.argmax(1).cpu().numpy()]
        pred[route] = un_pred[route]
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--setting", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--eta", type=float, default=0.1)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--parent-thr", type=float, default=0.5)
    ap.add_argument("--fpr", type=float, default=0.95)
    ap.add_argument("--min-count", type=float, default=5.0)
    ap.add_argument("--cal-epochs", type=int, default=10)
    ap.add_argument("--assignment", default="all", choices=["all", "unseen"])
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device)
    loaders, client_models, device, _ = build_experiment(
        cfg, setting=args.setting, device_spec=str(device))
    ckpt = torch.load(os.path.join(REPO, args.run_dir, "best.pt"),
                      map_location="cpu", weights_only=False)
    saved_protos = ckpt.get("protos", [None])[0] or {}
    per_client = {}
    for cid in sorted(loaders):
        m = client_models[cid]
        st = ckpt["clients"][cid]
        load_state(m, st["shared"]); load_state(m, st["private"]); m.to(device)
        # fine-head calibration
        params = [p for n, p in m.named_parameters() if n.startswith("fine_head")]
        for p in m.parameters():
            p.requires_grad = False
        for p in params:
            p.requires_grad = True
        opt = torch.optim.Adam(params, lr=1e-3)
        best_state, best_val = None, -1.0
        for _epoch in range(args.cal_epochs):
            m.eval()
            for x, y, _s, mask in loaders[cid]["train"]:
                x, y, mask = x.to(device), y.reshape(-1).long().to(device), mask.to(device)
                loss = F.cross_entropy(m(x, mask)["fine_logits"], y)
                opt.zero_grad(); loss.backward(); opt.step()
            fva, lva, cva, yva = infer(m, loaders[cid]["val"], device)
            v = macro(yva.detach().cpu().numpy(), lva.argmax(1).detach().cpu().numpy(),
                      sorted(set(yva.detach().cpu().numpy().tolist())))
            if v > best_val:
                best_val = v
                best_state = {n: p.detach().clone() for n, p in m.named_parameters()
                              if n.startswith("fine_head")}
        with torch.no_grad():
            for n, p in m.named_parameters():
                if n in best_state:
                    p.copy_(best_state[n])
        ftr, ltr, ctr, ytr = infer(m, loaders[cid]["train"], device)
        fva, lva, cva, yva = infer(m, loaders[cid]["val"], device)
        fte, lte, cte, yte = infer(m, loaders[cid]["test"], device)
        names = list(loaders[cid]["train"].dataset.class_names)
        desc = load_client_desc(os.path.dirname(loaders[cid]["train"].dataset.inputs_path))
        seen = [int(c) for c in (desc.get("seen_class_ids") or list(range(len(names))))]
        K = len(names); unseen = [c for c in range(K) if c not in set(seen)]
        # local seen prototypes
        seen_mu = []
        for c in seen:
            pos = ytr == c
            seen_mu.append(ftr[pos].mean(0))
        seen_mat = F.normalize(torch.stack(seen_mu), dim=1)
        # unseen: saved FedSC prototype if available, else peer mean
        uns = []
        for c in unseen:
            if c in saved_protos.get(tuple(names), {}):
                uns.append(saved_protos[tuple(names)][c].to(device))
            else:
                peer = [p for p in loaders if p != cid
                        and list(loaders[p]["train"].dataset.class_names) == names]
                vals = []
                for p in peer:
                    fp, _lp, _cp, yp = infer(client_models[p], loaders[p]["train"], device)
                    pos = yp == c
                    if int(pos.sum()) > 0:
                        vals.append(fp[pos].mean(0))
                uns.append(torch.stack(vals).mean(0) if vals else ftr.mean(0))
        unseen_mat = F.normalize(torch.stack(uns), dim=1)
        # ADPR threshold on val, fixed for both no-TTA and TTA
        fva_n = F.normalize(fva, dim=1)
        s_seen_va = (fva_n @ seen_mat.t()).max(1).values
        if unseen:
            s_un_va = (fva_n @ unseen_mat.t()).max(1).values
            thr = float(np.quantile((s_un_va - s_seen_va).cpu().numpy(), args.fpr))
        else:
            thr = 1e9
        # baseline no-TTA
        pred0 = adpr_eval(fte, lte, cte, seen, unseen, seen_mat, unseen_mat, thr)
        y = yte.detach().cpu().numpy()
        base = {"all": macro(y, pred0, list(range(K))),
                "seen": macro(y, pred0, seen),
                "unseen": macro(y, pred0, unseen) if unseen else None}
        # online PGA-TTA
        cur_un = unseen_mat.clone()
        preds = []
        seen_count = len(seen)
        for start in range(0, len(fte), 64):
            z = F.normalize(fte[start:start + 64], dim=1)
            lf = lte[start:start + 64]
            cf = cte[start:start + 64]
            fault = cf > args.parent_thr
            if unseen and int(fault.sum()) > 0:
                zf = z[fault]
                if args.assignment == "unseen":
                    s_seen_f = (zf @ seen_mat.t()).max(1).values
                    s_un_f = (zf @ cur_un.t()).max(1).values
                    take = s_un_f > s_seen_f
                    zf = zf[take]
                    q = (torch.softmax((zf @ cur_un.t()) / args.tau, dim=1)
                         if zf.shape[0] > 0 else None)
                else:
                    all_mat = torch.cat([seen_mat, cur_un], 0)
                    q = torch.softmax((zf @ all_mat.t()) / args.tau, dim=1)
                if q is not None:
                    for ui, c in enumerate(unseen):
                        w = q[:, ui] if args.assignment == "unseen" else q[:, seen_count + ui]
                        den = w.sum()
                        if float(den) >= args.min_count:
                            mean = (w.unsqueeze(1) * zf).sum(0) / den
                            cur_un[ui] = F.normalize(
                                (1 - args.eta) * cur_un[ui] + args.eta * mean, dim=0)
            preds.append(adpr_eval(z, lf, cf, seen, unseen, seen_mat,
                                   F.normalize(cur_un, dim=1), thr))
        pred = np.concatenate(preds)
        tta = {"all": macro(y, pred, list(range(K))),
               "seen": macro(y, pred, seen),
               "unseen": macro(y, pred, unseen) if unseen else None}
        per_client[cid] = {"no_tta": base, "tta": tta, "thr": thr,
                           "n": int(len(y))}
    out = {"setting": args.setting, "run_dir": args.run_dir,
           "eta": args.eta, "tau": args.tau,
           "protocol": "online_transductive_test_stream",
           "per_client": per_client}
    src = {}
    for g, cids in GROUPS.items():
        cids = [c for c in cids if c in per_client]
        if cids:
            src[g] = {}
            for key in ("no_tta", "tta"):
                src[g][key] = {k: float(np.mean([per_client[c][key][k] for c in cids]))
                               for k in ("all", "seen", "unseen")}
    out["source"] = src
    for key in ("no_tta", "tta"):
        out[key] = {k: float(np.mean([v[key][k] for v in src.values()]))
                    for k in ("all", "seen", "unseen")}
    out["delta"] = {k: out["tta"][k] - out["no_tta"][k] for k in ("all", "seen", "unseen")}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("noTTA all=%.4f seen=%.4f unseen=%.4f" % (
        out["no_tta"]["all"], out["no_tta"]["seen"], out["no_tta"]["unseen"]))
    print("TTA   all=%.4f seen=%.4f unseen=%.4f delta_unseen=%+.4f" % (
        out["tta"]["all"], out["tta"]["seen"], out["tta"]["unseen"],
        out["delta"]["unseen"]))
    print("saved", args.out)


if __name__ == "__main__":
    main()
