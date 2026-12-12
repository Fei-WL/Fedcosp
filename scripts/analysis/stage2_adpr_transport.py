"""Attribution check: transported prototypes + original ADPR readout.

Keeps the FedSC+groupBN seen fine head and the original ADPR routing; only the
unseen donor prototypes are replaced by episodic transport outputs.  This
separates transport quality from the virtual-feature unified-head side effects.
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
from scripts.analysis import head_finetune as hf  # noqa: E402
from scripts.analysis import stage2_transport as s2  # noqa: E402
from scripts.analysis.head_finetune import embed, macro  # noqa: E402
from v2.pipeline import build_experiment, load_state  # noqa: E402
from scripts.analysis.backbone_eval import (check_backbone_coverage, check_backbone_load,
                                            restore_backbone)  # noqa: E402

GROUPS = {"CWRU": ["Client1", "Client2", "Client3", "Client4"],
          "SEU": ["Client5", "Client6"],
          "SDUST": ["Client7", "Client8", "Client9"],
          "HUST": ["Client10", "Client11", "Client12", "Client13", "Client14"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--setting", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--transport", default="mean",
                    choices=["donor", "mean", "ridge", "procrustes",
                             "deepsets", "elpg", "neural", "mlp", "linear"])
    ap.add_argument("--transport-wd", type=float, default=1e-2)
    ap.add_argument("--transport-rank", type=int, default=16)
    ap.add_argument("--transport-gamma", type=float, default=0.3)
    ap.add_argument("--readout", default="adpr",
                    choices=["adpr", "fixed_donor_threshold", "pure_proto"])
    ap.add_argument("--procrustes-alpha", type=float, default=1.0)
    ap.add_argument("--reliability-gate", default="none",
                    choices=["none", "hard", "seu_fallback", "heuristic"])
    ap.add_argument("--gate-min-donors", type=int, default=2)
    ap.add_argument("--gate-min-shared", type=int, default=2)
    ap.add_argument("--analysis-seed", type=int, default=1234)
    ap.add_argument("--head-seed", type=int, default=None)
    ap.add_argument("--transport-seed", type=int, default=None)
    ap.add_argument("--base", default="peer", choices=["peer", "saved"])
    ap.add_argument("--backbone", default=None,
                    help="override/restore backbone; default reads run_dir/summary.json")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--fpr", type=float, default=0.95)
    ap.add_argument("--cal-epochs", type=int, default=10)
    args = ap.parse_args()
    if args.base == "saved" and args.transport != "donor":
        raise SystemExit("--base saved is only defined for donor; use donor_saved "
                         "explicitly, or run these transports with --base peer")

    head_seed = args.analysis_seed if args.head_seed is None else args.head_seed
    transport_seed = (args.analysis_seed if args.transport_seed is None
                      else args.transport_seed)
    s2.set_seed(head_seed)
    cfg = load_config(args.config)
    restore_backbone(cfg, args.run_dir, override=args.backbone)
    device = torch.device(args.device)
    hf.device = device
    loaders, client_models, device, _ = build_experiment(
        cfg, setting=args.setting, device_spec=str(device))
    ckpt = torch.load(os.path.join(REPO, args.run_dir, "best.pt"),
                      map_location="cpu", weights_only=False)
    normal_index = int(cfg.get("task", {}).get("normal_local_index", 0))
    saved_protos = ckpt.get("protos", [None])[0] or {}

    data, parents = {}, {}
    for cid in sorted(loaders):
        m = client_models[cid]
        st = ckpt["clients"][cid]
        check_backbone_coverage(m, st["shared"], st["private"])
        check_backbone_load(load_state(m, st["shared"]))
        check_backbone_load(load_state(m, st["private"]))
        m.to(device)
        ftr, ytr, ltr = embed(m, loaders[cid]["train"])
        fva, yva, lva = embed(m, loaders[cid]["val"])
        fte, yte, lte = embed(m, loaders[cid]["test"])
        # Head-only calibration, exactly as the FedSC baseline protocol.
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
            _, yv, lv = embed(m, loaders[cid]["val"])
            v = macro(yv.numpy(), lv.argmax(1).numpy(),
                      sorted(set(yv.numpy().tolist())))
            if v > best_val:
                best_val = v
                best_state = {n: p.detach().clone() for n, p in m.named_parameters()
                              if n.startswith("fine_head")}
        with torch.no_grad():
            for n, p in m.named_parameters():
                if n in best_state:
                    p.copy_(best_state[n])
        _, _, lte = embed(m, loaders[cid]["test"])
        _, _, lva = embed(m, loaders[cid]["val"])
        names = list(loaders[cid]["train"].dataset.class_names)
        desc = load_client_desc(os.path.dirname(loaders[cid]["train"].dataset.inputs_path))
        seen = [int(c) for c in (desc.get("seen_class_ids") or list(range(len(names))))]
        K = len(names)
        mu, var, _, _ = s2.s1.class_stats(ftr, ytr, K)
        ftr_d = ftr.to(device); ytr_d = ytr.to(device)
        fva_d = fva.to(device); fte_d = fte.to(device)
        data[cid] = dict(ftr=ftr_d, ytr=ytr_d, fva=fva_d, yva=yva, lva=lva,
                         fte=fte_d, yte=yte, lte=lte, names=names, seen=seen,
                         K=K, mu=mu.to(device), var=var.to(device),
                         source_group=desc.get("source_group"),
                         saved=saved_protos.get(tuple(names), {}))
        parents[cid] = s2.parent_means(ftr_d, ytr_d, normal_index)

    all_eps = []
    for cid in sorted(data):
        classes = [c for c in sorted(data[cid]["seen"]) if int(c) != int(normal_index)]
        for cls in classes:
            ep = s2.make_episode(cid, cls, data, parents, normal_index)
            if ep is not None:
                all_eps.append(ep)
    train_eps, val_eps = s2.split_episodes(all_eps)
    if not val_eps:
        val_eps = train_eps[-max(1, len(train_eps) // 5):]
    s2.set_seed(transport_seed)
    model = s2.train_transport(args.transport, data[cid]["mu"].shape[1],
                               train_eps, val_eps, device,
                               epochs=args.epochs, lr=args.lr,
                               gamma=args.transport_gamma,
                               weight_decay=args.transport_wd,
                               rank=args.transport_rank)

    def recon(eps):
        from collections import defaultdict
        by = defaultdict(list)
        for ep in eps:
            pred = s2.transport_proto(args.transport, model, ep,
                                      args.transport_gamma,
                                      alpha=args.procrustes_alpha)
            by[ep.get("source", "?")].append(float((pred * ep["target"]).sum()))
        per = {k: float(np.mean(v)) for k, v in by.items()}
        return (float(np.mean(list(per.values()))) if per else float("nan")), per

    recon_train, recon_train_src = recon(train_eps)
    recon_val, recon_val_src = recon(val_eps)

    per_client = {}
    for cid in sorted(data):
        d = data[cid]
        K = len(d["names"])
        seen = d["seen"]
        unseen = [c for c in range(K) if c not in set(seen)]
        # prototypes: seen local; unseen transported prior
        protos = d["mu"].clone()
        donor_fixed = {}
        transport_diag = []
        for c in unseen:
            saved = d.get("saved", {})
            if (args.transport == "donor" and args.base == "saved" and c in saved):
                protos[c] = F.normalize(saved[c].to(device).unsqueeze(0), dim=1).squeeze(0)
                continue
            base = saved[c] if (args.base == "saved" and c in saved) else None
            ep = s2.make_episode_missing(cid, c, data, parents, normal_index, base=base)
            if ep is not None:
                donor_fixed[c] = ep["mean_donor"]
                n_shared = [int(x.shape[0]) for x in ep["donor_shared"]]
                ridge_ok = any(n >= 2 for n in n_shared)
                fallback = (args.transport in ("ridge", "procrustes") and not ridge_ok)
                pred = s2.transport_proto(args.transport, model, ep,
                                          gamma=args.transport_gamma,
                                          alpha=args.procrustes_alpha)
                rho = 1.0
                gate_diag = None
                if args.transport == "procrustes" and args.reliability_gate != "none":
                    rho = s2.reliability_weight(
                        ep, mode=args.reliability_gate, source=ep.get("source"),
                        min_donors=args.gate_min_donors,
                        min_shared=args.gate_min_shared)
                    gate_diag = s2.procrustes_diagnostics(ep)
                transport_diag.append({
                    "class": int(c), "donors": len(n_shared),
                    "min_shared": min(n_shared) if n_shared else 0,
                    "max_shared": max(n_shared) if n_shared else 0,
                    "fallback_mean": bool(fallback),
                    "reliability_rho": float(rho),
                    "gate_diag": gate_diag,
                })
                if rho <= 0.0:
                    protos[c] = ep["mean_donor"]
                elif rho >= 1.0:
                    protos[c] = pred
                else:
                    protos[c] = F.normalize(
                        (1.0 - rho) * ep["mean_donor"] + rho * pred, dim=0)
            else:
                transport_diag.append({"class": int(c), "donors": 0,
                                       "fallback": "no_donor"})
                # Never leave a missing prototype as a zero vector.
                if c in saved:
                    protos[c] = F.normalize(saved[c].to(device).unsqueeze(0), dim=1).squeeze(0)
                else:
                    fault = [protos[s] for s in seen if s != normal_index]
                    protos[c] = F.normalize(torch.stack(fault).mean(0).unsqueeze(0),
                                             dim=1).squeeze(0)
        if donor_fixed:
            donor_fixed_mat = F.normalize(torch.stack(
                [donor_fixed.get(c, protos[c]) for c in unseen]), dim=1).to(device)
        else:
            donor_fixed_mat = None
        seen_mat = F.normalize(torch.stack([protos[c] for c in seen]), dim=1).to(device)
        donor_mat = (F.normalize(torch.stack([protos[c] for c in unseen]), dim=1).to(device)
                     if unseen else None)
        # ADPR exactly as head_finetune
        head_va = d["lva"].clone()
        mask_va = torch.full_like(head_va, -1e9); mask_va[:, seen] = 0.0
        head_va = (head_va + mask_va).argmax(1).numpy()
        fva = F.normalize(d["fva"].to(device), dim=1)
        s_seen_va = (fva @ seen_mat.t()).max(1).values
        if donor_mat is not None:
            s_un_va = (fva @ donor_mat.t()).max(1).values
            thr = float(np.quantile((s_un_va - s_seen_va).cpu().numpy(), args.fpr))
        else:
            thr = 1e9
        if donor_fixed_mat is not None:
            s_un_va_fixed = (fva @ donor_fixed_mat.t()).max(1).values
            thr_fixed = float(np.quantile((s_un_va_fixed - s_seen_va).cpu().numpy(), args.fpr))
        else:
            thr_fixed = 1e9
        head_te = d["lte"].clone()
        mask_te = torch.full_like(head_te, -1e9); mask_te[:, seen] = 0.0
        head_pred = (head_te + mask_te).argmax(1).numpy()
        fte = F.normalize(d["fte"].to(device), dim=1)
        s_seen_te = (fte @ seen_mat.t()).max(1).values
        pred = head_pred.copy()
        route_n = 0
        if args.readout == "pure_proto":
            all_mat = F.normalize(torch.stack([protos[c] for c in range(K)]), dim=1)
            pred = (fte @ all_mat.t()).argmax(1).detach().cpu().numpy()
        elif donor_mat is not None and unseen:
            if args.readout == "fixed_donor_threshold":
                s_route = (fte @ donor_fixed_mat.t()).max(1).values
                thr_use = thr_fixed
            else:
                s_route = (fte @ donor_mat.t()).max(1).values
                thr_use = thr
            route = ((s_route - s_seen_te) > thr_use).detach().cpu().numpy()
            un_pred = np.array(unseen)[(fte @ donor_mat.t()).argmax(1).detach().cpu().numpy()]
            pred[route] = un_pred[route]
            route_n = int(route.sum())
        y = d["yte"].numpy()
        per_client[cid] = {
            "all": macro(y, pred, list(range(K))),
            "seen": macro(y, pred, seen),
            "unseen": macro(y, pred, unseen) if unseen else None,
            "route": route_n,
            "n": int(len(y)),
            "transport_diag": transport_diag,
        }

    grouped = {}
    for cid in per_client:
        g = data[cid].get("source_group") or s2.source_of(cid)
        grouped.setdefault(g, []).append(cid)
    src = {}
    for g, cids in grouped.items():
        src[g] = {}
        for k in ("all", "seen", "unseen"):
            vals = [per_client[c][k] for c in cids
                    if per_client[c][k] is not None]
            src[g][k] = float(np.mean(vals)) if vals else None
    transport_config = {
        "rank": args.transport_rank,
        "weight_decay": args.transport_wd,
        "epochs": args.epochs,
        "lr": args.lr,
        "gamma": args.transport_gamma,
        "readout": args.readout,
        "procrustes_alpha": args.procrustes_alpha,
        "reliability_gate": args.reliability_gate,
        "gate_min_donors": args.gate_min_donors,
        "gate_min_shared": args.gate_min_shared,
        "train_episodes": len(train_eps),
        "val_episodes": len(val_eps),
        "param_count": int(getattr(model, "_param_count", 0)) if model is not None else 0,
        "recon_train": recon_train,
        "recon_val": recon_val,
        "recon_train_source": recon_train_src,
        "recon_val_source": recon_val_src,
        "val_source_scores": getattr(model, "_val_source_scores", {}),
        "best_val": float(getattr(model, "_best_val", 0.0)) if model is not None else 0.0,
        "best_epoch": int(getattr(model, "_best_epoch", -1)) if model is not None else -1,
        "param_norm": float(getattr(model, "_param_norm", 0.0)) if model is not None else 0.0,
        "head_seed": head_seed,
        "transport_seed": transport_seed,
        "train_source_counts": {s: sum(1 for e in train_eps if e.get("source") == s)
                                for s in sorted({e.get("source") for e in train_eps})},
        "val_source_counts": {s: sum(1 for e in val_eps if e.get("source") == s)
                              for s in sorted({e.get("source") for e in val_eps})},
    }
    result = {"setting": args.setting, "run_dir": args.run_dir,
              "backbone": cfg.get("model", {}).get("backbone"),
              "transport": args.transport, "fpr": args.fpr,
              "analysis_seed": args.analysis_seed, "base": args.base,
              "transport_config": transport_config,
              "per_client": per_client, "source": src,
              "source_macro": float(np.mean([v["all"] for v in src.values()])),
              "source_macro_seen": float(np.mean([v["seen"] for v in src.values()])),
              "source_macro_unseen": (
                  float(np.mean([v["unseen"] for v in src.values()
                                 if v["unseen"] is not None]))
                  if any(v["unseen"] is not None for v in src.values()) else None)}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(result, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    unseen = result["source_macro_unseen"]
    print("transport=%s source all=%.4f seen=%.4f unseen=%s" % (
        args.transport, result["source_macro"], result["source_macro_seen"],
        "%.4f" % unseen if unseen is not None else "n/a"))
    print("saved", args.out)


if __name__ == "__main__":
    main()
