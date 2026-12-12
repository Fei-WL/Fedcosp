"""Extract real-feature geometry for journal Fig. 8 on a single GPU.

Selects a target client / missing class with >=2 donors from HUST or SDUST,
projects target test features and donor/transported prototypes to 2D via PCA,
and writes one JSON file for plotting.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from data_provider.federated_data import load_config
from data_provider.federated_dataset import load_client_desc
from scripts.analysis import head_finetune as hf
from scripts.analysis import stage1_unified_head as s1
from scripts.analysis import stage2_transport as s2
from scripts.analysis.backbone_eval import check_backbone_coverage, check_backbone_load, restore_backbone
from v2.pipeline import build_experiment, load_state


def pca2(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(0, keepdims=True)
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    return x @ vt[:2].T


def load_data(cfg, setting, run_dir, device):
    loaders, models, device, _ = build_experiment(cfg, setting=setting, device_spec=str(device))
    ckpt = torch.load(os.path.join(REPO, run_dir, "best.pt"), map_location="cpu", weights_only=False)
    data, parents = {}, {}
    for cid in sorted(loaders):
        m = models[cid].to(device)
        st = ckpt["clients"][cid]
        check_backbone_coverage(m, st["shared"], st["private"])
        check_backbone_load(load_state(m, st["shared"]))
        check_backbone_load(load_state(m, st["private"]))
        for p in m.parameters():
            p.requires_grad = False
        ftr, ytr, _ = hf.embed(m, loaders[cid]["train"])
        fva, yva, _ = hf.embed(m, loaders[cid]["val"])
        fte, yte, _ = hf.embed(m, loaders[cid]["test"])
        names = list(loaders[cid]["train"].dataset.class_names)
        desc = load_client_desc(os.path.dirname(loaders[cid]["train"].dataset.inputs_path))
        seen = [int(c) for c in (desc.get("seen_class_ids") or list(range(len(names))))]
        K = len(names)
        mu, var, _, _ = s1.class_stats(ftr, ytr, K)
        data[cid] = dict(ftr=ftr, ytr=ytr, fva=fva, yva=yva, fte=fte, yte=yte,
                         names=names, seen=seen, K=K, mu=mu.to(device), var=var.to(device))
        parents[cid] = s2.parent_means(ftr.to(device), ytr.to(device), 0)
    return loaders, data, parents, device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--setting", default="Setting1_M_clean")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-points", type=int, default=300)
    args = ap.parse_args()

    cfg = load_config(args.config)
    restore_backbone(cfg, args.run_dir)
    device = torch.device(args.device)
    hf.device = device
    loaders, data, parents, device = load_data(cfg, args.setting, args.run_dir, device)

    candidates = []
    for cid in sorted(data):
        d = data[cid]
        unseen = [c for c in range(d["K"]) if c not in set(d["seen"])]
        if not unseen:
            continue
        for c in unseen:
            ep = s2.make_episode_missing(cid, c, data, parents, 0)
            if ep is None or len(ep["donor_shared"]) < 2:
                continue
            donor = ep["mean_donor"]
            proc = s2.transport_proto("procrustes", None, ep)
            y = d["yte"].to(device)
            f = d["fte"].to(device)
            mask = y == c
            if int(mask.sum()) < 5:
                continue
            target_mean = f[mask].mean(0)
            # Both predictions live in the same prototype space.
            d_cos = float(torch.nn.functional.cosine_similarity(donor.unsqueeze(0), target_mean.unsqueeze(0)))
            p_cos = float(torch.nn.functional.cosine_similarity(proc.unsqueeze(0), target_mean.unsqueeze(0)))
            source = s2.source_of(cid)
            if source not in ("HUST", "SDUST"):
                continue
            candidates.append({"cid": cid, "class": int(c), "source": source,
                               "donors": len(ep["donor_shared"]),
                               "gain": p_cos - d_cos,
                               "donor": donor, "proc": proc, "ep": ep,
                               "target_mean": target_mean, "fte": f, "yte": y,
                               "names": d["names"]})
    if not candidates:
        raise SystemExit("no candidate found")
    best = max(candidates, key=lambda x: x["gain"])

    f = best["fte"]
    y = best["yte"]
    mask = (y == best["class"])
    pts = f[mask][: args.max_points].detach().cpu().numpy()
    donor = best["donor"].detach().cpu().numpy()
    proc = best["proc"].detach().cpu().numpy()
    target_mean = best["target_mean"].detach().cpu().numpy()

    all_vecs = np.stack([pts.mean(0), donor, proc, target_mean], 0)
    # Fit PCA on test points + prototypes so the projection is shared.
    basis = np.vstack([pts, all_vecs])
    proj = pca2(basis)
    n = len(pts)
    pts2 = proj[:n]
    donor2 = proj[n]
    proc2 = proj[n + 1]
    target2 = proj[n + 2]

    payload = {
        "figure": "fig8_real_feature_geometry",
        "metadata": {
            "seed": 1,
            "mask": "M",
            "source": best["source"],
            "target_client": best["cid"],
            "missing_class": best["class"],
            "missing_class_name": best["names"][best["class"]],
            "donor_count": best["donors"],
            "n_test_samples": int(mask.sum()),
            "projection": "PCA fitted on selected test points + prototypes",
            "cosine_donor": float(torch.nn.functional.cosine_similarity(
                torch.tensor(donor), torch.tensor(target_mean), dim=0)),
        },
        "cosine": {
            "donor": float(torch.nn.functional.cosine_similarity(
                torch.tensor(donor), torch.tensor(target_mean), dim=0)),
            "procrustes": float(torch.nn.functional.cosine_similarity(
                torch.tensor(proc), torch.tensor(target_mean), dim=0)),
            "gain": float(best["gain"]),
        },
        "points": {"x": pts2[:, 0].tolist(), "y": pts2[:, 1].tolist()},
        "prototypes": {
            "donor": [float(donor2[0]), float(donor2[1])],
            "procrustes": [float(proc2[0]), float(proc2[1])],
            "test_centroid_analysis_only": [float(target2[0]), float(target2[1])],
        },
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(json.dumps({k: payload[k] for k in ("metadata", "cosine", "prototypes")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
