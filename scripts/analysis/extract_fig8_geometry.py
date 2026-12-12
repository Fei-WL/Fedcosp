"""Extract real-feature geometry for journal Fig. 8 on a single GPU.

Selects a target client / missing class with >=2 donors from HUST or SDUST,
projects target test features and donor/transported prototypes to 2D via PCA,
and writes one JSON file for plotting.
"""
import argparse
import json
import os
import re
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
from v2.pipeline import build_experiment, load_state, state_bytes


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
        shared_bytes = state_bytes(st["shared"])
        private_bytes = state_bytes(st["private"])
        data[cid] = dict(ftr=ftr, ytr=ytr, fva=fva, yva=yva, fte=fte, yte=yte,
                         names=names, seen=seen, K=K, mu=mu.to(device), var=var.to(device),
                         shared_state_bytes=shared_bytes,
                         full_state_bytes=shared_bytes + private_bytes)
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
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--mask", default=None)
    args = ap.parse_args()
    m = re.search(r"_(M|M_dev|M3)_s(\d+)$", os.path.basename(os.path.normpath(args.run_dir)))
    seed = args.seed if args.seed is not None else (int(m.group(2)) if m else None)
    mask_name = args.mask if args.mask is not None else (m.group(1) if m else None)
    if seed is None or mask_name is None:
        raise SystemExit("cannot infer seed/mask; pass --seed and --mask")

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
            source = s2.source_of(cid)
            if source not in ("HUST", "SDUST"):
                continue
            shared_counts = [int(x.shape[0]) for x in ep["donor_shared"]]
            candidates.append({
                "cid": cid, "class": int(c), "source": source,
                "donors": len(ep["donor_shared"]),
                "shared_mean": float(np.mean(shared_counts)),
                "donor": ep["mean_donor"],
                "proc": s2.transport_proto("procrustes", None, ep),
                "ep": ep, "names": d["names"],
            })
    if not candidates:
        raise SystemExit("no candidate found")
    # Test-independent deterministic rule: maximum donor coverage, then
    # maximum shared-anchor coverage; ties are broken deterministically.
    best = max(candidates, key=lambda x: (x["donors"], x["shared_mean"],
                                          -int(x["cid"].replace("Client", "")),
                                          -x["class"]))
    d = data[best["cid"]]
    y = d["yte"].to(device)
    f = d["fte"].to(device)
    mask = (y == best["class"])
    if int(mask.sum()) < 5:
        raise SystemExit("selected class has too few test samples")
    target_mean = f[mask].mean(0)

    # Work on the unit sphere: prototypes are unit-normalized, while raw test
    # embeddings are not.  Mixing their norms would dominate Euclidean PCA.
    pts = f[mask][: args.max_points].detach().cpu().numpy().astype(np.float64)
    pts = pts / np.maximum(np.linalg.norm(pts, axis=1, keepdims=True), 1e-12)
    donor = best["donor"].detach().cpu().numpy().astype(np.float64)
    proc = best["proc"].detach().cpu().numpy().astype(np.float64)
    donor = donor / max(float(np.linalg.norm(donor)), 1e-12)
    proc = proc / max(float(np.linalg.norm(proc)), 1e-12)
    target_mean = target_mean.detach().cpu().numpy().astype(np.float64)
    target_mean = target_mean / max(float(np.linalg.norm(target_mean)), 1e-12)

    # 2-D basis spanned by the two alignment directions relative to the target
    # centroid.  This preserves 2-D distances to the centroid (unlike PCA on a
    # tightly clustered class, whose PCs mostly capture within-class noise).
    u1 = donor - target_mean
    u1 = u1 / max(float(np.linalg.norm(u1)), 1e-12)
    v2 = proc - target_mean
    u2 = v2 - float(np.dot(v2, u1)) * u1
    u2 = u2 / max(float(np.linalg.norm(u2)), 1e-12)
    basis_2d = np.stack([u1, u2], axis=1)
    pts2 = (pts - target_mean) @ basis_2d
    vecs2 = (np.stack([donor, proc, target_mean], 0) - target_mean) @ basis_2d
    donor2, proc2, target2 = vecs2[0], vecs2[1], vecs2[2]
    cos_d = float(torch.nn.functional.cosine_similarity(
        torch.tensor(donor), torch.tensor(target_mean), dim=0))
    cos_p = float(torch.nn.functional.cosine_similarity(
        torch.tensor(proc), torch.tensor(target_mean), dim=0))

    payload = {
        "figure": "fig8_real_feature_geometry",
        "metadata": {
            "seed": int(seed),
            "mask": str(mask_name),
            "source": best["source"],
            "target_client": best["cid"],
            "missing_class": best["class"],
            "missing_class_name": best["names"][best["class"]],
            "donor_count": best["donors"],
            "n_test_samples_total": int(mask.sum()),
            "n_points_plotted": int(len(pts)),
            "projection": "2-D alignment subspace spanned by donor-target and orthogonalized Procrustes-target directions",
            "selection": "max donors, then max shared anchors; no TEST-performance selection",
        },
        "cosine": {
            "donor": cos_d,
            "procrustes": cos_p,
            "gain": cos_p - cos_d,
        },
        "distances": {
            "donor": float(np.linalg.norm(donor - target_mean)),
            "procrustes": float(np.linalg.norm(proc - target_mean)),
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
