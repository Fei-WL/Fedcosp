"""Measure communication / computation cost for journal Fig. 9.

Runs on one GPU (e.g. 4090 cuda:0).  No training; only prototype statistics,
SVD timing, inference matching timing, and one-round time parsed from run.log.
"""
import argparse
import json
import os
import re
import statistics
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from data_provider.federated_data import load_config
from scripts.analysis import head_finetune as hf
from scripts.analysis import stage2_transport as s2
from scripts.analysis.backbone_eval import restore_backbone
from scripts.analysis.extract_fig8_geometry import load_data


def timed_svd(x, y, alpha=1.0, repeats=20):
    times = []
    eye = torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
    with torch.cuda.device(x.device):
        for _ in range(3):
            torch.linalg.svd(x.t() @ y + alpha * eye, full_matrices=False)
        torch.cuda.synchronize()
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        try:
            cov = x.t() @ y + alpha * eye
            torch.linalg.svd(cov, full_matrices=False)
        finally:
            end.record()
            torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return times


def parse_round_time(run_dir):
    path = os.path.join(REPO, run_dir, "run.log")
    if not os.path.isfile(path):
        return None, None
    vals = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = re.search(r"\[r\s*\d+\].*?(\d+\.\d+)s", line)
            if m:
                vals.append(float(m.group(1)))
    if not vals:
        return None, None
    return float(statistics.mean(vals)), vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--setting", default="Setting1_M_clean")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fl-round-seconds", type=float, default=None,
                    help="fallback one-round time when run.log is unavailable")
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

    # Communication: only locally SEEN class prototypes are uploaded.
    comm = {}
    upload_total = 0
    download_total = 0
    shared_model_total_bytes = 0
    full_model_total_bytes = 0
    dim = int(data[sorted(data)[0]]["mu"].shape[1])
    for cid in sorted(data):
        d = data[cid]
        seen_n = len(d["seen"])
        upload_b = int(seen_n * dim * 4)
        download_b = int((d["K"] - seen_n) * dim * 4)
        comm[cid] = {
            "seen_classes": seen_n,
            "total_classes": int(d["K"]),
            "upload_bytes": upload_b,
            "download_bytes": download_b,
            "source": s2.source_of(cid),
            "shared_model_bytes": int(d["shared_state_bytes"]),
            "full_model_bytes": int(d["full_state_bytes"]),
        }
        upload_total += upload_b
        download_total += download_b
        shared_model_total_bytes += int(d["shared_state_bytes"])
        full_model_total_bytes += int(d["full_state_bytes"])

    # SVD and transport timing over all actual missing-class donor pairs.
    episodes = []
    for cid in sorted(data):
        d = data[cid]
        unseen = [c for c in range(d["K"]) if c not in set(d["seen"])]
        for c in unseen:
            ep = s2.make_episode_missing(cid, c, data, parents, 0)
            if ep is not None:
                episodes.append((cid, c, ep))

    # Kernel timing (diagnostic) and end-to-end closed-form transport timing.
    svd_times = []
    svd_pairs = 0
    transport_episode_ms = []
    per_episode = []
    for cid, c, ep in episodes:
        n_pairs = 0
        for x, y in zip(ep["donor_shared"], ep["target_shared"]):
            if x.shape[0] < 2:
                continue
            svd_times.extend(timed_svd(x, y, repeats=10))
            n_pairs += 1
        # Warm up then measure the complete transport: centering, SVD, R,
        # prototype transform, multi-donor aggregation, normalization.
        for _ in range(3):
            s2._procrustes_transport(ep)
        times = []
        for _ in range(20):
            torch.cuda.synchronize()
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            s2._procrustes_transport(ep)
            b.record()
            torch.cuda.synchronize()
            times.append(a.elapsed_time(b))
        ms = float(np.mean(times))
        transport_episode_ms.append(ms)
        per_episode.append({"client": cid, "class": int(c),
                            "pairs": n_pairs, "transport_ms": ms})
        svd_pairs += n_pairs
    total_transport_ms = float(np.sum(transport_episode_ms))

    # Inference prototype matching: one feature batch against K prototypes.
    d_model = data[sorted(data)[0]]["mu"].shape[1]
    K = max(data[c]["K"] for c in data)
    feat = torch.randn(64, d_model, device=device)
    protos = torch.nn.functional.normalize(
        torch.randn(K, d_model, device=device), dim=1)
    with torch.cuda.device(device):
        for _ in range(5):
            torch.nn.functional.normalize(feat, dim=1) @ protos.t()
        torch.cuda.synchronize()
    times = []
    for _ in range(100):
        torch.cuda.synchronize()
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        torch.nn.functional.normalize(feat, dim=1) @ protos.t()
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b))
    infer_batch_ms = float(np.mean(times))

    fl_round_mean, fl_round_values = parse_round_time(args.run_dir)
    if fl_round_mean is None and args.fl_round_seconds is not None:
        fl_round_mean = float(args.fl_round_seconds)
        fl_round_values = [fl_round_mean]
    payload = {
        "figure": "fig9_cost",
        "metadata": {
            "seed": int(seed),
            "mask": str(mask_name),
            "device": str(device),
            "device_name": (torch.cuda.get_device_name(device)
                            if device.type == "cuda" else str(device)),
            "prototype_dim": int(d_model),
            "model_state_bytes_source": "checkpoint shared/private tensor states",
            "num_clients": len(data),
            "num_missing_episodes": len(episodes),
            "num_donor_pairs": svd_pairs,
        },
        "communication": {
            "upload_bytes_per_client": upload_total / max(1, len(data)),
            "upload_bytes_by_client": {k: v["upload_bytes"] for k, v in comm.items()},
            "download_bytes_by_client": {k: v["download_bytes"] for k, v in comm.items()},
            "seen_classes_by_client": {k: v["seen_classes"] for k, v in comm.items()},
            "total_classes_by_client": {k: v["total_classes"] for k, v in comm.items()},
            "upload_total_bytes": upload_total,
            "download_total_bytes": download_total,
            "per_class_bytes": int(dim * 4),
            "shared_model_bytes_per_client":
                shared_model_total_bytes / max(1, len(data)),
            "shared_model_bytes_by_id":
                {k: v["shared_model_bytes"] for k, v in comm.items()},
            "shared_model_total_bytes": shared_model_total_bytes,
            "full_model_bytes_per_client":
                full_model_total_bytes / max(1, len(data)),
            "full_model_bytes_by_id":
                {k: v["full_model_bytes"] for k, v in comm.items()},
            "full_model_total_bytes": full_model_total_bytes,
            "prototype_over_shared_model_ratio":
                upload_total / max(1, shared_model_total_bytes),
            "prototype_over_full_model_ratio":
                upload_total / max(1, full_model_total_bytes),
        },
        "server": {
            "svd_ms_mean": float(np.mean(svd_times)),
            "svd_ms_p95": float(np.percentile(svd_times, 95)),
            "svd_repeats": 10,
            "transport_ms_mean": float(np.mean(transport_episode_ms)),
            "transport_ms_p95": float(np.percentile(transport_episode_ms, 95)),
            "transport_total_ms": total_transport_ms,
            "transport_episodes": len(transport_episode_ms),
            "pairs_per_episode": per_episode,
        },
        "inference": {
            "prototype_matching_ms_per_batch64": infer_batch_ms,
            "prototype_matching_us_per_sample": infer_batch_ms * 1000.0 / 64.0,
        },
        "fl_round": {
            "seconds_mean": fl_round_mean,
            "rounds_parsed": len(fl_round_values) if fl_round_values else 0,
            "source": "run.log" if fl_round_values and args.fl_round_seconds is None
                      else "explicit one-round measurement",
        },
        "relative": {
            "server_transport_over_one_fl_round":
                None if fl_round_mean is None else (total_transport_ms / 1000.0) / fl_round_mean,
        },
        "sources": {"run_dir": args.run_dir},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: payload[k] for k in
                      ("communication", "server", "inference", "fl_round", "relative")},
                     ensure_ascii=False, indent=2)[:3000])


if __name__ == "__main__":
    main()
