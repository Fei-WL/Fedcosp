"""用 best.pt 复评：逐客户端 TEST 精度 + 逐类 F1 + seen/unseen 拆分。

用于信息缺失协议（B/A）的上下限对比：
  * B 变体：desc.json 里有 seen_class_ids，测试集包含未见类 → 同时报 seen / unseen / all。
  * 全标签 checkpoint 也可以套 B 的 seen 划分来对比（--setting 传 Setting1_B，--run-dir 传全标签 run）。

用法：
  python -m scripts.analysis.eval_best_checkpoint \
      --config configs/v2/setting1_local.json --setting Setting1_B \
      --run-dir outputs/v2/setting1/bounds/B_lower --out outputs/v2/setting1/bounds/B_lower_eval.json
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data_provider.federated_data import build_client_loaders, load_config  # noqa: E402
from data_provider.federated_dataset import load_client_desc  # noqa: E402
from v2.pipeline import build_experiment, load_state, resolve_device  # noqa: E402


def per_class_f1(y_true, probs, num_classes):
    pred = probs.argmax(axis=1)
    f1, support = [], []
    for c in range(num_classes):
        tp = int(((pred == c) & (y_true == c)).sum())
        fp = int(((pred == c) & (y_true != c)).sum())
        fn = int((y_true == c).sum() - tp)
        denom = 2 * tp + fp + fn
        f1.append(float(2 * tp / denom) if denom else float("nan"))
        support.append(int((y_true == c).sum()))
    return f1, support


def evaluate_client(model, dataset, device, batch=512):
    x = np.asarray(dataset.inputs, dtype=np.float32)
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(x), batch):
            xb = torch.from_numpy(x[start:start + batch]).to(device)
            logits = model(xb)["fine_logits"]
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def macro(values):
    vals = [v for v in values if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def main():
    parser = argparse.ArgumentParser(description="best.pt 复评（逐类 + seen/unseen）")
    parser.add_argument("--config", required=True)
    parser.add_argument("--setting", default=None)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--splits", nargs="+", default=["TEST"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(args.device)
    loaders, client_models, device, _shared_dim = build_experiment(
        cfg, setting=args.setting, device_spec=args.device)
    ckpt = torch.load(os.path.join(args.run_dir, "best.pt"), map_location="cpu",
                      weights_only=False)
    ckpt_clients = ckpt["clients"]
    setting_dir = None
    result = {"run_dir": args.run_dir, "setting": args.setting,
              "best_round": ckpt.get("round"), "per_client": {}, "splits": {}}

    for client_id in sorted(loaders):
        model = client_models[client_id].to(device)
        state = ckpt_clients[client_id]
        load_state(model, state["shared"])
        load_state(model, state["private"])
        client_result = {}
        for split in args.splits:
            dataset = loaders[client_id][split.lower()].dataset
            client_dir = os.path.dirname(dataset.inputs_path)
            desc = load_client_desc(client_dir)
            seen = desc.get("seen_class_ids")
            probs = evaluate_client(model, dataset, device)
            y = np.asarray(dataset.labels, dtype=np.int64)
            f1, support = per_class_f1(y, probs, probs.shape[1])
            if seen is None:
                seen = list(range(probs.shape[1]))
            seen_idx = [c for c in seen if support[c] > 0]
            unseen_idx = [c for c in range(probs.shape[1]) if c not in seen and support[c] > 0]
            client_result[split] = {
                "macro_f1_all": macro(f1),
                "macro_f1_seen": macro([f1[c] for c in seen_idx]),
                "macro_f1_unseen": macro([f1[c] for c in unseen_idx]) if unseen_idx else None,
                "per_class_f1": [round(v, 4) if not np.isnan(v) else None for v in f1],
                "support": support,
                "seen_class_ids": seen,
                "n_unseen_classes": len(unseen_idx),
            }
        result["per_client"][client_id] = client_result

    for split in args.splits:
        rows = [result["per_client"][c][split] for c in result["per_client"]]
        result["splits"][split] = {
            "client_mean_macro_f1_all": float(np.mean([r["macro_f1_all"] for r in rows])),
            "client_mean_macro_f1_seen": float(np.mean([r["macro_f1_seen"] for r in rows])),
            "client_mean_macro_f1_unseen": (float(np.mean([r["macro_f1_unseen"] for r in rows
                                                           if r["macro_f1_unseen"] is not None]))
                                            if any(r["macro_f1_unseen"] is not None for r in rows)
                                            else None),
        }
        print("[%s] all=%.4f seen=%.4f unseen=%s"
              % (split, result["splits"][split]["client_mean_macro_f1_all"],
                 result["splits"][split]["client_mean_macro_f1_seen"],
                 None if result["splits"][split]["client_mean_macro_f1_unseen"] is None
                 else "%.4f" % result["splits"][split]["client_mean_macro_f1_unseen"]))
        for client_id in sorted(result["per_client"]):
            r = result["per_client"][client_id][split]
            print("  %-10s all=%.4f seen=%.4f unseen=%s"
                  % (client_id, r["macro_f1_all"], r["macro_f1_seen"],
                     "n/a" if r["macro_f1_unseen"] is None else "%.4f" % r["macro_f1_unseen"]))

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
