"""集中式训练（上限基线）：模拟"数据可以集中"时的性能上界。

两种模式：
  * ``group``：按标签组（同 taxonomy 的客户端集合）分别合并 TRAIN 数据，训练一个组内集中模型，
    在该组每个客户端自己的 TEST 上评测。含义 = "同一工厂内部数据可汇总"的上界。
  * ``all``：跨所有组共享一个特征提取器，每组保留自己的分类头，全部 TRAIN 数据联合训练。
    含义 = "跨厂数据也可汇总、但标签体系仍各自独立"的上界（比 group 更强）。

与联邦基线保持同一模型结构（SmallCNN1D + FedCoSPNet 的 shared/private 两段）与同一优化器超参，
只去掉联邦约束，因此可以作为"上限"参照。

用法：
  python -m scripts.v2.centralized_upper --config configs/v2/setting1_local.json --mode group
  python -m scripts.v2.centralized_upper --config configs/v2/setting1_local.json --mode all
"""

import argparse
import copy
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data_provider.federated_data import build_client_loaders, load_config  # noqa: E402
from federated.metrics import multiclass_metrics  # noqa: E402
from v2.backbones import build_backbone  # noqa: E402
from v2.model import FedCoSPNet  # noqa: E402


SPLIT_KEY = {"TRAIN": "train", "VAL": "val", "TEST": "test"}


def group_clients(loaders):
    """按 class_names 签名把客户端分组（与 v2.pipeline 一致）。"""
    groups = {}
    for client_id in sorted(loaders):
        names = tuple(loaders[client_id]["train"].dataset.class_names)
        gid = hashlib.sha1("|".join(names).encode("utf-8")).hexdigest()[:8]
        groups.setdefault(gid, []).append(client_id)
    return groups


def concat_split(loaders, clients, split):
    xs, ys = [], []
    for client_id in clients:
        ds = loaders[client_id][SPLIT_KEY[split]].dataset
        xs.append(np.asarray(ds.inputs, dtype=np.float32))
        ys.append(np.asarray(ds.labels, dtype=np.int64))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def build_model(cfg, num_classes, seq_len, num_features, device):
    model_cfg = cfg.get("model", {})
    params = dict(model_cfg.get("params", {}))
    out_dim = int(params.get("backbone_out_dim", 128))
    backbone = build_backbone(model_cfg.get("backbone", "smallcnn"),
                              width=int(params.get("width", 24)), out_dim=out_dim,
                              dropout=float(params.get("backbone_dropout", 0.0)))
    with torch.no_grad():
        backbone_dim = int(backbone(torch.zeros(2, seq_len, num_features)).shape[1])
    shared_dim = int(params.get("shared_dim", 128))
    private_dim = int(params.get("private_dim", shared_dim))
    model = FedCoSPNet(backbone, backbone_dim, fine_classes=num_classes,
                       shared_dim=shared_dim, private_dim=private_dim,
                       dropout=float(params.get("dropout", 0.0)))
    return model.to(device)


class AllGroupsModel(nn.Module):
    """共享特征提取器 + 每个组一个 fine head（跨组集中训练用）。"""

    def __init__(self, cfg, group_sizes, seq_len, num_features, device):
        super().__init__()
        model_cfg = cfg.get("model", {})
        params = dict(model_cfg.get("params", {}))
        out_dim = int(params.get("backbone_out_dim", 128))
        backbone = build_backbone(model_cfg.get("backbone", "smallcnn"),
                                  width=int(params.get("width", 24)), out_dim=out_dim,
                                  dropout=float(params.get("backbone_dropout", 0.0)))
        with torch.no_grad():
            backbone_dim = int(backbone(torch.zeros(2, seq_len, num_features)).shape[1])
        self.shared_dim = int(params.get("shared_dim", 128))
        self.private_dim = int(params.get("private_dim", self.shared_dim))
        self.backbone = backbone
        self.shared_projection = nn.Linear(backbone_dim, self.shared_dim)
        self.private_adapter = nn.Linear(backbone_dim, self.private_dim)
        self.heads = nn.ModuleDict()
        dim = self.shared_dim + self.private_dim
        for gid, k in group_sizes.items():
            self.heads[gid] = nn.Linear(dim, k)
        self.to(device)

    def features(self, x):
        h = self.backbone(x)
        shared = torch.relu(self.shared_projection(h))
        private = torch.relu(self.private_adapter(h))
        return torch.cat([shared, private], dim=1)

    def logits(self, feats, gid):
        return self.heads[gid](feats)


def macro_f1_from_probs(labels, probs, num_classes):
    pred = probs.argmax(axis=1)
    f1s = []
    for c in range(num_classes):
        tp = int(((pred == c) & (labels == c)).sum())
        fp = int(((pred == c) & (labels != c)).sum())
        fn = int(((pred != c) & (labels == c)).sum())
        if tp + fp + fn == 0:
            continue
        f1s.append(2.0 * tp / (2.0 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else float("nan")


def evaluate(model, loaders, clients, split, group_of, device, batch_size=512):
    """逐客户端评测，返回 {client: {"macro_f1":..., "per_class_f1":[...]}}。"""
    model.eval()
    out = {}
    with torch.no_grad():
        for client_id in clients:
            ds = loaders[client_id][SPLIT_KEY[split]].dataset
            x = torch.from_numpy(np.asarray(ds.inputs, dtype=np.float32)).to(device)
            y = np.asarray(ds.labels, dtype=np.int64)
            feats = model.features(x) if hasattr(model, "features") else None
            if feats is not None:
                logits = model.logits(feats, group_of[client_id])
            else:
                logits = model(x)["fine_logits"]
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            num_classes = logits.shape[1]
            names = ["c%d" % i for i in range(num_classes)]
            metrics = multiclass_metrics(y, probs, class_names=names)
            metrics["macro_f1"] = macro_f1_from_probs(y, probs, num_classes)
            out[client_id] = metrics
    return out


def main():
    parser = argparse.ArgumentParser(description="集中式上限基线（group / all）")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--mode", type=str, default="group", choices=["group", "all"])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--base-dir", type=str, default=None)
    parser.add_argument("--setting", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if args.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    loaders = build_client_loaders(cfg, base_dir=args.base_dir, setting=args.setting)
    groups = group_clients(loaders)
    first = loaders[sorted(loaders)[0]]["train"].dataset
    seq_len, num_features = first.sequence_length, first.num_features
    group_of = {}
    for gid, clients in groups.items():
        for client_id in clients:
            group_of[client_id] = gid

    out_dir = args.out or os.path.join(cfg.get("output_dir", "outputs/v2"), "upper_%s" % args.mode)
    os.makedirs(out_dir, exist_ok=True)
    log_lines = []

    def log(message):
        print(message, flush=True)
        log_lines.append(str(message))

    log("模式=%s  客户端=%d  组=%d  设备=%s  轮数=%d"
        % (args.mode, len(loaders), len(groups), device, args.epochs))
    for gid, clients in sorted(groups.items()):
        log("  组 %s: %s" % (gid, clients))

    summary = {"mode": args.mode, "epochs": args.epochs, "seed": args.seed,
               "groups": {}, "test_per_client": {}, "history": []}

    if args.mode == "group":
        models = {}
        for gid, clients in sorted(groups.items()):
            num_classes = len(loaders[clients[0]]["train"].dataset.class_names)
            x_tr, y_tr = concat_split(loaders, clients, "TRAIN")
            x_va, y_va = concat_split(loaders, clients, "VAL")
            model = build_model(cfg, num_classes, seq_len, num_features, device)
            optim = torch.optim.Adam(model.parameters(), lr=args.lr)
            x_va_t = torch.from_numpy(x_va).to(device)
            best_f1, best_state, wait = -1.0, None, 0
            for epoch in range(args.epochs):
                model.train()
                perm = np.random.permutation(len(x_tr))
                for start in range(0, len(perm), args.batch_size):
                    idx = perm[start:start + args.batch_size]
                    xb = torch.from_numpy(x_tr[idx]).to(device)
                    yb = torch.from_numpy(y_tr[idx]).to(device)
                    out = model(xb)
                    loss = nn.functional.cross_entropy(out["fine_logits"], yb)
                    optim.zero_grad()
                    loss.backward()
                    optim.step()
                model.eval()
                with torch.no_grad():
                    probs = torch.softmax(model(x_va_t)["fine_logits"], dim=1).cpu().numpy()
                f1 = macro_f1_from_probs(y_va, probs, num_classes)
                if f1 > best_f1:
                    best_f1, best_state, wait = f1, copy.deepcopy(model.state_dict()), 0
                else:
                    wait += 1
                if epoch % 5 == 0 or epoch == args.epochs - 1:
                    log("  [%s] epoch %3d val_macro_f1=%.4f (best=%.4f)"
                        % (gid, epoch, f1, best_f1))
                if wait >= args.patience:
                    log("  [%s] 早停于 epoch %d（best=%.4f）" % (gid, epoch, best_f1))
                    break
            model.load_state_dict(best_state)
            models[gid] = model
            test = evaluate(model, loaders, clients, "TEST", group_of, device)
            summary["groups"][gid] = {"clients": clients,
                                      "val_macro_f1": float(best_f1),
                                      "num_train": int(len(x_tr)),
                                      "test": dict((c, float(test[c]["macro_f1"])) for c in clients)}
            for c in clients:
                summary["test_per_client"][c] = float(test[c]["macro_f1"])
    else:
        group_sizes = dict((gid, len(loaders[clients[0]]["train"].dataset.class_names))
                           for gid, clients in groups.items())
        model = AllGroupsModel(cfg, group_sizes, seq_len, num_features, device)
        data = {}
        for gid, clients in groups.items():
            x_tr, y_tr = concat_split(loaders, clients, "TRAIN")
            x_va, y_va = concat_split(loaders, clients, "VAL")
            data[gid] = (x_tr, y_tr, x_va, y_va)
        optim = torch.optim.Adam(model.parameters(), lr=args.lr)
        best_f1, best_state, wait = -1.0, None, 0
        for epoch in range(args.epochs):
            model.train()
            orders = dict((gid, np.random.permutation(len(v[1]))) for gid, v in data.items())
            for gid, (x_tr, y_tr, _xv, _yv) in data.items():
                perm = orders[gid]
                for start in range(0, len(perm), args.batch_size):
                    idx = perm[start:start + args.batch_size]
                    xb = torch.from_numpy(x_tr[idx]).to(device)
                    yb = torch.from_numpy(y_tr[idx]).to(device)
                    feats = model.features(xb)
                    loss = nn.functional.cross_entropy(model.logits(feats, gid), yb)
                    optim.zero_grad()
                    loss.backward()
                    optim.step()
            model.eval()
            f1s = []
            with torch.no_grad():
                for gid, (_x, _y, x_va, y_va) in data.items():
                    probs = torch.softmax(
                        model.logits(model.features(torch.from_numpy(x_va).to(device)), gid),
                        dim=1).cpu().numpy()
                    f1s.append(macro_f1_from_probs(y_va, probs, group_sizes[gid]))
            f1 = float(np.mean(f1s))
            if f1 > best_f1:
                best_f1, best_state, wait = f1, copy.deepcopy(model.state_dict()), 0
            else:
                wait += 1
            if epoch % 5 == 0 or epoch == args.epochs - 1:
                log("  [all] epoch %3d val_group_mean_macro_f1=%.4f (best=%.4f)"
                    % (epoch, f1, best_f1))
            if wait >= args.patience:
                log("  [all] 早停于 epoch %d（best=%.4f）" % (epoch, best_f1))
                break
        model.load_state_dict(best_state)
        test = evaluate(model, loaders, sorted(loaders), "TEST", group_of, device)
        summary["val_group_mean_macro_f1"] = float(best_f1)
        for client_id in sorted(loaders):
            summary["test_per_client"][client_id] = float(test[client_id]["macro_f1"])

    values = list(summary["test_per_client"].values())
    summary["test_client_mean"] = float(np.mean(values))
    summary["test_client_worst"] = float(np.min(values))
    summary["seconds"] = None
    log("TEST 客户端均值 macro-F1=%.4f  最差=%.4f" % (summary["test_client_mean"],
                                                summary["test_client_worst"]))
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "run.log"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(log_lines) + "\n")
    log("产物：%s" % out_dir)


if __name__ == "__main__":
    main()
