"""诊断：共享空间 z^s 到底能不能区分 fine 类？

原型库的 slot 统计量只从 $z^s$ 计算（隐私要求：$z^p$ 不上行）。若 $z^s$ 里各 fine 类的均值
几乎同向，那么无论 $M$ 与 $\\tau_p$ 取多少，多原型都会在第一次统计更新时坍缩——这解释了
S 阶段"坍塌守卫拒绝了 36/39 次更新"的现象。

本脚本对比三种空间里 fine 类均值的两两余弦：
  z^s（共享，只受 coarse 监督）、z^p（私有残差）、[z^s, z^p]（fine head 实际输入）。

用法::

    python scripts/analysis/diagnose_shared_space.py --checkpoint outputs/sweep/base/best.pt
"""

import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data_provider.federated_data import load_config  # noqa: E402
from exp.exp_fedcosp import build_fedcosp_experiment  # noqa: E402
from federated.state_partition import load_private_state, load_shared_state  # noqa: E402


def pairwise_cosine_offdiag(means):
    """返回类均值两两余弦的（最小, 中位, 最大）。"""
    unit = torch.nn.functional.normalize(means.to(torch.float64), dim=1)
    matrix = unit @ unit.t()
    mask = ~torch.eye(matrix.shape[0], dtype=torch.bool)
    values = matrix[mask]
    if values.numel() == 0:
        return (float("nan"),) * 3
    ordered = values.sort().values
    return (float(ordered[0]), float(ordered[len(ordered) // 2]), float(ordered[-1]))


def main():
    parser = argparse.ArgumentParser(description="共享空间 fine 类可分性诊断")
    parser.add_argument("--config", default=os.path.join(
        ROOT, "configs", "fedcosp", "rotatebearing_fedcosp_setting2.json"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--root", default=None, help="数据集根目录（默认用配置里的）")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    cfg = load_config(args.config)
    server, _meta = build_fedcosp_experiment(cfg, root=args.root, device_spec=args.device,
                                             setting=cfg["dataset"]["setting"])
    payload = torch.load(args.checkpoint, map_location="cpu")
    if payload.get("shared_state"):
        for client in server.clients.values():
            load_shared_state(client.model, payload["shared_state"])
    for client_id, state in (payload.get("private_states") or {}).items():
        load_private_state(server.clients[client_id].model, state)

    print("%-8s %4s %-26s %-26s %-26s" % ("client", "K", "z_s 类均值余弦(min/med/max)",
                                          "z_p 类均值余弦", "[z_s,z_p] 类均值余弦"))
    print("-" * 100)
    summary = {"shared": [], "private": [], "joint": []}
    for client_id in sorted(server.clients,
                            key=lambda key: int("".join(ch for ch in key if ch.isdigit()) or 0)):
        client = server.clients[client_id]
        client.model.eval()
        num_classes = client.projection.num_classes
        sums = {"shared": None, "private": None, "joint": None}
        counts = torch.zeros(num_classes, dtype=torch.float64)
        with torch.no_grad():
            for batch in client.loaders["train"]:
                x, local_y, _semantic_y, padding_mask = batch
                x = x.to(client.device, non_blocking=True)
                mask = padding_mask.to(client.device, non_blocking=True)
                shared, private = client.model.embed(x, mask)
                joint = torch.cat([shared, private], dim=1)
                labels = local_y.reshape(-1).long()
                for key, tensor in (("shared", shared), ("private", private), ("joint", joint)):
                    tensor = tensor.to(torch.float64)
                    if sums[key] is None:
                        sums[key] = torch.zeros(num_classes, tensor.shape[1],
                                                dtype=torch.float64, device=tensor.device)
                    sums[key].index_add_(0, labels.to(tensor.device), tensor)
                counts.index_add_(0, labels, torch.ones(labels.numel(), dtype=torch.float64)
                                  .to(counts.device))
        present = [index for index in range(num_classes) if float(counts[index]) > 0]
        report = {}
        for key in ("shared", "private", "joint"):
            means = torch.stack([sums[key][index] / counts[index] for index in present])
            report[key] = pairwise_cosine_offdiag(means)
            summary[key].append(report[key])
        print("%-8s %4d %-26s %-26s %-26s"
              % (client_id, num_classes,
                 "%.3f / %.3f / %.3f" % report["shared"],
                 "%.3f / %.3f / %.3f" % report["private"],
                 "%.3f / %.3f / %.3f" % report["joint"]))

    print("")
    for key, label in (("shared", "z_s（共享）"), ("private", "z_p（私有）"),
                       ("joint", "[z_s,z_p]（fine head 输入）")):
        maxes = [item[2] for item in summary[key]]
        means = [item[1] for item in summary[key]]
        print("%-24s 类均值最大两两余弦：客户端均值 %.4f  最差客户端 %.4f"
              % (label, sum(maxes) / len(maxes), max(maxes)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
