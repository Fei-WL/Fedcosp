"""P0：用实测的 ‖z_p‖ 分布校准残差预算 ρ（FEDCOSP_HYPERPARAMETER_PLAN.md §1.3）。

用法（在 A6000 上、已有一次短跑的产物之后）::

    python scripts/analysis/calibrate_residual_budget.py \
        --config configs/fedcosp/rotatebearing_fedcosp_setting2_proposed.json \
        --checkpoint outputs/p0_pilot/best.pt --percentile 90

做法：按配置装配出各客户端的模型（不训练）→ 载入 checkpoint 里的共享/私有状态 →
在各自 TRAIN 上无梯度遍历，收集样本级 ‖z_p‖ → 报每客户端与全局的分位数。

输出里给一个建议 ρ = 全局 P90（取整到 0.1）。若 ρ 明显大于当前配置值，说明残差项此前
完全不约束（门槛实测就是这种情况）。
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


def percentile(values, q):
    if not values:
        return float("nan")
    tensor = torch.tensor(sorted(values), dtype=torch.float64)
    return float(torch.quantile(tensor, q / 100.0).item())


def main():
    parser = argparse.ArgumentParser(description="用实测 ‖z_p‖ 校准残差预算 ρ")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--root", default=None)
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--setting", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--percentile", type=float, default=90.0)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    cfg = load_config(args.config)
    server, meta = build_fedcosp_experiment(cfg, root=args.root, base_dir=args.base_dir,
                                            setting=args.setting, device_spec=args.device)
    payload = torch.load(args.checkpoint, map_location="cpu")
    if payload.get("shared_state") is not None:
        for client in server.clients.values():
            load_shared_state(client.model, payload["shared_state"])
    for client_id, state in (payload.get("private_states") or {}).items():
        load_private_state(server.clients[client_id].model, state)
    print("载入 checkpoint：round=%s，%d 个客户端的私有状态"
          % (payload.get("round"), len(payload.get("private_states") or {})))

    all_norms = []
    print("%-10s %7s %9s %9s %9s" % ("client", "samples", "P50", "P90", "P99"))
    for client_id in sorted(server.clients):
        client = server.clients[client_id]
        client.model.eval()
        norms = []
        with torch.no_grad():
            for batch in client.loaders["train"]:
                x, _local_y, _semantic_y, padding_mask = batch
                x = x.to(client.device, non_blocking=True)
                mask = padding_mask.to(client.device, non_blocking=True)
                _shared, private = client.model.embed(x, mask)
                norms.extend(private.norm(dim=1).cpu().tolist())
        all_norms.extend(norms)
        print("%-10s %7d %9.3f %9.3f %9.3f"
              % (client_id, len(norms), percentile(norms, 50), percentile(norms, 90),
                 percentile(norms, 99)))

    suggested = percentile(all_norms, args.percentile)
    print("")
    print("全局 %d%% 分位 = %.3f  -> 建议 residual_budget = %.1f"
          % (int(args.percentile), suggested, round(suggested, 1)))
    print("全局中位数 = %.3f  最大 = %.3f  样本数 = %d"
          % (percentile(all_norms, 50), max(all_norms) if all_norms else float("nan"),
             len(all_norms)))
    current = cfg.get("fedcosp", {}).get("residual_budget")
    print("当前配置 residual_budget = %s" % current)
    if isinstance(current, (int, float)) and float(current) > suggested * 2:
        print("提示：当前 ρ 远大于实测尺度，残差项在此前几乎不起约束作用。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
