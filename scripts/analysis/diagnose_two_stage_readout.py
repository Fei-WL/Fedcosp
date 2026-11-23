"""P0.5 离线读出诊断：在 v1 的 checkpoint 上检验"两级中心化"（零训练成本）。

为什么先做这一步
----------------
`docs/FEDCOSP_V2_PLAN_20261123.md` §4.2 推导出：v1 的 M2 坍塌来自**读出量**——它用未中心化的
原始类均值方向 $q^s_{i,c}$ 与原型比对，而 $q^s$ 被"来源公共分量 + 健康轴"支配（实测两两余弦
0.9956），故障类型信息只剩 $10^{-3}$ 量级。修正办法是两级中心化：

    delta_{i,c} = q_{i,c} - q_{i,N}              # 一级：健康锚定，去来源公共分量
    d_{i,c}     = delta_{i,c} - mean_c(delta)    # 二级：去通用故障轴

推导在合成数据上已被机理探针复现（`v2/probe_proto_mechanism.py`），但**必须在真实数据上
验证**：如果真实 $z^s$ 的几何不符合"公共分量 + 健康轴 + 小类型分量"的结构，那么 §4.2 的
推导不成立，后面的重跑就没有意义。

本脚本只做前向、不训练、不改任何现有代码：

1. 复现 BUILD_LOG 的原始类均值余弦（作为"checkpoint 装载正确"的外部校验，应为 ~0.9956）；
2. 三种读出（`raw` / `stage1` / `stage2`）下的故障方向余弦与有效秩；
3. 三种读出下用 $M=4$ 原型库做 3 轮**统计更新**的字典诊断（max_cos / 有效秩 / slot_share /
   占用直方图）——这是"读出修好之后字典还会不会坍塌"的直接证据。

用法（A6000）::

    export PY=~/miniconda3/envs/qwen35/bin/python
    export TMPDIR=$HOME/tmp
    $PY scripts/analysis/diagnose_two_stage_readout.py \
        --checkpoint outputs/confirm/base_fed/best.pt \
        --config configs/fedcosp/rotatebearing_fedcosp_setting2.json \
        --device cuda:0 --out outputs/p0_5_two_stage

产物：``<out>/two_stage_diagnosis.json`` 与 ``<out>/two_stage_diagnosis.log``。
"""

import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data_provider.federated_data import load_config  # noqa: E402
from exp.exp_fedcosp import build_fedcosp_experiment  # noqa: E402
from federated.state_partition import load_private_state, load_shared_state  # noqa: E402
from v2.proto_module import (PrototypeBank, class_means, slot_stats_from_directions,  # noqa: E402
                            two_stage_directions, unit)

READOUTS = ("raw", "stage1", "stage2")


# ----------------------------------------------------------------------------- 基础统计
def pairwise_cosine(rows):
    """:math:`[C, D]` 行向量的两两余弦（min / median / max），不足两行返回 None。"""
    rows = unit(torch.as_tensor(rows, dtype=torch.float64))
    if rows.shape[0] < 2:
        return None
    matrix = rows @ rows.t()
    mask = ~torch.eye(matrix.shape[0], dtype=torch.bool)
    values = matrix[mask].sort().values
    return {"min": float(values[0]), "median": float(values[len(values) // 2]),
            "max": float(values[-1])}


def effective_rank(rows):
    """奇异值归一化后的熵指数：1.0 表示所有方向平行。"""
    rows = unit(torch.as_tensor(rows, dtype=torch.float64))
    if rows.shape[0] < 2:
        return 0.0
    singular = torch.linalg.svdvals(rows)
    probability = singular / singular.sum().clamp_min(1e-12)
    entropy = -(probability * probability.clamp_min(1e-12).log()).sum()
    return float(torch.exp(entropy).item())


def fault_directions(means, class_ids, counts, normal_index, mode):
    """三种读出（与 `v2/probe_proto_mechanism.py` 的口径完全一致）。"""
    means = torch.as_tensor(means, dtype=torch.float32)
    fault_rows = [row for row, cid in enumerate(class_ids) if int(cid) != int(normal_index)]
    if not fault_rows:
        raise ValueError("该客户端没有任何故障类")
    fault_ids = [class_ids[row] for row in fault_rows]
    fault_counts = counts[fault_rows]
    if mode == "raw":
        return unit(means[fault_rows]), fault_ids, fault_counts
    if mode == "stage1":
        delta = means[fault_rows] - means[class_ids.index(int(normal_index))].unsqueeze(0)
        return unit(delta), fault_ids, fault_counts
    if mode == "stage2":
        directions, stage2_ids, stage2_counts, _info = two_stage_directions(
            means, class_ids, counts, normal_index, fault_center=True)
        return directions, stage2_ids, stage2_counts
    raise ValueError("未知读出 %r" % (mode,))


# ------------------------------------------------------------------ 收集客户端类均值
def collect_class_means(clients, device, max_batches=0, log=print):
    """一次无梯度 TRAIN 遍历，返回 ``{client_id: (means [K,D], class_ids, counts, names)}``。"""
    table = {}
    for client_id in sorted(clients):
        client = clients[client_id]
        client.model.eval()
        num_classes = client.projection.num_classes
        shared_dim = client.model.shared_projection.out_features
        # float32 累加：每个客户端只有几十个 batch，均值误差 ~1e-7；显式用 float64 反而
        # 在部分 CUDA 版本的 index_add_ 上不一定支持。报告阶段再按需要转 float64。
        sums = torch.zeros(num_classes, shared_dim, dtype=torch.float32, device=device)
        counts = torch.zeros(num_classes, dtype=torch.float32, device=device)
        with torch.no_grad():
            for step, batch in enumerate(client.loaders["train"]):
                if max_batches and step >= max_batches:
                    break
                x, local_y, _semantic_y, padding_mask = batch
                x = x.to(device, non_blocking=True)
                mask = padding_mask.to(device, non_blocking=True)
                shared, _private = client.model.embed(x, mask)
                labels = local_y.reshape(-1).long().to(device)
                sums.index_add_(0, labels, shared.to(torch.float32))
                counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float32))
        present = [index for index in range(num_classes) if float(counts[index]) > 0]
        means = torch.stack([sums[index] / counts[index] for index in present], dim=0)
        table[client_id] = {
            "means": means.to(torch.float32).cpu(),
            "class_ids": present,
            "counts": torch.stack([counts[index] for index in present]).to(torch.float32).cpu(),
            "class_names": [client.loaders["train"].dataset.class_names[index]
                            for index in present],
            "normal_index": int(client.projection.normal_index),
            "num_classes": int(num_classes),
        }
        log("  收集 %s  K=%d  样本 %d" % (client_id, len(present),
                                        int(sum(counts[index] for index in present))))
    return table


# --------------------------------------------------------------- 原型库一轮/多轮更新模拟
def simulate_bank(per_client, dim, num_slots=4, rounds=3, assignment_temp=0.1, seed=0):
    """在给定读出下跑 ``rounds`` 轮**统计更新**，记录字典诊断。"""
    bank = PrototypeBank(dim, num_slots, assignment_temp=assignment_temp, seed=seed)
    history = []
    for _round in range(int(rounds)):
        stats_list = []
        for client in per_client.values():
            stats_list.append(slot_stats_from_directions(
                client["directions"], client["counts"], bank))
        report = bank.update_from_stats(stats_list, mode="statistical")
        history.append({
            "max_pairwise_cosine": bank.max_pairwise_cosine(),
            "min_pairwise_distance": bank.min_pairwise_distance(),
            "effective_rank": bank.effective_rank(),
            "slot_share": bank.slot_share(),
            "filled_slots": int(bank.slot_filled.sum().item()),
            "assignment_histogram": report["diagnostics"].get("assignment_histogram"),
            "emptied_slots": report.get("emptied_slots"),
            "restarted_slots": report.get("restarted_slots"),
        })
    return bank, history


# --------------------------------------------------------------------------------- 主流程
def main(argv=None):
    parser = argparse.ArgumentParser(description="P0.5 两级中心化读出诊断（零训练）")
    parser.add_argument("--config", default=os.path.join(
        ROOT, "configs", "fedcosp", "rotatebearing_fedcosp_setting2.json"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--root", default=None, help="数据集根目录（默认用配置里的）")
    parser.add_argument("--setting", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--clients", default=None, help="逗号分隔的客户端 id，默认全部")
    parser.add_argument("--max-batches", type=int, default=0, help="每个客户端最多遍历多少 batch（0=全部）")
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", default="outputs/p0_5_two_stage")
    args = parser.parse_args(argv)

    lines = []

    def log(message=""):
        print(message, flush=True)
        lines.append(str(message))

    cfg = load_config(args.config)
    setting = args.setting or cfg["dataset"]["setting"]
    wanted = [name.strip() for name in args.clients.split(",")] if args.clients else None
    server, meta = build_fedcosp_experiment(cfg, root=args.root, device_spec=args.device,
                                            setting=setting, clients=wanted)
    device = torch.device(meta["device"])

    log("=" * 98)
    log("P0.5 两级中心化读出诊断（零训练；checkpoint 前向）")
    log("=" * 98)
    log("配置      : %s" % os.path.abspath(args.config))
    log("checkpoint: %s" % os.path.abspath(args.checkpoint))
    log("setting   : %s  客户端 %d  设备 %s" % (meta["setting"], len(server.clients), device))
    log("共享维度  : %s  fine 类数: %s" % (meta["shared_dim"], meta["client_fine_classes"]))

    payload = torch.load(args.checkpoint, map_location="cpu")
    if payload.get("method") not in (None, "fedcosp"):
        log("警告：checkpoint method=%r" % payload.get("method"))
    if not payload.get("shared_state"):
        raise SystemExit("checkpoint 没有 shared_state：这个 run 是 local_only，"
                         "请改用 outputs/confirm/f0b_fed 或 base_fed")
    for client in server.clients.values():
        load_shared_state(client.model, payload["shared_state"])
    loaded_private = 0
    for client_id, state in (payload.get("private_states") or {}).items():
        if client_id not in server.clients:          # --clients 子集运行时跳过未构建的客户端
            continue
        load_private_state(server.clients[client_id].model, state)
        loaded_private += 1
    log("checkpoint 最佳轮次: %s  已装载私有状态客户端 %d/%d"
        % (payload.get("round"), loaded_private, len(server.clients)))

    log("")
    log("收集 TRAIN 类均值（每个客户端一次无梯度遍历）…")
    table = collect_class_means(server.clients, device, max_batches=args.max_batches, log=log)

    # ---------------------------------------------------------------- 1) 读出几何
    log("")
    log("-" * 98)
    log("1) 各客户端的类均值 / 故障方向余弦（min / median / max）与有效秩")
    log("-" * 98)
    header = ("%-8s %3s  %-24s %-24s %-24s %-24s %s"
              % ("client", "K", "raw 全部类均值", "raw 故障方向", "stage1 故障方向",
                 "stage2 故障方向", "有效秩 raw→s2"))
    log(header)
    log("-" * len(header))
    per_client_geometry = {}
    for client_id in sorted(table, key=lambda name: (len(name), name)):
        entry = table[client_id]
        means, class_ids = entry["means"], entry["class_ids"]
        normal_index = entry["normal_index"]
        all_cosine = pairwise_cosine(means)
        modes = {}
        for mode in READOUTS:
            directions, _ids, counts = fault_directions(
                means, class_ids, entry["counts"], normal_index, mode)
            modes[mode] = {"directions": directions, "counts": counts,
                           "cosine": pairwise_cosine(directions),
                           "effective_rank": effective_rank(directions)}
        entry["directions"] = dict((mode, modes[mode]["directions"]) for mode in READOUTS)
        entry["fault_counts"] = modes["raw"]["counts"]

        def _fmt(stats):
            return "n/a" if stats is None else "%.3f/%.3f/%.3f" % (
                stats["min"], stats["median"], stats["max"])

        log("%-8s %3d  %-24s %-24s %-24s %-24s %.2f→%.2f"
            % (client_id, entry["num_classes"], _fmt(all_cosine),
               _fmt(modes["raw"]["cosine"]), _fmt(modes["stage1"]["cosine"]),
               _fmt(modes["stage2"]["cosine"]), modes["raw"]["effective_rank"],
               modes["stage2"]["effective_rank"]))
        per_client_geometry[client_id] = {
            "num_classes": entry["num_classes"],
            "class_names": entry["class_names"],
            "normal_index": normal_index,
            "class_counts": dict((str(cid), float(count))
                                 for cid, count in zip(class_ids, entry["counts"].tolist())),
            "cosine_all_classes_raw": all_cosine,
            "readouts": dict((mode, {"cosine": modes[mode]["cosine"],
                                     "effective_rank": modes[mode]["effective_rank"]})
                             for mode in READOUTS),
        }

    def _mean_of_max(mode_key):
        values = [per_client_geometry[cid]["readouts"][mode_key]["cosine"]["max"]
                  for cid in per_client_geometry
                  if per_client_geometry[cid]["readouts"][mode_key]["cosine"] is not None]
        return sum(values) / len(values) if values else float("nan")

    log("")
    log("客户端平均：raw 全部类均值 max=%.4f（对照 BUILD_LOG 实测 0.9956）"
        % (sum(item["cosine_all_classes_raw"]["max"] for item in per_client_geometry.values()
               if item["cosine_all_classes_raw"]) /
           max(1, len([item for item in per_client_geometry.values()
                       if item["cosine_all_classes_raw"]]))))
    log("            raw 故障方向 max=%.4f   stage1 max=%.4f   stage2 max=%.4f"
        % (_mean_of_max("raw"), _mean_of_max("stage1"), _mean_of_max("stage2")))

    # ------------------------------------------------------------- 2) 字典更新模拟
    log("")
    log("-" * 98)
    log("2) 三种读出下用 M=%d 原型库做 %d 轮统计更新（v1 的更新规则，只换读出）"
        % (args.slots, args.rounds))
    log("-" * 98)
    bank_summary = {}
    for mode in READOUTS:
        per_client = dict((client_id, {"directions": table[client_id]["directions"][mode],
                                       "counts": table[client_id]["fault_counts"]})
                          for client_id in table)
        bank, history = simulate_bank(per_client, dim=int(meta["shared_dim"]),
                                      num_slots=args.slots, rounds=args.rounds)
        final = history[-1]
        bank_summary[mode] = {"history": history, "final": final}
        log("%-7s  max_cos=%s  min_dist=%s  eff_rank=%s  slot_share=%s  filled=%s"
            % (mode,
               "n/a" if final["max_pairwise_cosine"] is None
               else "%+.4f" % final["max_pairwise_cosine"],
               "n/a" if final["min_pairwise_distance"] is None
               else "%.4f" % final["min_pairwise_distance"],
               "%.2f" % final["effective_rank"],
               "n/a" if final["slot_share"] is None else "%.3f" % final["slot_share"],
               final["filled_slots"]))
        histogram = final.get("assignment_histogram")
        if histogram:
            log("        占用直方图: [%s]" % ", ".join("%.2f" % value for value in histogram))
    log("")
    log("判读：raw 应复现 v1 的坍塌（max_cos≈1、有效秩→1）；stage2 应显著分开（max_cos<0、")
    log("      有效秩接近 K_f-1）。两者同时成立 => §4.2 的推导在真实数据上成立，可以开始重跑。")

    # ------------------------------------------------------------------ 落盘
    if not os.path.isdir(args.out):
        os.makedirs(args.out)
    run_name = os.path.basename(os.path.dirname(os.path.abspath(args.checkpoint))) or "run"
    payload_out = {
        "kind": "p0_5_two_stage_diagnosis",
        "checkpoint": os.path.abspath(args.checkpoint),
        "config": os.path.abspath(args.config),
        "setting": meta["setting"],
        "device": str(device),
        "shared_dim": int(meta["shared_dim"]),
        "client_fine_classes": meta["client_fine_classes"],
        "max_batches_per_client": int(args.max_batches),
        "num_slots": int(args.slots),
        "rounds": int(args.rounds),
        "per_client": per_client_geometry,
        "summary": {
            "mean_max_cosine_raw_fault": _mean_of_max("raw"),
            "mean_max_cosine_stage1": _mean_of_max("stage1"),
            "mean_max_cosine_stage2": _mean_of_max("stage2"),
        },
        "bank": bank_summary,
    }
    json_path = os.path.join(args.out, "two_stage_diagnosis.json")
    log_path = os.path.join(args.out, "two_stage_diagnosis_%s.log" % run_name)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload_out, handle, ensure_ascii=False, indent=2)
    with open(log_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    log("")
    log("产物：%s" % os.path.abspath(json_path))
    log("      %s" % os.path.abspath(log_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
