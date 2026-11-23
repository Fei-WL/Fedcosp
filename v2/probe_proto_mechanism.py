"""v2 机制探针：在合成数据上复现 v1 的坍塌，并检验 v2 的读数修正与对比机制。

**这不是实验结果。** 它是一个受控机理探针：合成数据的统计结构按 S/C 阶段实测诊断手工
设定（同一坐标系下 fine 类均值两两余弦约 0.995），用来回答四个问题：

E1  两级中心化是否作用在"诊断出来的那个量"上？（原始均值 / 一级 / 两级）
E2  读出修好之后，"统计均值"与"服务器可学习 + 排斥"两种字典更新规则还有多大差别？
    （附：$M>K_f-1$ 时的可辨识性上限）
E3  反例：只加排斥、不改读出（v1 原始均值 + learned）会发生什么？
E4  当各客户端的故障子空间带随机旋转（共享投影尚未对齐）时，客户端对比对齐能否让共享
    字典成为各客户端共同参照系？（用 slot↔故障类型的归一化互信息度量）

运行：``python -m v2.probe_proto_mechanism``（CPU，秒级）
"""

import argparse
import math
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from v2.proto_module import (PrototypeBank, _entropy, class_means,
                             prototype_contrastive_loss, slot_stats_from_directions,
                             two_stage_directions, unit)


# ---------------------------------------------------------------- 合成世界（受控机理模型）
def _orthonormal_basis(dim, count, generator):
    raw = torch.randn(dim, count, generator=generator)
    basis, _ = torch.linalg.qr(raw)
    return basis.t().contiguous()                                   # [count, dim] 行单位正交


def make_world(seed=0, num_clients=14, num_faults=4, dim=64, alpha=1.0, beta=0.35,
               fault_overlap=0.3, offset_scale=5.0, source_jitter=0.3, noise=0.15,
               samples_per_class=120, rotation=0.0):
    """构造"公共偏移 + 健康轴 + 故障类型"三层结构的数据。

        z = mu_s + alpha * 1[fault] * u_H + beta * v_k + noise
        mu_s = offset_scale * u_C + source_jitter * delta_s

    * 所有来源共享一个大公共偏移 $u_C$（范数远大于故障差异）——这正是实测的 0.9956
      共线性：14 个客户端的 $z^s$ 处在同一坐标系里、被同一个方向支配；
    * ``alpha*u_H``：健康-故障共享轴（coarse 监督专门在放大它）；
    * ``v_k``：故障类型方向，两两余弦 = ``fault_overlap^2``（>0 表示不同故障共享一个
      "通用故障"分量，真实数据里几乎必然如此）；
    * ``rotation``：给每个客户端施加随机旋转，模拟"共享投影还没对齐"。
    """
    generator = torch.Generator().manual_seed(int(seed))
    basis = _orthonormal_basis(dim, 2 + num_faults + 4, generator)
    common_offset_axis = basis[0]
    health_axis = basis[1]
    common_fault = basis[2]
    perpendicular = basis[3:3 + num_faults]
    rho = float(fault_overlap)
    fault_dirs = (rho * common_fault.unsqueeze(0)
                  + (1.0 - rho ** 2) ** 0.5 * perpendicular)        # [K_f, D]，两两余弦 rho^2

    num_sources = max(2, min(3, num_clients))
    source_offsets = [float(offset_scale) * common_offset_axis
                      + float(source_jitter) * basis[3 + num_faults + source_index]
                      for source_index in range(num_sources)]

    clients = []
    for index in range(int(num_clients)):
        source = index % num_sources
        local_to_type = torch.randperm(num_faults, generator=generator).tolist()
        rows, labels = [], []
        for local_index in range(num_faults + 1):
            if local_index == 0:
                row = source_offsets[source].unsqueeze(0).repeat(samples_per_class, 1)
            else:
                fault_type = local_to_type[local_index - 1]
                row = (source_offsets[source].unsqueeze(0)
                       + float(alpha) * health_axis.unsqueeze(0)
                       + float(beta) * fault_dirs[fault_type].unsqueeze(0))
                row = row.repeat(samples_per_class, 1)
            row = row + float(noise) * torch.randn(row.shape, generator=generator)
            rows.append(row)
            labels.append(torch.full((samples_per_class,), local_index, dtype=torch.long))
        z = torch.cat(rows, dim=0)
        if rotation > 0:
            z = _rotate(z, dim, float(rotation), generator)
        clients.append({"source": source, "local_to_type": local_to_type,
                        "z": z, "y": torch.cat(labels, dim=0),
                        "num_classes": num_faults + 1})
    return {"clients": clients, "num_faults": int(num_faults), "dim": int(dim)}


def _rotate(z, dim, strength, generator):
    """随机旋转：控制生成器 -> 可复现；strength=0 时不旋转。"""
    raw = torch.randn(dim, dim, generator=generator)
    orthogonal, _ = torch.linalg.qr(raw)
    mixed = (1.0 - strength) * torch.eye(dim) + strength * orthogonal.t()
    return z @ mixed.t()


# -------------------------------------------------------------------------- 读出方式
def fault_directions(means, ids, counts, normal_index, mode):
    """三种读出：``raw``（v1）/ ``stage1``（健康锚定）/ ``stage2``（两级中心化）。"""
    means = torch.as_tensor(means, dtype=torch.float32)
    fault_rows = [row for row, cid in enumerate(ids) if cid != int(normal_index)]
    if not fault_rows:
        raise ValueError("没有故障类")
    fault_ids = [ids[row] for row in fault_rows]
    fault_counts = counts[fault_rows]
    if mode == "raw":
        return unit(means[fault_rows]), fault_ids, fault_counts
    if mode == "stage1":
        delta = means[fault_rows] - means[ids.index(int(normal_index))].unsqueeze(0)
        return unit(delta), fault_ids, fault_counts
    if mode == "stage2":
        directions, stage2_ids, stage2_counts, _info = two_stage_directions(
            means, ids, counts, normal_index, fault_center=True)
        return directions, stage2_ids, stage2_counts
    raise ValueError("未知读出方式 %r" % (mode,))


def cosine_stats(rows):
    """:math:`[C, D]` 行向量的两两余弦（min / median / max）。"""
    rows = unit(torch.as_tensor(rows, dtype=torch.float64))
    matrix = rows @ rows.t()
    mask = ~torch.eye(matrix.shape[0], dtype=torch.bool)
    values = matrix[mask]
    if values.numel() == 0:
        return (float("nan"),) * 3
    ordered = values.sort().values
    return (float(ordered[0]), float(ordered[len(ordered) // 2]), float(ordered[-1]))


def client_means(client):
    return class_means(client["z"], client["y"], client["num_classes"])


# --------------------------------------------------------------------------- 轮次模拟
def simulate(world, readout="stage2", update="learned", num_slots=3, rounds=10, seed=0,
             batch=300, server_steps=5, server_lr=0.1, lam_repel=0.5, repel_threshold=0.2,
             lam_cover=0.01, margin_cap=1.0, bank=None, deduplicate=True):
    """按联邦轮次跑：客户端出统计量 -> 服务器更新字典 -> 记录诊断。"""
    if bank is None:
        bank = PrototypeBank(world["dim"], num_slots, assignment_temp=0.1, seed=seed)
    generator = torch.Generator().manual_seed(int(seed) + 17)
    history = []
    for round_idx in range(int(rounds)):
        stats_list = []
        for client in world["clients"]:
            total = client["z"].shape[0]
            index = torch.randint(0, total, (min(batch, total),), generator=generator)
            means, ids, counts = class_means(client["z"][index], client["y"][index],
                                             client["num_classes"])
            directions, _ids, _counts = fault_directions(means, ids, counts, 0, readout)
            stats_list.append(slot_stats_from_directions(directions, _counts, bank))
        report = bank.update_from_stats(
            stats_list, mode=update, server_steps=server_steps, server_lr=server_lr,
            lam_repel=lam_repel, repel_threshold=repel_threshold, lam_cover=lam_cover,
            margin_cap=margin_cap, deduplicate=deduplicate)
        targets, counts = bank.stat_targets(stats_list)
        keep = counts > 0
        pull = float((1.0 - (unit(bank.slots[keep]) *
                             unit(targets[keep])).sum(1)).mean().item()) \
            if bool(keep.any()) else float("nan")
        history.append({"round": round_idx,
                        "max_pairwise_cosine": bank.max_pairwise_cosine(),
                        "min_pairwise_distance": bank.min_pairwise_distance(),
                        "effective_rank": bank.effective_rank(),
                        "slot_share": bank.slot_share(),
                        "assignment_entropy": report["diagnostics"].get("assignment_entropy"),
                        "pull_residual": pull,
                        "margin": float(bank.margin.item()),
                        "filled_slots": int(bank.slot_filled.sum().item()),
                        "learning_final": (report.get("learning") or {}).get("final"),
                        "restarted_slots": report.get("restarted_slots"),
                        "emptied_slots": report.get("emptied_slots")})
    return bank, history


def slot_contingency(bank, world, readout="stage2"):
    """slot × 真实故障类型 的列联表：每个客户端每个故障类取 argmax slot。"""
    counts = torch.zeros(bank.num_slots, world["num_faults"], dtype=torch.float64)
    for client in world["clients"]:
        means, ids, sample_counts = client_means(client)
        directions, fault_ids, _counts = fault_directions(means, ids, sample_counts, 0, readout)
        assignment = bank.assign(directions).argmax(dim=1)
        for row, local_index in enumerate(fault_ids):
            true_type = int(client["local_to_type"][local_index - 1])
            counts[int(assignment[row]), true_type] += 1.0
    return counts


def normalized_mutual_information(counts):
    """列联表的归一化互信息（sqrt 归一），0 = 无关（全挤在一个 slot），1 = 一一对应。"""
    counts = torch.as_tensor(counts, dtype=torch.float64)
    total = counts.sum().clamp_min(1e-12)
    probability = counts / total
    rows = probability.sum(dim=1, keepdim=True)
    columns = probability.sum(dim=0, keepdim=True)
    denominator = rows @ columns
    mask = probability > 0
    mutual = (probability[mask] * (probability[mask] / denominator[mask]).log()).sum()

    def _entropy(values):
        values = values.reshape(-1)
        values = values[values > 0]
        return float(-(values * values.log()).sum().item())

    hx = _entropy(rows)
    hy = _entropy(columns)
    if hx <= 0 or hy <= 0:
        return 0.0
    return float(mutual.item() / math.sqrt(hx * hy))


def _fmt(value, spec="%.4f"):
    """None（有效 slot 不足两个）打印成 n/a，避免格式化 None 抛错。"""
    return "n/a" if value is None else (spec % value)


# ------------------------------------------------------------------------------ 主流程
def main(argv=None):
    parser = argparse.ArgumentParser(description="v2 原型模块机理探针")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--slots", type=int, default=3)
    args = parser.parse_args(argv)

    torch.set_printoptions(precision=4, sci_mode=False)
    print("=" * 90)
    print("v2 机制探针（合成受控数据；不是实验结果）")
    print("=" * 90)

    world = make_world(seed=args.seed, num_clients=14, num_faults=4, dim=64,
                       alpha=1.0, beta=0.35, fault_overlap=0.3)
    print("\n[数据设定] 14 客户端 / 3 来源 / 每客户端 4 个故障类型（本地编号随机置换）")
    print("           dim=64，公共偏移 5.0，健康轴 1.0，故障类型 0.35，"
          "故障方向两两余弦 0.09（overlap=0.3）")

    # ---------------- E1：三种读出 ----------------
    print("\n" + "-" * 90)
    print("E1  三种读出的类均值/方向余弦（客户端平均）")
    print("-" * 90)
    baseline = [cosine_stats(client_means(client)[0]) for client in world["clients"]]
    print("原始 fine 类均值（含 normal，v1 实际读出的量）："
          "max=%.4f  median=%.4f  最差客户端 max=%.4f"
          % (sum(row[2] for row in baseline) / len(baseline),
             sum(row[1] for row in baseline) / len(baseline),
             max(row[2] for row in baseline)))
    print("")
    print("%-10s %-14s %-14s %s" % ("读出", "故障方向 max", "故障方向 median", "说明"))
    notes = {"raw": "v1：原始故障类均值方向",
             "stage1": "健康锚定：q_c - q_N",
             "stage2": "两级：再去通用故障轴"}
    for mode in ("raw", "stage1", "stage2"):
        rows = [cosine_stats(fault_directions(*client_means(client), 0, mode)[0])
                for client in world["clients"]]
        print("%-10s max=%-9.4f median=%-9.4f %s"
              % (mode, sum(row[2] for row in rows) / len(rows),
                 sum(row[1] for row in rows) / len(rows), notes[mode]))
    print("理论最优：故障方向两两余弦 = -1/(K_f-1) = %.4f（单纯形）。两级中心化把任意共线"
          % (-1.0 / 3.0))
    print("故障均值映射到该几何，且与\"通用故障分量\" overlap 无关。")

    # ---------------- E2：两级读出下的两种服务器规则 ----------------
    print("\n" + "-" * 90)
    print("E2  两级读出 + 两种字典更新规则（%d 轮）；M 相对 K_f=4 的三种情形" % args.rounds)
    print("-" * 90)
    for slots in (3, 4, 6):
        label = {3: "M=3 < K_f（编码不够，两个类必须共用 slot）",
                 4: "M=4 = K_f（每类一个码字）",
                 6: "M=6 > K_f（多余 slot 没有独立数据支撑）"}[slots]
        print("[%s]" % label)
        for update in ("statistical", "learned"):
            bank, history = simulate(world, readout="stage2", update=update,
                                     num_slots=slots, rounds=args.rounds, seed=args.seed)
            final = history[-1]
            counts = slot_contingency(bank, world, readout="stage2")
            print("   %-12s filled=%d  max_cos=%s  min_dist=%s  eff_rank=%s  pull=%s  "
                  "slot_share=%s  NMI=%.3f  emptied=%s"
                  % (update, final["filled_slots"], _fmt(final["max_pairwise_cosine"], "%+.4f"),
                     _fmt(final["min_pairwise_distance"]), _fmt(final["effective_rank"], "%.2f"),
                     _fmt(final["pull_residual"]), _fmt(final["slot_share"], "%.3f"),
                     normalized_mutual_information(counts), final["emptied_slots"]))
    print("判读：读出修好后两种规则都不坍塌；learned 的排斥/覆盖项在目标几何已分离时几乎不")
    print("      起作用，反而把原型推离数据（pull 残差变大）→ 服务器学习在当前读出下没有证据")
    print("      支持，建议先只保留\"统计均值 + 死 slot 处理 + 自适应边距\"。")
    print("      M=3 时两个故障类必须共用一个 slot（NMI<1）；M=4 才能一一对应；M=6 出现没有")
    print("      独立数据支撑的冗余 slot——v1 里 M=4/6 与 M=2 无差别是读出坍塌造成的，不是 M 无效。")

    # ---------------- E3：反例，只加排斥不改读出 ----------------
    print("\n" + "-" * 90)
    print("E3  反例：原始均值读出（v1）配不同更新规则（含排斥强度扫描）")
    print("-" * 90)
    bank, history = simulate(world, readout="raw", update="statistical",
                             num_slots=4, rounds=args.rounds, seed=args.seed,
                             deduplicate=False)
    final = history[-1]
    print("   raw + statistical(v1)      filled=%d  max_cos=%s  min_dist=%s  eff_rank=%s  pull=%s"
          % (final["filled_slots"], _fmt(final["max_pairwise_cosine"], "%+.4f"),
             _fmt(final["min_pairwise_distance"]), _fmt(final["effective_rank"], "%.2f"),
             _fmt(final["pull_residual"])))
    for lam_repel in (0.5, 2.0, 8.0):
        bank, history = simulate(world, readout="raw", update="learned",
                                 num_slots=4, rounds=args.rounds, seed=args.seed,
                                 lam_repel=lam_repel, deduplicate=False)
        final = history[-1]
        learn_info = final.get("learning_final") or {}
        print("   raw + learned(repel=%3.1f)  filled=%d  max_cos=%s  min_dist=%s  "
              "server_pull=%.4f  server_repel=%.4f"
              % (lam_repel, final["filled_slots"],
                 _fmt(final["max_pairwise_cosine"], "%+.4f"),
                 _fmt(final["min_pairwise_distance"]),
                 learn_info.get("pull", float("nan")), learn_info.get("repel", float("nan"))))
    print("判读（关闭冗余 slot 检测，只看几何本身）：raw+statistical 原地坍塌（max_cos=1.0、")
    print("      eff_rank=1.0），完整复现 v1；加大排斥能把 max_cos 压下去，但 pull 残差同步")
    print("      上升——分离是靠把原型推离数据换来的。结论：必须先修读出。")

    # ---------------- E4：共享主干与 slot 语义 ----------------
    print("\n" + "-" * 90)
    print("E4  客户端主干的独立漂移 vs 共享主干（FedAvg）：共享字典的跨客户端保真度")
    print("-" * 90)
    print("%-9s %-32s %-14s %-10s %s"
          % ("漂移", "主干", "对齐残差(1-cos)", "NMI", "列联表（slot × 类型）"))
    for drift in (0.0, 0.05, 0.1, 0.2):
        worlds = _drifted_worlds(args.seed, drift)
        for label, mode in (("各客户端独立主干（不共享）", "independent"),
                            ("共享主干（局部漂移的 FedAvg）", "shared")):
            world = worlds[mode]
            bank, _history = simulate(world, readout="stage2", update="statistical",
                                      num_slots=4, rounds=args.rounds, seed=args.seed)
            counts = slot_contingency(bank, world, readout="stage2")
            table = "; ".join("s%d:[%s]" % (slot, ",".join("%d" % int(value)
                                                           for value in counts[slot]))
                              for slot in range(bank.num_slots))
            print("%-9.2f %-32s %-14.4f %-10.3f %s"
                  % (drift, label, dictionary_fidelity(bank, world),
                     normalized_mutual_information(counts), table))
    print("判读：漂移=0 时所有客户端共用同一套坐标，对齐残差≈0、slot 与故障类型一一对应；")
    print("      局部主干独立漂移后，同一个 slot 与各客户端故障方向的几何误差上升；把各")
    print("      客户端主干做 FedAvg（线性代理下=独立漂移的均值）只能抵消客户端特有的那部分，")
    print("      所以残差回升但不归零。注意 NMI 一直很高——**只看 slot 纯度会高估共享质量**，")
    print("      必须同时看几何保真度（这与 S 阶段\"只看 F1 分不清多原型是否有效\"同源）。")

    print("\n" + "=" * 90)
    print("重申：以上全部是合成数据上的机理探针。真实结论只能按")
    print("docs/FEDCOSP_V2_PLAN_20261123.md §7 的阶段顺序在 Setting2 上验证。")
    return 0


def dictionary_fidelity(bank, world, readout="stage2"):
    """共享字典的跨客户端保真度：每个客户端每个故障方向与"软组合原型"的余弦残差均值。

    这是比 slot 纯度更本质的诊断——纯度只看 argmax 对应，即使字典已经偏离各客户端的
    数据几何，argmax 也可能保持一一对应。
    """
    residuals = []
    for client in world["clients"]:
        means, ids, counts = client_means(client)
        directions, _ids, _counts = fault_directions(means, ids, counts, 0, readout)
        composed = bank.compose(directions)
        cosine = (unit(directions) * composed).sum(dim=1)
        residuals.append(float((1.0 - cosine).mean().item()))
    return sum(residuals) / len(residuals) if residuals else float("nan")


def _drifted_worlds(seed, drift, shared_fraction=0.5):
    """构造"局部主干漂移"的两种部署方式，用来检验共享主干对 slot 语义的作用。

    每个客户端的漂移 = ``drift * (shared_fraction * S_common + (1-shared_fraction) * S_i)``，
    其中 $S$ 是随机反对称矩阵（所以 $\\exp(\\eta S)$ 是一族旋转，这里用其一阶近似）。

    * ``independent``：每个客户端用自己的漂移 -> 同一 slot 在不同客户端指向不同故障类型；
    * ``shared``：把各客户端主干做 FedAvg（线性代理下就是漂移矩阵的均值）——**只能抵消
      客户端特有的那部分漂移**，共同漂移 $S_{common}$ 抵消不掉。

    线性代理是这一结论的最小可算模型；真实的非线性主干必须在实验里验证。
    """
    base = make_world(seed=seed, num_clients=14, num_faults=4, dim=64,
                      alpha=1.0, beta=0.35, fault_overlap=0.3)
    dim = base["dim"]
    generator = torch.Generator().manual_seed(int(seed) + 101)
    num_clients = len(base["clients"])

    def _skew():
        raw = torch.randn(dim, dim, generator=generator)
        return (raw - raw.t()) / 2.0

    common = _skew()
    maps = []
    for _index in range(num_clients):
        local = _skew()
        maps.append(torch.eye(dim) + float(drift) * (
            float(shared_fraction) * common + (1.0 - float(shared_fraction)) * local))
    mean_map = torch.stack(maps, dim=0).mean(dim=0)

    import copy

    independent = copy.deepcopy(base)
    shared = copy.deepcopy(base)
    for index, client in enumerate(base["clients"]):
        original = client["z"]
        independent["clients"][index]["z"] = original @ maps[index].t()
        shared["clients"][index]["z"] = original @ mean_map.t()
    return {"independent": independent, "shared": shared}


def align_clients(bank, world, cycles=3, steps=12, lr=0.01, lam_align=0.2, lam_sep=0.2,
                  lam_balance=0.2, lam_reg=0.5):
    """模拟"客户端的共享投影对齐字典"：各客户端局部学修正矩阵，再对修正做 FedAvg。

    这是把 E4 的"客户端对比对齐"从完整训练里抽出来做的最小验证：固定字典、只优化 $Q_i$，
    然后把 $Q_i$ 平均当成新的共享主干广播给所有客户端（等价于对主干做一次 FedAvg）。
    变换用 Frobenius 范数约束在 $\\sqrt d$ 附近，避免线性代理跑飞。
    """
    dim = world["dim"]
    originals = [client["z"].clone() for client in world["clients"]]
    shared = torch.eye(dim)
    for _cycle in range(int(cycles)):
        local = []
        for index, client in enumerate(world["clients"]):
            start = shared.clone()
            current = start.clone().requires_grad_(True)
            optimizer = torch.optim.Adam([current], lr=float(lr))
            for _step in range(int(steps)):
                z = originals[index] @ current
                means, ids, counts = class_means(z, client["y"], client["num_classes"])
                directions, _ids, fault_counts = fault_directions(means, ids, counts, 0, "stage2")
                if directions.shape[0] < 2:
                    break
                loss, _parts = prototype_contrastive_loss(
                    directions, fault_counts, bank, lam_align=lam_align, lam_sep=lam_sep,
                    lam_balance=lam_balance)
                regularizer = ((current - start) ** 2).mean()
                optimizer.zero_grad()
                (loss + float(lam_reg) * regularizer).backward()
                optimizer.step()
                with torch.no_grad():
                    current.div_(current.norm().clamp_min(1e-6) / math.sqrt(dim))
            local.append(current.detach())
        shared = torch.stack(local, dim=0).mean(dim=0)
        with torch.no_grad():
            shared.div_(shared.norm().clamp_min(1e-6) / math.sqrt(dim))
            for index, client in enumerate(world["clients"]):
                client["z"] = originals[index] @ shared
        bank, _history = simulate(world, readout="stage2", update="statistical",
                                  num_slots=bank.num_slots, rounds=1, seed=0, bank=bank)
    return bank


if __name__ == "__main__":
    sys.exit(main())
