"""M1：motif 组合原型模块（客户端侧提取 + 服务器持久槽位）。

三层语义模型：
  父语义锚 q_N / 共同故障方向 d  →  匿名 motif 槽位 s_m（全局持久）  →  组内组合权重 a_c(m)

本文件只实现可复用、可单测的纯函数与一个小型持久槽位库；训练循环接入在 v2/pipeline.py
的 `--motif` 路径里。

核心量（客户端 i、类 c）：
  delta_c = q_c - q_N
  d       = unit( Σ_{c≠N} w_c * delta_c )              # 共同故障方向
  gamma_c = d · delta_c                                 # 严重度（标量）
  r_c     = unit( delta_c - gamma_c * d )               # 残差方向
  a_c     ≈ 不平衡 OT(r_c, {s_m}) 的分配质量             # 组合权重
  q_c     ≈ q_N + gamma_c * d + Σ_m a_c(m) * s_m
"""

import copy
import math

import numpy as np
import torch
import torch.nn as nn

from v2.proto_module import class_means, unit


def unit_rows(x, eps=1e-8):
    """按行归一化（最后一维）。"""
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def two_level_decompose(means, ids, counts, normal_index):
    """两级中心化：返回父锚、故障方向、严重度、残差方向。

    means: (C, D) 类均值；ids: 长度 C 的类 id；counts: (C,) 样本数。
    返回 dict 或 None（缺 Normal 或故障类不足 2 个时）。
    """
    if isinstance(ids, torch.Tensor):
        ids = [int(v) for v in ids.tolist()]
    if isinstance(counts, torch.Tensor):
        counts = counts.detach().clone()
    else:
        counts = torch.as_tensor(counts, dtype=means.dtype)
    pos = dict((int(cid), k) for k, cid in enumerate(ids))
    normal_index = int(normal_index)
    if normal_index not in pos:
        return None
    fault_pos = [k for k, cid in enumerate(ids) if int(cid) != normal_index]
    if len(fault_pos) < 2:
        return None
    normal = means[pos[normal_index]]
    deltas = means[fault_pos] - normal
    fids = [int(ids[k]) for k in fault_pos]
    fcounts = counts[fault_pos].clamp_min(1e-6)
    weights = fcounts / fcounts.sum()
    d = unit((deltas * weights.unsqueeze(1)).sum(dim=0))
    gamma = deltas @ d
    residual = unit_rows(deltas - gamma.unsqueeze(1) * d)
    return {"normal": normal, "d": d, "gamma": gamma, "residual": residual,
            "fault_ids": fids, "fault_counts": fcounts,
            "delta": deltas, "class_ids": [int(v) for v in ids],
            "means": means, "counts": counts}


def ot_cost(residual, slots):
    """余弦代价矩阵 (C, M)：1 - cos(r_c, s_m)。"""
    slots = slots.to(residual.device)
    return 1.0 - unit_rows(residual) @ unit_rows(slots).t()


def sinkhorn_with_dustbin(cost, row_mass=None, col_ratio=0.6, eps=0.05, iters=40,
                          dustbin_cost=None):
    """带 dustbin（null 槽位）的熵正则 OT，返回 (C, M) 槽位质量矩阵。

    - row_mass: 每行总质量，默认 1；
    - col_ratio: 每个槽位的容量 = col_ratio * (总质量 / M)，允许槽位不被占满；
    - dustbin 列容量 = 总质量，吸收未分配质量（实现"不平衡"）。
    """
    R, M = cost.shape
    if row_mass is None:
        row_mass = torch.ones(R, dtype=cost.dtype, device=cost.device)
    total = row_mass.sum()
    if dustbin_cost is None:
        dustbin_cost = 0.5
    aug = torch.cat([cost, torch.full((R, 1), float(dustbin_cost),
                                      dtype=cost.dtype, device=cost.device)], dim=1)
    K = torch.exp(-aug / max(float(eps), 1e-6))
    col = torch.full((M + 1,), float(col_ratio) * total / M,
                     dtype=cost.dtype, device=cost.device)
    col[M] = total                      # dustbin 可吸收全部
    u = torch.ones(R, dtype=cost.dtype, device=cost.device)
    v = torch.ones(M + 1, dtype=cost.dtype, device=cost.device)
    for _ in range(int(iters)):
        u = row_mass / (K @ v).clamp_min(1e-12)
        v = col / (K.t() @ u).clamp_min(1e-12)
    T = u.unsqueeze(1) * K * v.unsqueeze(0)
    return T[:, :M]


def slot_stats_from_composition(residual, composition, counts):
    """从残差方向与组合质量统计每个槽位的方向/质量/集中度。

    返回: {"dirs": (M,D), "mass": (M,), "kappa": (M,)}；空槽位 dirs=0、mass=0、kappa=0。
    """
    M = composition.shape[1]
    mass = composition.t() @ counts            # (M,)
    dirs = composition.t() @ (residual * counts.unsqueeze(1))   # (M, D)
    out_dirs = torch.zeros_like(dirs)
    kappa = torch.zeros(M, dtype=residual.dtype, device=residual.device)
    for m in range(M):
        if float(mass[m]) <= 1e-8:
            continue
        mean_dir = dirs[m] / mass[m]
        out_dirs[m] = mean_dir
        kappa[m] = mean_dir.norm().clamp(0.0, 1.0)
    return {"dirs": out_dirs, "mass": mass, "kappa": kappa}


def motify_loss(decomp, bank, composition, lam_rec=0.1, lam_sparse=0.01,
                lam_cover=0.01):
    """组合原型的训练损失：重建 + 稀疏 + 覆盖。"""
    residual = decomp["residual"]
    counts = decomp["fault_counts"]
    weights = counts / counts.sum()
    recon = composition @ unit_rows(bank.slots.to(residual.device))   # (C, D)
    rec = 1.0 - (unit_rows(recon) * residual).sum(dim=1)    # 余弦距离
    loss_rec = (rec * weights).sum()
    entropy = -(composition.clamp_min(1e-8) * composition.clamp_min(1e-8).log()).sum(dim=1)
    loss_sparse = entropy.mean() / math.log(max(2, composition.shape[1]))
    usage = composition.t() @ weights
    usage = usage / usage.sum().clamp_min(1e-8)
    loss_cover = (usage * usage.clamp_min(1e-8).log()).sum() / math.log(
        max(2, composition.shape[1]))
    total = lam_rec * loss_rec + lam_sparse * loss_sparse + lam_cover * loss_cover
    return total, {"rec": float(loss_rec.detach()),
                   "sparse": float(loss_sparse.detach()),
                   "coverage": float(loss_cover.detach())}


class PersistentMotifBank(nn.Module):
    """全局持久的匿名 motif 槽位（服务器维护、客户端当查询用）。"""

    def __init__(self, dim, num_slots, seed=0, ema=0.9):
        super().__init__()
        self.dim = int(dim)
        self.num_slots = int(num_slots)
        self.ema = float(ema)
        gen = torch.Generator().manual_seed(int(seed))
        raw = torch.randn(self.num_slots, self.dim, generator=gen)
        # QR 正交初始化，保证槽位一开始互不重合
        q, _r = torch.linalg.qr(raw.t())
        self.register_buffer("slots", unit_rows(q.t().contiguous()))
        self.register_buffer("initialized", torch.zeros(1, dtype=torch.bool))

    def extra_state_dict(self):
        return {"dim": self.dim, "num_slots": self.num_slots, "ema": self.ema}

    def diagnostics(self, composition=None, mass=None, kappa=None):
        s = self.slots.detach()
        pairwise = s @ s.t()
        mask = torch.eye(self.num_slots, dtype=torch.bool, device=s.device)
        max_cos = float(pairwise.masked_fill(mask, -1).max()) if self.num_slots > 1 else 0.0
        # 有效秩（协方差特征值熵）
        cov = s.t() @ s
        eig = torch.linalg.eigvalsh(cov).clamp_min(0)
        p = eig / eig.sum().clamp_min(1e-12)
        eff_rank = float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))
        out = {"num_slots": self.num_slots, "dim": self.dim,
               "max_cos": round(max_cos, 4), "eff_rank": round(eff_rank, 3)}
        if mass is not None:
            share = (mass / mass.sum().clamp_min(1e-8)).detach().cpu()
            out["slot_share"] = [round(float(v), 3) for v in share]
            out["empty_slots"] = int((mass.detach().cpu() <= 1e-8).sum())
        if kappa is not None:
            out["mean_kappa"] = round(float(kappa.detach().mean()), 3)
        return out

    def update(self, stats_list, min_mass=1e-6, duplicate_threshold=0.95):
        """服务器聚合：按 mass × kappa 可靠性加权，EMA 更新并归一化，重复槽位重初始化。"""
        if not stats_list:
            return {"updated": False}
        M = self.num_slots
        if not bool(self.initialized):
            # 冷启动：用首轮上传的槽位方向做 QR，得到与真实残差对齐的初始槽位
            rows = []
            for stats in stats_list:
                for m in range(M):
                    if float(stats["mass"][m]) > 1e-8 and float(stats["kappa"][m]) > 1e-3:
                        rows.append(unit(stats["dirs"][m]))
            if len(rows) >= 2:
                A = torch.stack(rows)
                if A.shape[0] < M:
                    gen = torch.Generator().manual_seed(97)
                    extra = unit(torch.randn(M - A.shape[0], self.dim, generator=gen))
                    A = torch.cat([A, extra], dim=0)
                q, _r = torch.linalg.qr(A[:M].t())
                with torch.no_grad():
                    self.slots.copy_(unit_rows(q.t().contiguous()).to(self.slots.device))
                    self.initialized.fill_(True)
                return {"updated": True, "initialized": True,
                        "active_slots": int(len(rows))}
        dirs = torch.zeros(M, self.dim, dtype=self.slots.dtype)
        weights = torch.zeros(M)
        for stats in stats_list:
            w = (stats["mass"] * stats["kappa"].clamp_min(1e-3)).detach().cpu()
            dirs += w.unsqueeze(1) * stats["dirs"].detach().cpu()   # 加权平均方向
            weights += w
        new = self.slots.detach().cpu().clone()
        for m in range(M):
            if float(weights[m]) <= min_mass:
                continue
            target = unit(dirs[m] / weights[m].clamp_min(1e-12))
            new[m] = unit((1.0 - self.ema) * new[m] + self.ema * target)
        # 去重：与更可靠槽位重合的低可靠槽位随机重初始化
        order = torch.argsort(weights, descending=True)
        restarted = []
        for pos in range(1, M):
            m = int(order[pos])
            for prev in range(pos):
                p = int(order[prev])
                if float((new[m] @ new[p]).abs()) > duplicate_threshold:
                    gen = torch.Generator().manual_seed(1000 + m)
                    new[m] = unit(torch.randn(self.dim, generator=gen))
                    restarted.append(m)
                    break
        with torch.no_grad():
            self.slots.copy_(new.to(self.slots.device))
        self.normalize_()
        return {"updated": True, "active_slots": int((weights > min_mass).sum()),
                "mass_total": float(weights.sum()), "restarted": restarted}

    @torch.no_grad()
    def normalize_(self):
        self.slots.copy_(unit_rows(self.slots))
        return self

    def public_summary(self, composition=None, mass=None, kappa=None):
        summary = self.diagnostics(composition, mass, kappa)
        return summary


def composition_similarity(compositions, fault_ids):
    """组内同类组合权重的一致性（供服务器日志/机制分析用）。

    compositions: {client_id: (C_f, M) tensor}（行对应 fault_ids 顺序）；
    fault_ids: {client_id: [该客户端参与分解的故障类 id 列表]}。
    返回 {class_id: 平均成对余弦}。
    """
    out = {}
    all_classes = set()
    for ids in fault_ids.values():
        all_classes.update(int(v) for v in ids)
    for c in sorted(all_classes):
        vecs = []
        for client_id, comp in compositions.items():
            ids = [int(v) for v in fault_ids[client_id]]
            if c in ids:
                vecs.append(comp[ids.index(c)])
        if len(vecs) < 2:
            continue
        vecs = unit_rows(torch.stack(vecs))
        sims = []
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                sims.append(float(vecs[i] @ vecs[j]))
        out[c] = round(float(np.mean(sims)), 4)
    return out
