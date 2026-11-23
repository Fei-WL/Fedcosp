"""v2 原型提取模块（Prototype Extraction Module, PEM）。

本模块替换 v1 的 ``models/fedcosp_modules.py`` 中 M2 那一半。它只依赖三样东西：
共享空间表征 $z^s$、本地 fine 标签、服务器持有的原型库 $P$。代码边界故意做得很窄，
好让"模块换掉后主流程是否还成立"成为单变量问题。

--------------------------------------------------------------------------------------
一、v1 为什么失败（结论来自 S/C 阶段实测，见 BUILD_LOG.md 2026-10-27 两节）
--------------------------------------------------------------------------------------

v1 直接用**原始类均值** $q^s_{i,c}=\\mathbb{E}_{x:y=c} z^s$ 做 $\\cos(q^s_{i,c},p_F^m)$
软分配。实测 Setting2 上 $q^s$ 的 fine 类均值两两余弦 = **0.9956**（最差客户端 0.9994），
于是 softmax 在 M 个 slot 上近似均匀，每个 slot 的加权均值几乎相同，更新必然坍塌：
warm-up 后 40 次候选更新被守卫拒绝 39 次，$M{=}4$ 与 $M{=}1$ 无差别。

原因不是温度或阈值，而是**读出的量本身不含故障类型信息**。类均值可以分解为

    q^s_{i,c} ≈ mu_i           # 客户端/工况/来源公共分量（主导，范数最大）
              + alpha * u_H     # "健康-故障"共享轴（coarse 监督专门在放大它）
              + beta  * v_c     # 故障类型分量（小，且不同类只差这一项）

当 ||mu|| 与 alpha 远大于 beta 时，任意两类均值的方向差被前两项淹没。v1 用未中心化的
$q^s$ 做**方向**读出，等于把幅度信息（beta 相对于 alpha 的大小）也一起扔掉了——这正是
BUILD_LOG 里"未中心化类均值的余弦读出丢失了幅度信息"那句话的准确含义。

--------------------------------------------------------------------------------------
二、v2 的读数：两级中心化 + 通用故障轴消除
--------------------------------------------------------------------------------------

第 1 级（健康锚定 / 去公共分量）：

    delta_{i,c} = q^s_{i,c} - q^s_{i,N}

减去本地正常类均值。这一步同时消掉 mu_i 与"来源/工况"公共方向，只留下"该故障相对
本机健康态偏离了多少"——这既是工业上定义故障的常规方式，也让不同来源客户端的读数
进入同一个参照系。

第 2 级（去通用故障轴）：

    d_{i,c} = delta_{i,c} - sum_{c'} w_{i,c'} delta_{i,c'},   w = 样本数权重

所有故障都沿 alpha*u_H 偏，$\\bar\\delta$ 就是"通用故障方向"。减掉它之后，$d_{i,c}$
只剩**故障类型之间**的差异，也就是真正可共享、可多原型化的那部分知识。

**可辨识性（这解释了 v1 的 $M$ 为什么无法被区分）**：两级中心化后，本地 $K^F_i$ 个
故障方向满足 $\\sum_c w_c d_{i,c}=0$（按定义），所以它们只张成一个
$(K^F_i-1)$ 维子空间——**任何原型字典的有效秩都不可能超过 $K^F_i-1$**。码字层面则相反：
要让 $K^F_i$ 个故障类各自拿到一个独立码字，需要 $M\\ge K^F_i$（$M=K^F_i$ 时每个类恰好
占一个顶点）。因此

    K^F_i - 1  =  字典有效秩的上限（几何）
    K^F_i      =  每个类一个码字所需的 slot 数（编码）

$M>K^F_i$ 的额外 slot 没有独立的数据证据，在统计均值规则下会变成已有 slot 的副本（必须由
冗余检测移除或置空）。v1 扫 $M\\in\\{2,4,6\\}$ 得到"无差别"，根因是读出坍塌，不是 $M$ 本身
没有作用。

--------------------------------------------------------------------------------------
三、机制：对比学习作用在两个层级
--------------------------------------------------------------------------------------

1. **客户端（局部判别）**：$\\mathcal L_{align}$ 把 $d_{i,c}$ 拉向它软分配到的原型组合；
   $\\mathcal L_{sep}$ 用一个**自适应边距**把不同本地 fine 类的组合原型推开：

       L_sep = mean_{c<c'} [ max(0, m_t - ||comp_c - comp_c'||) ]^2

   $m_t$ 由当前服务器原型几何给出（每类到最近其它类的弦距离，取最大后截断，FedTGP
   Eq.9 的球面对应）。训练初期几何靠得近，$m_t$ 自动小，不会像"一开始就设大间隔"
   那样把还没成形的特征强行撕开。
2. **服务器（字典可分）**：v1 的做法是"加权均值 + 坍塌守卫（拒绝写入）"，拒绝不能修复
   几何。v2 提供 ``learn_``：把 $p_F^m$ 当自由参数，用 pull（贴近数据）+ repel（两两余弦
   压到 $1-\\epsilon$ 以内）+ cover（slot 使用分布熵最大化）做几步梯度。**但机制探针
   显示：读出修好之后，统计均值本身已经落在单纯形几何上，额外的服务器学习没有增益，
   反而因为覆盖项把原型推离数据（pull 残差变大）。** 所以 v2 的默认更新是
   ``mode="statistical"``，``mode="learned"`` 只作为消融/对照保留（见
   probe_proto_mechanism.py E2/E3）。

--------------------------------------------------------------------------------------
四、通信契约（与 v1 相同的固定形状，但少了 normal 部分）
--------------------------------------------------------------------------------------

上行只有：``fault_slot_sum [M, D]``、``fault_slot_count [M]``。
v1 还要 ``normal_sum``/``normal_count``；v2 里正常类由 coarse head 负责，原型库不再需要
正常原型，因此上行量更小。逐 fine 类均值、类名、类数量、样本级表征一律不上行。
注意这只是"不上传原始数据与本地类别体系"，**不构成形式化隐私保证**。
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

COARSE_NORMAL = 0
COARSE_FAULT = 1

# 上行字典允许出现的键；多一个键就报错，避免把逐 fine 类信息带上去
STAT_KEYS = ("fault_slot_sum", "fault_slot_count")


# ----------------------------------------------------------------------------- 小工具
def unit(tensor, eps=1e-8):
    """L2 归一化到单位范数；零向量会变成零（调用方负责拒绝零方向）。"""
    tensor = torch.as_tensor(tensor, dtype=torch.float32)
    return tensor / tensor.norm(dim=-1, keepdim=True).clamp_min(float(eps))


def chord_distance(a, b, eps=1e-6):
    """单位球面上的弦距离 ``sqrt(2-2cos)``，范围 [0, 2]，与余弦单调等价。"""
    cos = (unit(a) * unit(b)).sum(-1).clamp(-1.0 + eps, 1.0 - eps)
    return torch.sqrt(torch.clamp(2.0 - 2.0 * cos, min=0.0))


def _weighted_mean(rows, weights):
    weights = torch.as_tensor(weights, dtype=rows.dtype, device=rows.device)
    return (rows * weights.unsqueeze(-1)).sum(0) / weights.sum().clamp_min(1e-12)


# ------------------------------------------------------------------- 客户端：两级中心化
def class_means(embeddings, labels, num_classes):
    """按本地 fine 类求均值。

    返回 ``(means [P, D], class_ids list[int], counts [P])``，只包含**本批实际出现**的类
    （mini-batch 缺类时不构造伪原型，也不补零向量）。
    """
    embeddings = torch.as_tensor(embeddings, dtype=torch.float32)
    labels = torch.as_tensor(labels).long().reshape(-1)
    if embeddings.dim() != 2 or embeddings.shape[0] != labels.shape[0]:
        raise ValueError("embedding 应为 [B, D] 且与标签数一致，实际 %s / %d"
                         % (tuple(embeddings.shape), labels.numel()))
    rows, ids, counts = [], [], []
    for index in range(int(num_classes)):
        mask = labels == index
        count = int(mask.sum().item())
        if count == 0:
            continue
        rows.append(embeddings[mask].mean(dim=0))
        ids.append(index)
        counts.append(count)
    if not rows:
        raise ValueError("本批没有任何可用类别")
    return torch.stack(rows, dim=0), ids, torch.tensor(
        counts, dtype=torch.float32, device=embeddings.device)


# 实现要求（不在公式里）：
# 1) PEM 依赖同一批里同时出现正常类与故障类。Setting2 故障率约 79.3%，batch=64 时缺正常类
#    的概率不可忽略。调用方必须显式选择并记录"跳过该 batch 并把该项记 0（计数）"或
#    "用客户端级 running normal mean"，不能静默跳过。
# 2) 首轮 ``bank.margin`` 为 0，因此 ``prototype_contrastive_loss`` 里的 sep 项在服务器第一次
#    更新前恒为 0——这正是"训练早期不设大间隔"的意图，日志里要能看出哪一轮开始生效。

def two_stage_directions(means, class_ids, counts, normal_index, fault_center=True):
    """把本地类均值变成"故障类型方向" $d_{i,c}$（见模块文档二）。

    ``fault_center=True`` 时做第 2 级中心化（去掉通用故障轴），得到只含类型差异的方向；
    只有 1 个故障类时第 2 级无定义，退回未经第 2 级处理的偏置方向并在 info 里标注。
    """
    means = torch.as_tensor(means, dtype=torch.float32)
    class_ids = [int(value) for value in class_ids]
    if int(normal_index) not in class_ids:
        raise ValueError("本批缺少正常类（local index %s），无法做健康锚定" % normal_index)
    normal_row = means[class_ids.index(int(normal_index))]

    fault_rows = [row for row, cid in enumerate(class_ids) if cid != int(normal_index)]
    fault_ids = [class_ids[row] for row in fault_rows]
    fault_counts = counts[fault_rows]
    if not fault_ids:
        raise ValueError("本批没有任何故障类，无法产生故障方向")

    delta = means[fault_rows] - normal_row.unsqueeze(0)          # [K_f, D]
    info = {"num_fault_classes": len(fault_ids), "fault_centered": bool(fault_center)}
    if fault_center and len(fault_ids) >= 2:
        generic = _weighted_mean(delta, fault_counts)
        directions = delta - generic.unsqueeze(0)
        if float(directions.norm(dim=1).min().item()) <= 1e-8:
            raise ValueError("第 2 级中心化后出现零方向（故障类均值完全重合）")
        info["generic_fault_norm"] = float(generic.norm().item())
    else:
        directions = delta
        info["fault_centered"] = False
    return unit(directions), fault_ids, fault_counts, info


def slot_stats_from_directions(directions, counts, bank):
    """把"本地故障方向 + 样本数"变成固定形状的上行统计量。

    单独的纯函数，方便探针脚本替换读出方式（原始类均值 / 一级中心化 / 两级中心化）而
    不改动主路径。
    """
    directions = torch.as_tensor(directions, dtype=torch.float32)
    if directions.dim() == 1:
        directions = directions.unsqueeze(0)
    counts = torch.as_tensor(counts, dtype=torch.float32).reshape(-1)
    if directions.shape[0] != counts.numel():
        raise ValueError("方向行数 %d 与计数 %d 不一致"
                         % (directions.shape[0], counts.numel()))
    assignment = bank.assign(directions)                            # [K_f, M]
    weighted = assignment * counts.unsqueeze(1)                     # n_c * a_{c,m}
    return {
        "fault_slot_sum": weighted.t() @ unit(directions),           # [M, D]
        "fault_slot_count": weighted.sum(dim=0),                     # [M]
    }


def collect_slot_stats(embeddings, labels, num_classes, normal_index, bank,
                       fault_center=True):
    """客户端上行统计量：``{fault_slot_sum [M,D], fault_slot_count [M]}``。

    与本地 $K_i$ 无关；不含逐 fine 类向量、类名或类别数量。
    """
    means, ids, counts = class_means(embeddings, labels, num_classes)
    directions, fault_ids, fault_counts, info = two_stage_directions(
        means, ids, counts, normal_index, fault_center=fault_center)
    stats = slot_stats_from_directions(directions, fault_counts, bank)
    return stats, {"info": info, "fault_ids": fault_ids,
                   "assignment": bank.assign(directions).detach(),
                   "directions": directions.detach()}


# -------------------------------------------------------------------------------------
# 原型库（服务器持有）
# -------------------------------------------------------------------------------------
class PrototypeBank(nn.Module):
    """故障原型字典 $\\{p_F^1,\\dots,p_F^M\\}$，单位范数、服务器可训练。

    * ``slots``：位置本身是参数（buffer 存储，训练时用临时 ``requires_grad`` 副本做几步
      梯度），不再只是"客户端统计量的均值"；
    * ``margin``：本轮的**自适应边距**（弦距离，由服务器按当前 slot 目标几何算出并下发）；
    * ``slot_last_usage``：本轮每个 slot 的累计权重，用于死 slot 重启与覆盖率诊断。
    """

    def __init__(self, dim, num_slots, assignment_temp=0.1, init="orthogonal", seed=0):
        super(PrototypeBank, self).__init__()
        self.dim = int(dim)
        self.num_slots = int(num_slots)
        self.assignment_temp = float(assignment_temp)
        if self.dim <= 0 or self.num_slots <= 0:
            raise ValueError("dim / num_slots 必须为正，收到 %r / %r" % (dim, num_slots))
        if self.assignment_temp <= 0:
            raise ValueError("assignment_temp 必须为正，收到 %r" % assignment_temp)
        if str(init) != "orthogonal":
            raise ValueError("目前只支持 orthogonal 初始化，收到 %r" % (init,))
        if self.num_slots > self.dim:
            raise ValueError("slot 数 %d 超过维度 %d" % (self.num_slots, self.dim))

        generator = torch.Generator().manual_seed(int(seed))
        raw = torch.randn(self.dim, self.num_slots, generator=generator)
        orthogonal, _ = torch.linalg.qr(raw)                        # 列正交
        self.register_buffer("slots", orthogonal.t().contiguous())  # [M, D] 单位
        self.register_buffer("slot_usage", torch.zeros(self.num_slots))
        self.register_buffer("slot_last_usage", torch.zeros(self.num_slots))
        self.register_buffer("slot_filled", torch.ones(self.num_slots, dtype=torch.bool))
        self.register_buffer("margin", torch.zeros(()))

    # ------------------------------------------------------------------ 读出
    def assign(self, directions):
        """$a_{c,m}=\\mathrm{softmax}_m(\\cos(d_c,p_m)/\\tau)$；空 slot 权重恒为 0。"""
        directions = torch.as_tensor(directions, dtype=torch.float32)
        if directions.dim() != 2 or directions.shape[1] != self.dim:
            raise ValueError("方向形状应为 [C, %d]，实际 %s"
                             % (self.dim, tuple(directions.shape)))
        filled = self.slot_filled
        if not bool(filled.any()):
            raise RuntimeError("原型库没有任何非空 slot")
        # 原型库常驻 CPU（服务器侧），客户端方向可能在 GPU 上：按输入设备取一份
        similarity = unit(directions) @ unit(self.slots[filled]).to(directions.device).t()
        weights = torch.zeros(directions.shape[0], self.num_slots,
                              dtype=torch.float32, device=directions.device)
        weights[:, filled] = torch.softmax(similarity / self.assignment_temp, dim=1)
        return weights

    def compose_from_weights(self, weights):
        """软组合原型 $\\hat c=\\mathrm{unit}(\\sum_m a_{c,m}p_m)$。"""
        weights = torch.as_tensor(weights, dtype=torch.float32)
        return unit(weights @ self.slots.to(weights.device))

    def compose(self, directions):
        return self.compose_from_weights(self.assign(directions))

    # ------------------------------------------------------------------ 诊断
    def pairwise_cosine(self):
        filled = unit(self.slots[self.slot_filled])
        if filled.shape[0] < 2:
            return None
        return filled @ filled.t()

    def max_pairwise_cosine(self):
        matrix = self.pairwise_cosine()
        if matrix is None:
            return None
        mask = ~torch.eye(matrix.shape[0], dtype=torch.bool)
        return float(matrix[mask].max().item())

    def min_pairwise_distance(self):
        """有效 slot 之间的最小弦距离；越大说明字典越"开"。"""
        filled = unit(self.slots[self.slot_filled])
        if filled.shape[0] < 2:
            return None
        distance = chord_distance(filled.unsqueeze(0), filled.unsqueeze(1))
        mask = ~torch.eye(filled.shape[0], dtype=torch.bool)
        return float(distance[mask].min().item())

    def effective_rank(self):
        """有效秩：奇异值归一化后的熵指数，1.0 表示所有 slot 同向（坍缩）。"""
        filled = unit(self.slots[self.slot_filled]).to(torch.float64)
        if filled.shape[0] < 2:
            return 0.0
        singular = torch.linalg.svdvals(filled)
        probability = singular / singular.sum().clamp_min(1e-12)
        entropy = -(probability * probability.clamp_min(1e-12).log()).sum()
        return float(torch.exp(entropy).item())

    def slot_share(self):
        usage = self.slot_usage
        total = float(usage.sum().item())
        return float(usage.max().item()) / total if total > 0 else None

    def diagnostics(self, targets=None, weights=None):
        report = {
            "num_slots": self.num_slots,
            "filled_slots": int(self.slot_filled.sum().item()),
            "slot_usage": self.slot_usage.tolist(),
            "slot_last_usage": self.slot_last_usage.tolist(),
            "slot_share": self.slot_share(),
            "max_pairwise_cosine": self.max_pairwise_cosine(),
            "min_pairwise_distance": self.min_pairwise_distance(),
            "effective_rank": self.effective_rank(),
            "margin": float(self.margin.item()),
        }
        if targets is not None and weights is not None:
            usage = _assignment_histogram(targets, weights, self)
            report["assignment_histogram"] = usage.tolist()
            report["assignment_entropy"] = _entropy(usage)
        return report

    # ------------------------------------------------------------------ 服务器更新
    @torch.no_grad()
    def normalize_(self):
        self.slots.copy_(unit(self.slots))
        return self

    def stat_targets(self, stats_list):
        """把各客户端固定形状统计量汇总成每个 slot 的加权平均目标 $t_m$。"""
        if not stats_list:
            raise ValueError("没有收到任何统计量")
        slot_sum = torch.zeros(self.num_slots, self.dim)
        slot_count = torch.zeros(self.num_slots)
        for stats in stats_list:
            unknown = set(stats) - set(STAT_KEYS)
            if unknown:
                raise ValueError("统计量含不允许的键 %s" % sorted(unknown))
            entry_sum = torch.as_tensor(stats["fault_slot_sum"], dtype=torch.float32).detach().cpu()
            entry_count = torch.as_tensor(stats["fault_slot_count"],
                                          dtype=torch.float32).reshape(-1).detach().cpu()
            if tuple(entry_sum.shape) != (self.num_slots, self.dim):
                raise ValueError("fault_slot_sum 形状应为 %s，实际 %s"
                                 % ((self.num_slots, self.dim), tuple(entry_sum.shape)))
            if not bool(torch.isfinite(entry_sum).all()):
                raise ValueError("fault_slot_sum 含非有限值")
            if not bool(torch.isfinite(entry_count).all()) or bool((entry_count < 0).any()):
                raise ValueError("fault_slot_count 必须是有限非负值")
            slot_sum += entry_sum
            slot_count += entry_count
        targets = torch.zeros(self.num_slots, self.dim)
        present = slot_count > 0
        targets[present] = unit(slot_sum[present])
        return targets, slot_count

    def compute_margin(self, targets, weights, cap=1.0):
        """自适应边距 $m_t$：每类到最近其它类的弦距离，取最大后用 ``cap`` 截断。

        这是 FedTGP Eq.9 在单位球上的对应（论文用欧氏距离、代码用"每类最近邻距离的
        最大值"）。它只依赖当前原型目标几何，不引入新的固定超参，也保证训练早期边距小。
        """
        cap = float(cap)
        if cap < 0:
            raise ValueError("margin cap 不能为负，收到 %r" % cap)
        targets = torch.as_tensor(targets, dtype=torch.float32)
        keep = torch.as_tensor(weights) > 0
        rows = unit(targets[keep])
        if rows.shape[0] < 2:
            return 0.0
        distance = chord_distance(rows.unsqueeze(0), rows.unsqueeze(1))
        infinity = torch.full_like(distance, float("inf"))
        distance = torch.where(torch.eye(rows.shape[0], dtype=torch.bool), infinity, distance)
        nearest = distance.min(dim=1).values
        return float(torch.clamp(nearest.max(), min=0.0, max=cap).item())

    def deduplicate_slots_(self, targets, weights, duplicate_threshold=0.95,
                           min_relative_support=0.02):
        """处理冗余 / 无支撑 / **空** slot，并允许空 slot 被后续数据证据重新填充。

        判据（软分配下每个 slot 权重都为正，所以"权重为 0"不能当死 slot 判据）：

        1. 两两余弦超过 ``duplicate_threshold`` 的 slot 对：保留支撑量大的、重置小的；
        2. 支撑量低于 ``均值 × min_relative_support`` 的 slot 重置；
        3. **已经为空**（``slot_filled=False``）的 slot 也参与本轮重置：只要还存在"没被现有
           slot 解释"的目标方向，就把它填回去——否则空 slot 永远无法恢复（这是旧实现的 bug）；
        4. 候选方向一律从"尚未被占用"的目标里选，每填一个就加入占用集合，避免多个 slot
           同时重置到同一个目标（那样 ``max_pairwise_cosine`` 会回到 1.0，看起来像坍塌）。

        返回 ``(reset, emptied)``。
        """
        reset, emptied = [], []
        keep = torch.as_tensor(weights) > 0
        rows = unit(targets[keep]) if bool(keep.any()) else torch.zeros(0, self.dim)
        filled = torch.nonzero(self.slot_filled, as_tuple=False).reshape(-1).tolist()
        empty_slots = [slot for slot in range(self.num_slots)
                       if not bool(self.slot_filled[slot])]
        if not filled and not rows.shape[0]:
            raise RuntimeError("原型库为空，且本轮没有任何目标方向可填充")

        usage = self.slot_last_usage
        mean_usage = float(usage[self.slot_filled].mean().item()) if filled else 0.0
        victims = set(int(slot) for slot in empty_slots)
        if rows.shape[0] and len(filled) >= 2:
            similarity = unit(self.slots[filled]) @ unit(self.slots[filled]).t()
            for left in range(len(filled)):
                for right in range(left + 1, len(filled)):
                    if float(similarity[left, right]) <= duplicate_threshold:
                        continue
                    keep_slot = filled[left] if usage[filled[left]] >= usage[filled[right]] \
                        else filled[right]
                    drop_slot = filled[right] if keep_slot == filled[left] else filled[left]
                    victims.add(int(drop_slot))
        for slot in filled:
            if mean_usage > 0 and float(usage[slot].item()) < min_relative_support * mean_usage:
                victims.add(int(slot))
        if victims and len(victims) >= len(filled) + len(empty_slots):
            victims = set(sorted(victims)[:-1])                     # 至少留一个 slot

        with torch.no_grad():
            taken = [index for index in filled if index not in victims]
            for slot in sorted(victims):
                candidates = []
                if rows.shape[0]:
                    if taken:
                        explained = (rows @ unit(self.slots[taken]).t()).max(dim=1).values
                    else:
                        explained = torch.full((rows.shape[0],), -2.0)
                    candidates = [int(index) for index in torch.argsort(explained)
                                  if float(explained[int(index)]) < duplicate_threshold]
                if candidates:
                    self.slots[slot].copy_(rows[candidates[0]])
                    self.slot_filled[slot] = True
                    taken.append(slot)
                    reset.append(int(slot))
                else:
                    self.slot_filled[slot] = False
                    emptied.append(int(slot))
            if not bool(self.slot_filled.any()):
                raise RuntimeError("所有 slot 都被置空：本轮没有任何可用原型目标")
            self.normalize_()
        return reset, emptied

    def learn_(self, targets, weights, steps=5, lr=0.1, lam_repel=0.5,
               repel_threshold=0.2, lam_cover=0.01):
        """服务器侧对 slot 做几步梯度：pull + repel + cover。

        * pull：$1-\\cos(p_m,t_m)$，把原型拉回本轮数据证据；
        * repel：$\\max(0,\\cos(p_m,p_l)-(1-\\epsilon))^2$，直接优化"字典两两分开"；
        * cover：最大化"目标到 slot 的平均软分配"的熵，避免所有目标挤到少数 slot。
        """
        steps = int(steps)
        if steps <= 0:
            return {"skipped": "no_server_steps"}
        weight_tensor = torch.as_tensor(weights, dtype=torch.float32)
        keep_indices = torch.nonzero(weight_tensor > 0, as_tuple=False).reshape(-1)
        if int(keep_indices.numel()) < 2:
            return {"skipped": "less_than_two_targets"}
        target_rows = unit(targets[keep_indices])
        row_weights = weight_tensor[keep_indices]
        row_weights = row_weights / row_weights.sum().clamp_min(1e-12)

        parameters = self.slots[keep_indices].detach().clone().requires_grad_(True)
        optimizer = torch.optim.Adam([parameters], lr=float(lr))
        history = []
        for _step in range(steps):
            direction = unit(parameters)
            pull = (row_weights * (1.0 - (direction * target_rows).sum(1))).sum()
            similarity = direction @ direction.t()
            off_diagonal = similarity - torch.diag_embed(torch.diagonal(similarity))
            hinge = F.relu(off_diagonal - (1.0 - float(repel_threshold)))
            repel = (hinge ** 2).sum() / float(max(1, int(keep_indices.numel())
                                                  * (int(keep_indices.numel()) - 1)))
            assignment = torch.softmax((target_rows @ direction.t()) / self.assignment_temp,
                                       dim=1)
            # 熵必须是**带梯度**的张量；用 _entropy()（返回 Python float）会让覆盖项变成常数，
            # lam_cover 完全失效（旧实现如此）。
            mass = assignment.mean(dim=0)
            coverage = -(mass * mass.clamp_min(1e-12).log()).sum()
            loss = pull + float(lam_repel) * repel - float(lam_cover) * coverage
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                parameters.copy_(unit(parameters))
            history.append({"pull": float(pull.item()), "repel": float(repel.item()),
                            "coverage": float(coverage.item())})
        with torch.no_grad():
            # 注意：`self.slots[index_tensor].copy_()` 改的是高级索引返回的副本，不是 buffer
            # 本身；必须用 index_copy_ 才真正写回。
            self.slots.index_copy_(0, keep_indices.to(self.slots.device),
                                   unit(parameters.detach()))
        return {"steps": steps, "final": history[-1],
                "initial": history[0] if history else None}

    def update_from_stats(self, stats_list, mode="learned", server_steps=5, server_lr=0.1,
                          lam_repel=0.5, repel_threshold=0.2, lam_cover=0.01,
                          margin_cap=1.0, deduplicate=True):
        """一轮服务器更新。``mode``：

        * ``"statistical"``：v1 口径，直接用 slot 目标做加权均值并归一化（对照）；
        * ``"learned"``：在统计目标上再做几步对比目标梯度（v2 主路径）。
        """
        targets, counts = self.stat_targets(stats_list)
        report = {"mode": mode, "targets_present": int((counts > 0).sum().item())}
        self.margin.fill_(self.compute_margin(targets, counts, cap=margin_cap))

        if str(mode) not in ("statistical", "learned"):
            raise ValueError("未知更新模式 %r" % (mode,))
        with torch.no_grad():
            if report["targets_present"]:
                self.slots.copy_(torch.where((counts > 0).unsqueeze(1),
                                             targets, self.slots))
        self.slot_usage.add_(counts.detach().cpu())
        self.slot_last_usage.copy_(counts.detach().cpu())

        if str(mode) == "learned":
            report["learning"] = self.learn_(
                targets, counts, steps=server_steps, lr=server_lr, lam_repel=lam_repel,
                repel_threshold=repel_threshold, lam_cover=lam_cover)
        reset, emptied = self.deduplicate_slots_(targets, counts) if deduplicate \
            else ([], [])
        report["restarted_slots"] = reset
        report["emptied_slots"] = emptied
        report["diagnostics"] = self.diagnostics(targets, counts)
        return report

    def public_summary(self):
        """可上行 / 可写服务器日志的摘要（不含任何客户端类别信息）。"""
        return {"num_slots": self.num_slots, "dim": self.dim,
                "assignment_temp": self.assignment_temp,
                "margin": float(self.margin.item()),
                "diagnostics": self.diagnostics()}


def _entropy(weights):
    """归一化分布（或未归一化的直方图）的熵，单位 nats。"""
    values = torch.as_tensor(weights, dtype=torch.float64)
    total = values.sum().clamp_min(1e-12)
    probability = values / total
    return float(-(probability * probability.clamp_min(1e-12).log()).sum().item())


def _assignment_histogram(directions, weights, bank):
    """按样本权重统计目标到 slot 的平均软分配直方图（诊断用）。"""
    keep = torch.as_tensor(weights) > 0
    directions = torch.as_tensor(directions, dtype=torch.float32)[keep]
    if directions.shape[0] == 0:
        return torch.zeros(bank.num_slots)
    assignment = bank.assign(directions)
    weights = torch.as_tensor(weights, dtype=torch.float32)[keep].unsqueeze(1)
    return (assignment * weights).sum(dim=0) / weights.sum().clamp_min(1e-12)


# ------------------------------------------------------------------- 客户端：对比损失
def prototype_contrastive_loss(directions, counts, bank, lam_align=0.1, lam_sep=0.1,
                               lam_balance=0.0):
    """$\\mathcal L_{align}+\\mathcal L_{sep}+\\mathcal L_{balance}$（模块文档三-1）。

    ``lam_balance`` 防止一个退化解：把所有本地故障类都拉到**同一个** slot 上时
    $\\mathcal L_{align}$ 反而更小（组合原型彼此重合）。平衡项要求本客户端的故障类在
    slot 上的平均软分配尽量均匀（熵最大化），即"本地不同的故障必须拿到不同的码字"。
    这一项不需要任何跨客户端标签，纯本地可算。

    返回 ``(loss, parts)``；``parts`` 用于日志与消融诊断。只在**本批出现的故障类**上计算。
    """
    directions = torch.as_tensor(directions, dtype=torch.float32)
    if directions.dim() == 1:
        directions = directions.unsqueeze(0)
    counts = torch.as_tensor(counts, dtype=torch.float32, device=directions.device).reshape(-1)
    if directions.shape[0] != counts.numel():
        raise ValueError("方向行数 %d 与计数 %d 不一致"
                         % (directions.shape[0], counts.numel()))
    if float(counts.sum().item()) <= 0:
        raise ValueError("故障类样本数之和必须为正")

    normalized = unit(directions)
    assignment = bank.assign(normalized)
    composed = bank.compose_from_weights(assignment)
    weights = counts / counts.sum()
    cosine = (normalized * composed).sum(dim=1).clamp(-1.0, 1.0)
    align = (weights * (1.0 - cosine)).sum()

    num_classes = normalized.shape[0]
    # 注意：balance 必须是**带梯度**的张量，否则它只是给总损失加了一个常数，
    # 既不会改变梯度也不会被优化（诊断里会看到它一直不动）。
    balance = directions.new_zeros(())
    if num_classes >= 2 and float(lam_balance) != 0.0:
        mass = assignment.mean(dim=0)
        entropy = -(mass * mass.clamp_min(1e-12).log()).sum()
        balance = 1.0 - entropy / math.log(float(num_classes))

    if num_classes >= 2:
        similarity = composed @ composed.t()
        # sqrt 在 0 处梯度为 inf：两个类别的组合原型完全重合时（初始化阶段很常见）
        # 会把 NaN 反传到整个模型。夹一个很小的正下界，保证梯度有限。
        distance = torch.sqrt(torch.clamp(2.0 - 2.0 * similarity, min=1e-6))
        mask = ~torch.eye(distance.shape[0], dtype=torch.bool, device=distance.device)
        margin = float(bank.margin.item())
        hinge = F.relu(margin - distance[mask])
        separate = (hinge ** 2).mean()
    else:
        separate = directions.new_zeros(())
    total = (float(lam_align) * align + float(lam_sep) * separate
             + float(lam_balance) * balance)
    return total, {"align": float(align.item()), "separate": float(separate.item()),
                   "balance": float(balance)}


def check_stat(stats, bank):
    """上行统计量契约校验（形状 + 有限性 + 零权重不得带非零加权和）。"""
    unknown = set(stats) - set(STAT_KEYS)
    missing = set(STAT_KEYS) - set(stats)
    if unknown:
        raise ValueError("统计量含不允许的键 %s" % sorted(unknown))
    if missing:
        raise ValueError("统计量缺少键 %s" % sorted(missing))
    slot_sum = torch.as_tensor(stats["fault_slot_sum"], dtype=torch.float32)
    slot_count = torch.as_tensor(stats["fault_slot_count"], dtype=torch.float32).reshape(-1)
    if tuple(slot_sum.shape) != (bank.num_slots, bank.dim):
        raise ValueError("fault_slot_sum 形状应为 %s，实际 %s"
                         % ((bank.num_slots, bank.dim), tuple(slot_sum.shape)))
    if tuple(slot_count.shape) != (bank.num_slots,):
        raise ValueError("fault_slot_count 形状应为 %s，实际 %s"
                         % ((bank.num_slots,), tuple(slot_count.shape)))
    if not bool(torch.isfinite(slot_sum).all()) or not bool(torch.isfinite(slot_count).all()):
        raise ValueError("统计量含非有限值")
    if bool((slot_count < 0).any()):
        raise ValueError("slot 权重不能为负")
    zero = slot_count == 0
    if bool(zero.any()) and float(slot_sum[zero].abs().sum().item()) != 0.0:
        raise ValueError("slot 权重为 0 但加权和非零")
    return True
