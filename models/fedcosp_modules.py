"""FedCoSP 方法模块：语义投影（M1/C1）与公共语义多原型（M2/C2）。

对应 `FEDCOSP_METHOD_SPEC.md` §4 的 M1、M2 与 §6 的接口约定。这里只放**可独立验证的
纯模块**，不包含模型装配、联邦调度或训练循环（那些属于后续阶段）。

两条硬约束：

1. **不构造细粒度标签并集**。语义投影 $\\pi_i$ 由每个客户端自己的 `class_names` 规则化
   推导（`Normal`/`Healthy`/`Health` 为父语义 Normal，其余为 Fault），并与配置里的
   `normal_local_index` 交叉校验；不默认"fine label 0 就是 normal"。
2. **上行统计量与本地 $K_i$ 无关**。客户端只上传按父语义/共享 slot 汇总的加权和与权重，
   不含逐 fine 类向量、类别标识或数量。

规格里仍是 TBD 的量（故障原型数 $M$、温度 $\\tau_p$、残差预算 $\\rho$、损失权重）**一律作为
必填参数传入**，代码里不给隐式默认值。
"""

import math

import torch
import torch.nn as nn

# 父语义的约定下标：0 = Normal，1 = Fault（与 data_provider 的 semantic_map 一致）
COARSE_NORMAL = 0
COARSE_FAULT = 1
COARSE_CLASSES = 2

# 判定"正常类"的类名（大小写不敏感）。用于交叉校验 normal_local_index，
# 避免把"本地下标 0 一定是 normal"当成默认假设。
NORMAL_CLASS_NAMES = frozenset(["normal", "healthy", "health"])


def normal_class_index(class_names):
    """按类名找出正常类下标；找不到或找到多个都报错。"""
    matches = [index for index, name in enumerate(class_names)
               if str(name).strip().lower() in NORMAL_CLASS_NAMES]
    if len(matches) != 1:
        raise ValueError("在 class_names=%s 里%s正常类（名字应属于 %s）"
                         % (list(class_names),
                            "找不到" if not matches else "找到多个",
                            sorted(NORMAL_CLASS_NAMES)))
    return matches[0]


class SemanticProjection(object):
    """客户端 $i$ 的语义投影 $\\pi_i$ 与投影矩阵 $P_i$。

    ``mapping``：本地 fine 下标 -> 父语义下标（0 Normal / 1 Fault）。
    ``matrix``：$[2, K_i]$ 的 one-hot 矩阵，第 $c$ 列是 $\\pi_i(c)$ 的 one-hot，
    用于把 fine head 的概率投影回父语义（层级一致性损失）。
    """

    def __init__(self, class_names, normal_local_index=0, client_id=None):
        self.class_names = [str(name) for name in class_names]
        self.num_classes = len(self.class_names)
        if self.num_classes < 2:
            raise ValueError("%s 的 class_names 少于两类：%s"
                             % (client_id or "客户端", self.class_names))

        index = int(normal_local_index)
        if not 0 <= index < self.num_classes:
            raise ValueError("normal_local_index=%d 超出 class_names 范围（K=%d）"
                             % (index, self.num_classes))

        # 规则化推导 + 交叉校验：配置说谁是 normal，类名也必须同意
        by_name = normal_class_index(self.class_names)
        if by_name != index:
            raise ValueError(
                "%s 的正常类不一致：配置 normal_local_index=%d（%s），但按类名推断是 %d（%s）"
                % (client_id or "客户端", index, self.class_names[index],
                   by_name, self.class_names[by_name]))

        self.normal_index = index
        self.client_id = client_id
        self.mapping = dict((c, COARSE_NORMAL if c == index else COARSE_FAULT)
                            for c in range(self.num_classes))

        matrix = torch.zeros(COARSE_CLASSES, self.num_classes, dtype=torch.float32)
        for local_index, coarse_index in self.mapping.items():
            matrix[coarse_index, local_index] = 1.0
        self.matrix = matrix

    # ------------------------------------------------------------------ 查询
    @property
    def normal_class_name(self):
        return self.class_names[self.normal_index]

    @property
    def fault_class_indices(self):
        """本地 fine 下标里属于 Fault 的那些（按升序）。"""
        return [c for c in range(self.num_classes) if self.mapping[c] == COARSE_FAULT]

    @property
    def fault_class_names(self):
        return [self.class_names[c] for c in self.fault_class_indices]

    def coarse_label(self, local_label):
        """单个本地标签 -> 父语义下标。"""
        local_label = int(local_label)
        if local_label not in self.mapping:
            raise KeyError("%s 的本地标签 %d 不在映射内（K=%d）"
                           % (self.client_id or "客户端", local_label, self.num_classes))
        return self.mapping[local_label]

    def project_labels(self, local_labels):
        """``[N]`` 本地标签 -> ``[N]`` 父语义标签。"""
        local_labels = torch.as_tensor(local_labels).long().reshape(-1)
        if local_labels.numel() and (int(local_labels.min()) < 0
                                     or int(local_labels.max()) >= self.num_classes):
            raise ValueError("本地标签超出 [0, %d)：%s"
                             % (self.num_classes, sorted(set(local_labels.tolist()))))
        return torch.tensor([self.mapping[int(value)] for value in local_labels.tolist()],
                            dtype=torch.long)

    def project_fine_probabilities(self, fine_probabilities):
        """``[B, K_i]`` / ``[K_i]`` 的 fine 概率 -> ``[B, 2]`` 的父语义概率。

        对应 spec §6 的 ``project_fine_probabilities``：$p_{i\\to coarse}=P_i\\,\\mathrm{softmax}(\\hat y_i^{fine})$。
        这里只做线性投影，softmax 由调用方决定是否已经做过。
        """
        probabilities = torch.as_tensor(fine_probabilities, dtype=torch.float32)
        single = probabilities.dim() == 1
        if single:
            probabilities = probabilities.unsqueeze(0)
        if probabilities.dim() != 2 or probabilities.shape[1] != self.num_classes:
            raise ValueError("fine 概率形状应为 [B, %d]，实际 %s"
                             % (self.num_classes, tuple(probabilities.shape)))
        projected = probabilities @ self.matrix.t().to(probabilities.device)
        return projected.squeeze(0) if single else projected

    def to(self, device):
        self.matrix = self.matrix.to(device)
        return self

    def state(self):
        """可序列化的最小描述（写入 config_effective/summary 用，不含数据）。"""
        return {
            "client_id": self.client_id,
            "class_names": list(self.class_names),
            "normal_index": int(self.normal_index),
            "normal_class_name": self.normal_class_name,
            "mapping": dict((str(key), int(value)) for key, value in sorted(self.mapping.items())),
            "matrix": self.matrix.tolist(),
        }


def build_semantic_projection(dataset, client_id=None):
    """从 ``FederatedNpyDataset`` 规则化地构造语义投影。

    权威来源是数据集自身的 ``class_names`` 与 ``normal_local_index``（后者由配置给出），
    两者必须一致，见 :class:`SemanticProjection`。
    """
    class_names = getattr(dataset, "class_names", None)
    if not class_names:
        raise ValueError("%s 的数据集没有 class_names，无法建立语义投影"
                         % (client_id or "客户端"))
    normal_index = getattr(dataset, "normal_local_index", 0)
    return SemanticProjection(class_names, normal_index, client_id=client_id)


def build_projections(loaders):
    """为所有客户端建立语义投影：``{client_id: SemanticProjection}``。

    每个客户端传 ``{"train": DataLoader 或 Dataset}``；只读取 TRAIN 的 ``class_names``
    与 ``normal_local_index``，不做任何跨客户端的类别合并（spec §11 的第一条禁令）。
    """
    projections = {}
    for client_id in sorted(loaders):
        split_obj = loaders[client_id]["train"]
        dataset = getattr(split_obj, "dataset", split_obj)
        projections[client_id] = build_semantic_projection(dataset, client_id=client_id)
    return projections


class PrototypeBank(nn.Module):
    """公共语义原型库：一个正常原型 $p_N$ 与 $M$ 个故障原型 $\\mathcal{P}_F$。

    设计要点（都来自 spec §4 M2）：

    * **空 slot 规则**：故障原型初始为空；空 slot 不参与软分配，并在诊断里记录。
      一个故障原型都没有时 `assign_fault` 直接报错，而不是返回 NaN 或静默均匀分配。
    * **更新规则**：服务器按 $\\sum_i S_{i,m}/\\sum_i N_{i,m}$ 做加权均值；某个 slot 本轮
      没有收到任何权重时保留旧值并记录为空 slot。首个统计更新即完成初始化。
    * **初始化**：spec §10.3 把初始化列为待定，因此这里只提供"由首个统计更新初始化"这一条
      明确规则；要换成别的初始化方式必须显式传入并另做消融。
    * 第一版公共原型只作为客户端损失的锚点，**不通过客户端反向传播更新**，所以它注册为
      buffer 而不是可训练参数。
    """

    def __init__(self, embedding_dim, num_fault_prototypes, temperature):
        super(PrototypeBank, self).__init__()
        self.embedding_dim = int(embedding_dim)
        self.num_fault_prototypes = int(num_fault_prototypes)
        # temperature 是 spec 里明确标记 TBD 的量，必须是调用方传入的具体值
        self.temperature = float(temperature)
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim 必须为正，收到 %s" % embedding_dim)
        if self.num_fault_prototypes <= 0:
            raise ValueError("num_fault_prototypes 必须为正，收到 %s" % num_fault_prototypes)
        if not self.temperature > 0:
            raise ValueError("temperature 必须为正，收到 %s" % temperature)

        self.register_buffer("normal_prototype", torch.zeros(self.embedding_dim))
        self.register_buffer("fault_prototypes",
                             torch.zeros(self.num_fault_prototypes, self.embedding_dim))
        self.register_buffer("normal_filled", torch.zeros(1, dtype=torch.bool))
        self.register_buffer("fault_filled",
                             torch.zeros(self.num_fault_prototypes, dtype=torch.bool))
        # 累计权重只用于诊断（占用率/有效 slot 数），不参与前向
        self.register_buffer("normal_weight", torch.zeros(1))
        self.register_buffer("fault_weights", torch.zeros(self.num_fault_prototypes))

    # ------------------------------------------------------------------ 状态
    def _filled_fault_mask(self):
        return self.fault_filled

    @property
    def has_normal(self):
        return bool(self.normal_filled.item())

    def effective_fault_slots(self):
        return int(self.fault_filled.sum().item())

    def diagnostics(self):
        """占用率、有效 slot 数、两两余弦相似度与范数（供服务器侧记录）。"""
        filled = self._filled_fault_mask()
        ones = self.fault_prototypes[filled]
        pairwise = None
        if ones.shape[0] >= 2:
            unit = torch.nn.functional.normalize(ones, dim=1)
            pairwise = (unit @ unit.t()).tolist()
        return {
            "normal_filled": self.has_normal,
            "effective_fault_slots": self.effective_fault_slots(),
            "empty_fault_slots": int((~filled).sum().item()),
            "fault_slot_weights": self.fault_weights.tolist(),
            "normal_norm": float(self.normal_prototype.norm().item()),
            "fault_norms": [float(value) for value in self.fault_prototypes.norm(dim=1).tolist()],
            "fault_pairwise_cosine": pairwise,
        }

    # ------------------------------------------------------- 本地软分配（客户端）
    def assign_fault(self, fault_class_means):
        """$[C_F, D]$ 的故障类共享均值 -> $[C_F, M]$ 的 slot 软分配权重。

        $a_{c,m}=\\mathrm{softmax}_m(\\cos(q_c,p_F^m)/\\tau_p)$，只在**非空** slot 上做
        softmax；空 slot 的权重恒为 0。
        """
        means = torch.as_tensor(fault_class_means, dtype=torch.float32)
        if means.dim() == 1:
            means = means.unsqueeze(0)
        if means.dim() != 2 or means.shape[1] != self.embedding_dim:
            raise ValueError("故障类均值形状应为 [C_F, %d]，实际 %s"
                             % (self.embedding_dim, tuple(means.shape)))
        filled = self._filled_fault_mask()
        if not bool(filled.any()):
            raise RuntimeError("故障原型库还没有任何非空 slot，无法做软分配"
                               "（需要先由统计更新初始化）")

        weights = torch.zeros(means.shape[0], self.num_fault_prototypes,
                              dtype=torch.float32, device=means.device)
        prototypes = self.fault_prototypes.to(means.device)[filled]
        similarity = torch.nn.functional.normalize(means, dim=1) @ \
            torch.nn.functional.normalize(prototypes, dim=1).t()
        weights[:, filled] = torch.softmax(similarity / self.temperature, dim=1)
        return weights

    def soft_compose(self, fault_class_means):
        """故障类共享均值按软分配组合出的公共原型近似 $\\sum_m a_{c,m}p_F^m$。"""
        weights = self.assign_fault(fault_class_means)
        return weights @ self.fault_prototypes.to(weights.device)

    # ------------------------------------------------- 服务器：统计量更新（C2）
    @staticmethod
    def stat_keys():
        """上行字典允许出现的键；别的键一律拒绝，避免误传逐 fine 类信息。"""
        return ("normal_sum", "normal_count", "fault_slot_sum", "fault_slot_count")

    def update_from_stats(self, stats_list):
        """用一批客户端的固定形状统计量更新公共原型。

        ``stats_list`` 的每一项形如::

            {"normal_sum": [D], "normal_count": scalar,
             "fault_slot_sum": [M, D], "fault_slot_count": [M]}

        只允许出现 :meth:`stat_keys` 里的键：客户端上传的是按父语义/slot 汇总的加权和与
        权重，不含逐 fine 类向量、类别标识或类别数量。更新规则固定为
        $\\sum_i S_{i,m}/\\sum_i N_{i,m}$（加权均值）。
        """
        if not stats_list:
            raise ValueError("没有收到任何统计量")
        device = self.normal_prototype.device
        normal_sum = torch.zeros(self.embedding_dim, device=device)
        normal_count = 0.0
        slot_sum = torch.zeros(self.num_fault_prototypes, self.embedding_dim, device=device)
        slot_count = torch.zeros(self.num_fault_prototypes, device=device)

        for stats in stats_list:
            unknown = set(stats) - set(self.stat_keys())
            if unknown:
                raise ValueError("统计量里出现不允许上行的键 %s（只允许 %s）"
                                 % (sorted(unknown), list(self.stat_keys())))
            missing = set(self.stat_keys()) - set(stats)
            if missing:
                raise ValueError("统计量缺少键 %s" % sorted(missing))

            entry_normal_sum = torch.as_tensor(stats["normal_sum"], dtype=torch.float32,
                                               device=device).reshape(-1)
            if entry_normal_sum.numel() != self.embedding_dim:
                raise ValueError("normal_sum 维度应为 %d，实际 %d"
                                 % (self.embedding_dim, entry_normal_sum.numel()))
            entry_slot_sum = torch.as_tensor(stats["fault_slot_sum"], dtype=torch.float32,
                                             device=device)
            if entry_slot_sum.shape != (self.num_fault_prototypes, self.embedding_dim):
                raise ValueError("fault_slot_sum 形状应为 [%d, %d]，实际 %s"
                                 % (self.num_fault_prototypes, self.embedding_dim,
                                    tuple(entry_slot_sum.shape)))
            entry_slot_count = torch.as_tensor(stats["fault_slot_count"], dtype=torch.float32,
                                               device=device).reshape(-1)
            if entry_slot_count.numel() != self.num_fault_prototypes:
                raise ValueError("fault_slot_count 长度应为 %d，实际 %d"
                                 % (self.num_fault_prototypes, entry_slot_count.numel()))

            count = float(torch.as_tensor(stats["normal_count"], dtype=torch.float32).item())
            if count < 0:
                raise ValueError("normal_count 不能为负，收到 %s" % count)
            # 上行的已经是加权和 S_i 与权重 N_i，服务器只需累加再相除（不能再乘一次权重）
            normal_sum = normal_sum + entry_normal_sum
            normal_count += count
            slot_sum = slot_sum + entry_slot_sum
            slot_count = slot_count + entry_slot_count

        updated = {"normal": False, "fault_slots": [], "empty_fault_slots": []}
        if normal_count > 0:
            self.normal_prototype.copy_(normal_sum / normal_count)
            self.normal_weight.fill_(normal_count)
            self.normal_filled.fill_(True)
            updated["normal"] = True

        for slot in range(self.num_fault_prototypes):
            if float(slot_count[slot].item()) <= 0:
                updated["empty_fault_slots"].append(slot)   # 空 slot 保留旧值
                continue
            self.fault_prototypes[slot].copy_(slot_sum[slot] / slot_count[slot])
            self.fault_weights[slot].copy_(slot_count[slot])
            self.fault_filled[slot] = True
            updated["fault_slots"].append(slot)
        return updated

    def state(self):
        return {
            "embedding_dim": self.embedding_dim,
            "num_fault_prototypes": self.num_fault_prototypes,
            "temperature": self.temperature,
            "diagnostics": self.diagnostics(),
        }


# ------------------------------------------------------------------ 损失助手
def prototype_match_loss(shared_class_means, class_indices, class_counts, projection, bank):
    """$\\mathcal L_{match}$：fine 类共享均值与公共原型的距离（按类样本数加权）。

    ``shared_class_means`` 的第 $r$ 行对应本地 fine 类 ``class_indices[r]``；调用方
    **只传本轮实际出现的类**，缺席的类直接不参与，不用零向量代替。正常类匹配 $p_N$，
    故障类匹配软组合 $\\sum_m a_{c,m}p_F^m$。
    """
    if not bank.has_normal:
        raise RuntimeError("正常原型还没有初始化，无法计算 prototype match loss")
    means = torch.as_tensor(shared_class_means, dtype=torch.float32)
    if means.dim() == 1:
        means = means.unsqueeze(0)
    if means.shape[0] == 0:
        raise ValueError("没有任何 fine 类参与 prototype match loss")
    if means.shape[1] != bank.embedding_dim:
        raise ValueError("类均值维度应为 %d，实际 %d" % (bank.embedding_dim, means.shape[1]))

    indices = torch.as_tensor(class_indices).long().reshape(-1)
    counts = torch.as_tensor(class_counts, dtype=torch.float32).reshape(-1)
    if indices.numel() != means.shape[0] or counts.numel() != means.shape[0]:
        raise ValueError("class_indices/class_counts 长度必须与类均值行数 %d 一致（实际 %d/%d）"
                         % (means.shape[0], indices.numel(), counts.numel()))
    if float(counts.sum().item()) <= 0:
        raise ValueError("类样本数之和必须为正")

    coarse = torch.tensor([projection.coarse_label(int(value)) for value in indices.tolist()],
                          dtype=torch.long)
    weight = counts / counts.sum()

    normal_rows = coarse == COARSE_NORMAL
    fault_rows = coarse == COARSE_FAULT
    loss = means.new_zeros(())
    if bool(normal_rows.any()):
        target = bank.normal_prototype.to(means.device).unsqueeze(0)
        distance = ((means[normal_rows] - target) ** 2).sum(dim=1)
        loss = loss + (weight[normal_rows] * distance).sum()
    if bool(fault_rows.any()):
        composed = bank.soft_compose(means[fault_rows])
        distance = ((means[fault_rows] - composed) ** 2).sum(dim=1)
        loss = loss + (weight[fault_rows] * distance).sum()
    return loss


def residual_budget_loss(private_embeddings, residual_budget):
    """$\\mathcal L_{res}=\\mathbb E_x[\\max(0,\\|z_i^p(x)\\|-\\rho)]^2$（样本级预算）。

    用样本级范数而不是类均值，避免正负残差在类均值里相互抵消而看起来"很小"。
    """
    budget = float(residual_budget)
    if budget < 0:
        raise ValueError("residual_budget 不能为负，收到 %s" % residual_budget)
    embeddings = torch.as_tensor(private_embeddings, dtype=torch.float32)
    if embeddings.dim() == 1:
        embeddings = embeddings.unsqueeze(0)
    if embeddings.numel() == 0:
        return embeddings.new_zeros(())
    norms = embeddings.norm(dim=1)
    excess = torch.clamp(norms - budget, min=0.0)
    return (excess ** 2).mean()


# ------------------------------------------- 客户端：上行 slot 统计量（C2）
def collect_slot_stats(embed_fn, train_loader, bank, projection):
    """按 fine 类在本地聚合并汇总成固定形状的父语义/slot 统计量。

    ``embed_fn(batch) -> (shared_embedding, private_embedding)``，两个张量都是 ``[B, D]``。
    返回的字典只含 :meth:`PrototypeBank.stat_keys` 里的四个键，形状与本地 $K_i$ 无关，
    不含逐 fine 类向量、类别名或类别数量——服务器侧不需要、也不能知道这些。
    """
    device = bank.normal_prototype.device
    dim = bank.embedding_dim
    num_classes = projection.num_classes
    class_sum = torch.zeros(num_classes, dim, device=device)
    class_count = torch.zeros(num_classes, device=device)

    for batch in train_loader:
        shared, _private = embed_fn(batch)
        shared = torch.as_tensor(shared, dtype=torch.float32, device=device)
        labels = batch[1].reshape(-1).long().to(device)
        if shared.shape[0] != labels.shape[0]:
            raise ValueError("共享表征的样本数 %d 与标签数 %d 不一致"
                             % (shared.shape[0], labels.shape[0]))
        class_sum.index_add_(0, labels, shared)
        class_count.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float32))

    present = [c for c in range(num_classes) if float(class_count[c].item()) > 0]
    if not present:
        raise RuntimeError("TRAIN 里没有任何样本，无法生成 slot 统计量")
    means = dict((c, class_sum[c] / class_count[c]) for c in present)

    stats = {
        "normal_sum": torch.zeros(dim, device=device),
        "normal_count": torch.zeros((), device=device),
        "fault_slot_sum": torch.zeros(bank.num_fault_prototypes, dim, device=device),
        "fault_slot_count": torch.zeros(bank.num_fault_prototypes, device=device),
    }

    if projection.normal_index in means:
        count = class_count[projection.normal_index]
        stats["normal_sum"] = means[projection.normal_index] * count
        stats["normal_count"] = count

    fault_classes = [c for c in projection.fault_class_indices if c in means]
    if fault_classes:
        fault_means = torch.stack([means[c] for c in fault_classes], dim=0)
        assignment = bank.assign_fault(fault_means)          # [C_F, M]
        counts = torch.stack([class_count[c] for c in fault_classes], dim=0)  # [C_F]
        weighted = assignment * counts.unsqueeze(1)          # n_c * a_{c,m}
        stats["fault_slot_sum"] = weighted.t() @ fault_means  # [M, D]
        stats["fault_slot_count"] = weighted.sum(dim=0)       # [M]
    return stats


def detach_stats(stats):
    """把统计量搬到 CPU 并 detach，便于上行序列化。"""
    return dict((key, torch.as_tensor(value).detach().cpu().clone())
                for key, value in stats.items())


def check_stat_shapes(stats, bank):
    """上传前自检：键、形状与有限性。服务器端也可以做同样的检查。"""
    unknown = set(stats) - set(PrototypeBank.stat_keys())
    if unknown:
        raise ValueError("统计量含不允许的键 %s" % sorted(unknown))
    expected = {
        "normal_sum": (bank.embedding_dim,),
        "fault_slot_sum": (bank.num_fault_prototypes, bank.embedding_dim),
        "fault_slot_count": (bank.num_fault_prototypes,),
    }
    for key, shape in expected.items():
        actual = tuple(torch.as_tensor(stats[key]).shape)
        if actual != shape:
            raise ValueError("%s 形状应为 %s，实际 %s" % (key, shape, actual))
        if not bool(torch.isfinite(torch.as_tensor(stats[key], dtype=torch.float32)).all()):
            raise ValueError("%s 含非有限值" % key)
    count = torch.as_tensor(stats["normal_count"], dtype=torch.float32)
    if count.numel() != 1 or not bool(torch.isfinite(count).all()) or float(count) < 0:
        raise ValueError("normal_count 必须是非负标量，实际 %s" % count)
    return True


def make_state_summary(bank, projection):
    """写入日志/配置的只读摘要（不含任何样本级或逐类信息）。"""
    return {
        "projection": projection.state(),
        "prototypes": bank.state(),
        "stats_keys": list(PrototypeBank.stat_keys()),
        "spec": "FEDCOSP_METHOD_SPEC.md §4 M1/M2",
        "tbd": ["fault_prototypes(M)", "prototype_temperature", "residual_budget",
                "loss_weights", "topology_anchor"],
    }


def is_finite(value):
    """小工具：日志里判断标量是否有限。"""
    return isinstance(value, float) and math.isfinite(value)
