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

两条尺度/协议约定（写进代码而不是靠口头约定）：

1. **原型一律是单位范数**。服务器按 $\\sum_i S_{i,m}/\\sum_i N_{i,m}$ 求出加权均值后立刻
   归一化，$p_N$ 与 $\\mathcal P_F$ 都是方向锚点；更新前的范数记录在
   ``pre_normalization_norms`` 里备查。与之一致的匹配口径是 :data:`MATCH_CONVENTION`
   （``cosine_direction``）：$\\mathcal L_{match}$ 先把类均值与软组合归一化再比较，
   因此**同一方向、不同模长得到相同损失**，不隐含任何尺度约束。要让尺度参与匹配必须另立
   一项并做消融。
2. **上行/公开摘要不含本地类别体系**。能上行的是 :func:`make_public_summary`（维度、slot
   数、温度、诊断量），含 ``class_names`` 的 :func:`make_local_summary` 只能留在客户端。
"""

import math

import torch
import torch.nn as nn

# 父语义的约定下标：0 = Normal，1 = Fault（与 data_provider 的 semantic_map 一致）
COARSE_NORMAL = 0
COARSE_FAULT = 1
COARSE_CLASSES = 2

# 故障原型的初始化策略。规范把"初始化方式"列为待定项，所以这里要求显式选择并记录：
# * orthogonal_seeded：固定种子生成 M 个单位正交方向，可复现且非对称，无需数据；
# * lazy：留空，必须由调用方显式 bootstrap_from_means()。
INIT_STRATEGIES = ("orthogonal_seeded", "lazy")

# 判定"正常类"的类名（大小写不敏感）。用于交叉校验 normal_local_index，
# 避免把"本地下标 0 一定是 normal"当成默认假设。
NORMAL_CLASS_NAMES = frozenset(["normal", "healthy", "health"])


def _require_number(value, name):
    """把配置里的数值取出来；``None`` / ``"TBD"`` / 非数值一律明确报错。

    spec §8 要求 TBD 不得被隐式默认值替代，所以未填写的配置必须在这里就停下，
    而不是退化成某个"看起来合理"的数。
    """
    if value is None or (isinstance(value, str) and value.strip().upper() == "TBD"):
        raise ValueError("%s 仍未确定（TBD）：必须在实验前固定并记录选择依据" % name)
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError("%s 必须是数值，收到 %r" % (name, value))


def _finite_scalar(value, name, minimum=None, maximum=None):
    """校验一个标量超参数：必须是有限实数，并落在给定闭区间内。

    NaN/Inf 不能静默通过：`NaN` 会让以它为预算的损失变成 NaN，`Inf` 会让损失恒为 0；
    阈值比较遇到 NaN 恒为 False，于是"坍塌断言"会悄悄通过。
    """
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("%s 必须是有限实数，收到 %r" % (name, value))
    if minimum is not None and number < float(minimum):
        raise ValueError("%s 不能小于 %s，收到 %r" % (name, minimum, value))
    if maximum is not None and number > float(maximum):
        raise ValueError("%s 不能大于 %s，收到 %r" % (name, maximum, value))
    return number


def _finite_norm(tensor, what, dim=None, keepdim=False):
    """用 **float64** 计算范数并要求结果有限。

    逐元素有限**不等于**范数有限：`[3e38, 3e38]` 的每个元素都在 float32 范围内，但它的
    float32 范数会溢出成 Inf，随后 `mean / Inf` 会把原型写成零向量。所以范数一律在
    float64 下算，并且这里就直接拒绝非有限结果。
    """
    values = torch.as_tensor(tensor, dtype=torch.float64)
    norm = values.norm(dim=dim, keepdim=keepdim) if dim is not None else values.norm()
    if not bool(torch.isfinite(norm).all()):
        raise ValueError("%s 的范数非有限（逐元素有限也可能溢出）" % what)
    return norm


def _unit_norm(vector, what):
    """归一化到单位范数；范数非有限或为 0 时报错，绝不写出零向量。"""
    tensor = torch.as_tensor(vector, dtype=torch.float32).reshape(-1)
    norm = float(_finite_norm(tensor, what).item())
    if norm <= 0.0:
        raise ValueError("%s 的范数为 %s，无法归一化" % (what, norm))
    return tensor / norm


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

    * **初始化**：故障原型按 ``init_strategy`` 初始化。默认 ``orthogonal_seeded`` 用固定
      种子生成 $M$ 个单位正交方向——非对称、可复现，冷启动即可做软分配；``lazy`` 保持为
      空，需要调用方先显式 :meth:`bootstrap_from_means`。正常原型 $p_N$ 一律等服务器第一次
      统计更新给出方向。
    * **尺度**：原型一律是单位范数方向锚点（见模块文档的尺度约定）。
    * **空 slot 规则**：本轮累计权重为 0 的 slot 保留旧值，并在更新结果里记为
      ``empty_fault_slots``；方向退化（加权均值为零向量）的 slot 记为
      ``degenerate_fault_slots`` 并保留旧值。
    * **初始化 ≠ 有效**：``initialized_slots`` 只说明"有方向"，正交冷启动后即为 $M$；
      真实有效原型要用 :meth:`supported_slots` 按累计权重阈值统计。
    * 第一版公共原型只作为客户端损失的锚点，**不通过客户端反向传播更新**，所以它注册为
      buffer 而不是可训练参数。
    """

    def __init__(self, embedding_dim, num_fault_prototypes, temperature,
                 init_strategy="orthogonal_seeded", init_seed=0):
        super(PrototypeBank, self).__init__()
        self.embedding_dim = int(embedding_dim)
        self.num_fault_prototypes = int(num_fault_prototypes)
        # temperature 是 spec 里明确标记 TBD 的量，必须是调用方传入的具体值
        self.temperature = _finite_scalar(temperature, "temperature")
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim 必须为正，收到 %s" % embedding_dim)
        if self.num_fault_prototypes <= 0:
            raise ValueError("num_fault_prototypes 必须为正，收到 %s" % num_fault_prototypes)
        if self.temperature <= 0:
            raise ValueError("temperature 必须为正的有限数，收到 %s" % temperature)

        if init_strategy not in INIT_STRATEGIES:
            raise ValueError("init_strategy 必须是 %s 之一，收到 %r"
                             % (sorted(INIT_STRATEGIES), init_strategy))
        self.init_strategy = str(init_strategy)
        self.init_seed = int(init_seed)
        if self.init_strategy == "orthogonal_seeded" \
                and self.num_fault_prototypes > self.embedding_dim:
            raise ValueError("故障原型数 %d 超过 embedding 维度 %d，无法正交初始化"
                             % (self.num_fault_prototypes, self.embedding_dim))

        self.register_buffer("normal_prototype", torch.zeros(self.embedding_dim))
        self.register_buffer("fault_prototypes",
                             torch.zeros(self.num_fault_prototypes, self.embedding_dim))
        self.register_buffer("normal_filled", torch.zeros(1, dtype=torch.bool))
        self.register_buffer("fault_filled",
                             torch.zeros(self.num_fault_prototypes, dtype=torch.bool))
        # 累计权重只用于诊断（占用率/有效 slot 数），不参与前向
        self.register_buffer("normal_weight", torch.zeros(1))
        self.register_buffer("fault_weights", torch.zeros(self.num_fault_prototypes))
        # 本轮支持量：每次 update_from_stats 先清零再写入，与上面的累计量区分开
        self.register_buffer("normal_last_round_weight", torch.zeros(1))
        self.register_buffer("last_round_weights", torch.zeros(self.num_fault_prototypes))
        self._initialize_fault_prototypes()

    # -------------------------------------------------------------- 冷启动初始化
    def _initialize_fault_prototypes(self):
        """故障原型的**非对称**初始化，避免第一个 softmax 在所有 slot 上均匀分配。

        全空或全同的初始化会让 $a_{c,m}$ 对每个 slot 完全相同，于是第一轮统计把同一个
        加权均值写进所有 slot，之后永远不会分开（真实发生过的坍塌）。因此：

        * ``orthogonal_seeded``：用固定 ``init_seed`` 生成 $M$ 个单位正交方向。
          完全可复现、两两余弦为 0，不依赖任何数据，也不需要"先有原型才能收集统计量"
          的鸡生蛋循环；
        * ``lazy``：保持为空，需要调用方先显式 :meth:`bootstrap_from_means`。

        注意：故障原型是**方向锚点**，正常原型 $p_N$ 不在这里初始化——它的方向由服务器
        第一次统计更新给出，在此之前 :meth:`prototype_match_loss` 会拒绝计算。
        """
        if self.init_strategy == "lazy":
            return
        generator = torch.Generator().manual_seed(self.init_seed)
        raw = torch.randn(self.num_fault_prototypes, self.embedding_dim,
                          generator=generator, dtype=torch.float32)
        # QR 得到正交基：列正交 -> 行之间两两余弦为 0
        ortho, _ = torch.linalg.qr(raw.t())
        prototypes = ortho.t().contiguous()
        with torch.no_grad():
            self.fault_prototypes.copy_(prototypes)
            self.fault_filled.fill_(True)

    def bootstrap_from_means(self, fault_class_means, strategy="round_robin"):
        """用本客户端的故障类均值做**数据驱动**的初始化（可选路径）。

        ``round_robin`` 按类下标顺序把不同的类均值轮转分给 slot，并把同一 slot 内的均值
        归一化后写回。类别数少于 slot 数时只填前几个 slot，其余留空——**不复制同一个向量**，
        因此不会人为制造坍塌。这是一条明确的初始化规则，是否采用必须在实验前固定并记录。
        """
        if strategy != "round_robin":
            raise ValueError("目前只实现 round_robin 初始化，收到 %r" % strategy)
        means = torch.as_tensor(fault_class_means, dtype=torch.float32)
        if means.dim() == 1:
            means = means.unsqueeze(0)
        if means.dim() != 2 or means.shape[1] != self.embedding_dim:
            raise ValueError("故障类均值形状应为 [C_F, %d]，实际 %s"
                             % (self.embedding_dim, tuple(means.shape)))
        if means.shape[0] == 0:
            raise ValueError("没有可用的故障类均值")
        grouped = [[] for _ in range(self.num_fault_prototypes)]
        for row in range(means.shape[0]):
            grouped[row % self.num_fault_prototypes].append(means[row])
        with torch.no_grad():
            for slot, rows in enumerate(grouped):
                if not rows:
                    continue
                prototype = torch.stack(rows, dim=0).mean(dim=0)
                prototype = _unit_norm(prototype, "bootstrap slot %d" % slot)
                self.fault_prototypes[slot].copy_(prototype)
                self.fault_filled[slot] = True

    # ------------------------------------------------------------------ 状态
    def _filled_fault_mask(self):
        return self.fault_filled

    @property
    def has_normal(self):
        return bool(self.normal_filled.item())

    def initialized_slots(self):
        """**已初始化**（有方向）的 slot 数。正交冷启动后即为 $M$，不代表有数据支持。"""
        return int(self.fault_filled.sum().item())

    def supported_slots(self, min_weight):
        """**跨轮累计**支持量不低于 ``min_weight`` 的 slot 数。

        阈值必须在实验前固定，所以这里没有默认值；它和 :meth:`initialized_slots` 是两件事，
        正交初始化会让前者等于 $M$ 而后者可能仍是 0。
        """
        weight = _finite_scalar(min_weight, "min_weight", minimum=0.0)
        return int((self.fault_weights >= weight).sum().item())

    def recently_supported_slots(self, min_weight):
        """**本轮**支持量不低于 ``min_weight`` 的 slot 数（与累计口径区分开）。"""
        weight = _finite_scalar(min_weight, "min_weight", minimum=0.0)
        return int((self.last_round_weights >= weight).sum().item())

    def max_pairwise_cosine(self):
        """已初始化故障原型之间的最大两两余弦；不足两个时返回 ``None``。"""
        filled = self._filled_fault_mask()
        ones = self.fault_prototypes[filled]
        if ones.shape[0] < 2:
            return None
        unit = torch.nn.functional.normalize(ones, dim=1)
        similarity = unit @ unit.t()
        mask = ~torch.eye(ones.shape[0], dtype=torch.bool)
        return float(similarity[mask].max().item())

    def assert_diverse(self, max_pairwise_cosine):
        """坍塌断言：两两余弦超过给定阈值就报错。

        阈值必须在实验前固定，因此**没有默认值**，并且必须是 $[-1,1]$ 内的有限数——
        传 NaN 时 `value > NaN` 恒为 False，断言会悄悄通过。
        """
        threshold = _finite_scalar(max_pairwise_cosine, "max_pairwise_cosine",
                                   minimum=-1.0, maximum=1.0)
        value = self.max_pairwise_cosine()
        if value is None:
            raise RuntimeError("已初始化的故障原型不足两个，无法判断多样性")
        if value > threshold:
            raise AssertionError(
                "故障原型坍塌：最大两两余弦 %.4f 超过阈值 %.4f（已初始化 slot=%d）"
                % (value, threshold, self.initialized_slots()))
        return True

    def diagnostics(self, min_slot_weight=None):
        """初始化/支持情况、两两余弦相似度与范数（供服务器侧记录）。

        ``min_slot_weight`` 只在调用方给出时才计算 ``supported_slots``——"有效原型"必须
        按累计权重阈值定义，阈值是实验前固定的量，因此没有默认值。

        ``slot_share`` 是**单个 slot 占总权重的最大比例**（0.5 表示两个 slot 各半，1.0 表示
        所有故障质量都压在一个 slot 上）。它是判断"M>1 是否真的用上了多个 slot"的关键指标：
        只看 macro-F1 无法区分"多原型有效"与"多原型坍缩成单原型"。
        """
        filled = self._filled_fault_mask()
        ones = self.fault_prototypes[filled]
        pairwise = None
        if ones.shape[0] >= 2:
            unit = torch.nn.functional.normalize(ones, dim=1)
            pairwise = (unit @ unit.t()).tolist()
        weights = self.fault_weights
        total = float(weights.sum().item())
        slot_share = float(weights.max().item()) / total if total > 0 else None
        report = {
            "normal_filled": self.has_normal,
            "initialized_slots": self.initialized_slots(),
            "uninitialized_slots": int((~filled).sum().item()),
            "fault_slot_weights": self.fault_weights.tolist(),
            "fault_slot_last_round_weights": self.last_round_weights.tolist(),
            "normal_weight": float(self.normal_weight.item()),
            "normal_last_round_weight": float(self.normal_last_round_weight.item()),
            "normal_norm": float(self.normal_prototype.norm().item()),
            "fault_norms": [float(value) for value in self.fault_prototypes.norm(dim=1).tolist()],
            "fault_pairwise_cosine": pairwise,
            "max_pairwise_cosine": self.max_pairwise_cosine(),
            "slot_share": slot_share,
            "init_strategy": self.init_strategy,
            "init_seed": self.init_seed,
        }
        if min_slot_weight is not None:
            report["supported_slots"] = self.supported_slots(min_slot_weight)
            report["recently_supported_slots"] = self.recently_supported_slots(min_slot_weight)
            report["min_slot_weight"] = _finite_scalar(min_slot_weight, "min_slot_weight",
                                                       minimum=0.0)
        return report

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
        $\\sum_i S_{i,m}/\\sum_i N_{i,m}$（加权均值）**并归一化到单位范数**——原型的尺度
        约定见模块文档；每个客户端的统计量在累加前都做一次完整校验（键、形状、有限性、
        权重非负、**零权重不得携带非零加权和**），服务器不信任客户端送来的数值。
        """
        if not stats_list:
            raise ValueError("没有收到任何统计量")
        device = self.normal_prototype.device
        # 累加一律在 float64 下进行：float32 里多个合法客户端之和可能溢出成 Inf，
        # 那样 mean/Inf 会把原型写成零向量（曾经真实发生过）。
        normal_sum = torch.zeros(self.embedding_dim, dtype=torch.float64, device=device)
        normal_count = 0.0
        slot_sum = torch.zeros(self.num_fault_prototypes, self.embedding_dim,
                               dtype=torch.float64, device=device)
        slot_count = torch.zeros(self.num_fault_prototypes, dtype=torch.float64, device=device)

        # 统计量只用于更新 buffer：整段在 no_grad 下进行，避免把客户端训练图带进服务器状态
        with torch.no_grad():
            for stats in stats_list:
                # 服务器侧独立校验（不依赖客户端自检）：NaN/Inf/负权重一律拒绝
                check_stat_shapes(stats, self)
                entry_normal_sum = torch.as_tensor(stats["normal_sum"], dtype=torch.float32,
                                                   device=device).reshape(-1)
                entry_slot_sum = torch.as_tensor(stats["fault_slot_sum"], dtype=torch.float32,
                                                 device=device)
                entry_slot_count = torch.as_tensor(stats["fault_slot_count"],
                                                   dtype=torch.float32,
                                                   device=device).reshape(-1)
                count = float(torch.as_tensor(stats["normal_count"],
                                              dtype=torch.float32).item())
                # 上行的已经是加权和 S_i 与权重 N_i，服务器只累加再相除（不能再乘一次权重）。
                # 再按权重掩一次：权重为 0 的 slot 既不进分子也不进分母，
                # 即使上游校验被绕过，零权重也带不动原型。
                normal_mask = 1.0 if count > 0 else 0.0
                normal_sum = normal_sum + entry_normal_sum.detach().to(torch.float64) * normal_mask
                normal_count += count
                slot_mask = (entry_slot_count.detach() > 0).to(entry_slot_sum.dtype)
                slot_sum = slot_sum + (entry_slot_sum.detach()
                                       * slot_mask.unsqueeze(1)).to(torch.float64)
                slot_count = slot_count + entry_slot_count.detach().to(torch.float64)

            updated = {"normal": False, "fault_slots": [], "empty_fault_slots": [],
                       "degenerate_fault_slots": [], "pre_normalization_norms": {}}
            # 权重语义（两种都记录，避免"介于累计与本轮之间"的歧义）：
            #   *_weight        —— 跨轮**累计**支持量，用 add_ 累加；
            #   *_last_round_weight —— **本轮**支持量，每次更新先清零再写入。
            self.normal_last_round_weight.zero_()
            self.last_round_weights.zero_()

            if normal_count > 0:
                # 累加后的和同样要查范数（纯防御：float64 下正常输入不会溢出）
                total_norm = float(_finite_norm(normal_sum, "累加后的 normal_sum").item())
                if total_norm <= 0.0:
                    updated["degenerate_fault_slots"].append("normal")
                else:
                    # 直接用"和"的方向写原型（与 均值/‖均值‖ 等价，少一次除法）；
                    # 写回 float32 buffer 时只保留方向，尺度由单位范数约定保证
                    self.normal_prototype.copy_(
                        (normal_sum / total_norm).to(self.normal_prototype.dtype))
                    self.normal_weight.add_(normal_count)
                    self.normal_last_round_weight.fill_(normal_count)
                    self.normal_filled.fill_(True)
                    updated["normal"] = True
                    updated["pre_normalization_norms"]["normal"] = total_norm / normal_count

            for slot in range(self.num_fault_prototypes):
                if float(slot_count[slot].item()) <= 0:
                    updated["empty_fault_slots"].append(slot)   # 空 slot 保留旧值
                    continue
                slot_norm = float(_finite_norm(slot_sum[slot],
                                               "累加后的 fault_slot_sum[%d]" % slot).item())
                if slot_norm <= 0.0:                                # 方向退化，保留旧值
                    updated["degenerate_fault_slots"].append(slot)
                    continue
                self.fault_prototypes[slot].copy_(
                    (slot_sum[slot] / slot_norm).to(self.fault_prototypes.dtype))
                self.fault_weights[slot].add_(slot_count[slot])
                self.last_round_weights[slot].copy_(slot_count[slot])
                self.fault_filled[slot] = True
                updated["fault_slots"].append(slot)
                updated["pre_normalization_norms"][str(slot)] = \
                    slot_norm / float(slot_count[slot].item())

            # 更新后一次性记录多样性，坍塌由调用方按预先固定的阈值判定
            updated["max_pairwise_cosine"] = self.max_pairwise_cosine()
            updated["initialized_slots"] = self.initialized_slots()
        return updated

    def state(self):
        """可公开的原型库描述：**不含任何客户端类别信息**。"""
        return {
            "embedding_dim": self.embedding_dim,
            "num_fault_prototypes": self.num_fault_prototypes,
            "temperature": self.temperature,
            "normalization": "unit_norm",
            "init_strategy": self.init_strategy,
            "init_seed": self.init_seed,
            "diagnostics": self.diagnostics(),
        }


# ------------------------------------------------------------------ 损失助手
# $\mathcal L_{match}$ 的匹配口径。公共原型是**单位范数方向锚点**，所以这里采用
# cosine_direction：先把类均值与软组合各自归一化到单位范数，再算欧氏距离。
# 于是同一方向、不同模长的类均值得到完全相同的损失（尺度不参与匹配）。
# 若之后要让尺度也参与匹配，必须另立一项并做消融，不能悄悄改回未归一化的欧氏距离。
MATCH_CONVENTION = "cosine_direction"


def _direction(tensor, what):
    """归一化到单位范数（方向）；范数非有限或有零向量都直接报错。

    在 float64 下归一化：极大但逐元素有限的类均值在 float32 里求范数会溢出成 Inf，
    `v / Inf` 会静默变成**零方向**，方向匹配就失去了意义。
    """
    values = torch.as_tensor(tensor, dtype=torch.float64)
    norm = _finite_norm(values, what, dim=1, keepdim=True)
    if bool((norm <= 0).any()):
        raise ValueError("%s 里有零向量，无法做方向匹配" % what)
    return (values / norm).to(torch.as_tensor(tensor).dtype)


def prototype_match_loss(shared_class_means, class_indices, class_counts, projection, bank):
    """$\\mathcal L_{match}$：fine 类共享均值与公共原型的**方向**距离（按类样本数加权）。

    ``shared_class_means`` 的第 $r$ 行对应本地 fine 类 ``class_indices[r]``；调用方
    **只传本轮实际出现的类**，缺席的类直接不参与，不用零向量代替。正常类匹配 $p_N$，
    故障类匹配软组合 $\\sum_m a_{c,m}p_F^m$。

    匹配口径见 :data:`MATCH_CONVENTION`（``cosine_direction``）：两边都归一化后比较方向，
    因此**不约束表征模长**——同一方向、模长 1/2/10 的类均值得到同一个损失，不会像未归一化的
    欧氏距离那样顺带把 $\\|q\\|$ 拉向 1。代价是尺度信息被丢弃；要让尺度重新参与必须另立一项。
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
    if not bool(torch.isfinite(means).all()):
        raise ValueError("类均值含非有限值")

    device = means.device
    # 下标、计数、coarse 掩码全部显式放到 means 所在设备：计数常由 Python 列表/CPU 张量构造，
    # 训练时 means 在 CUDA 上，不搬会直接设备冲突。
    indices = torch.as_tensor(class_indices, dtype=torch.long, device=device).reshape(-1)
    counts = torch.as_tensor(class_counts, dtype=torch.float32, device=device).reshape(-1)
    if indices.numel() != means.shape[0] or counts.numel() != means.shape[0]:
        raise ValueError("class_indices/class_counts 长度必须与类均值行数 %d 一致（实际 %d/%d）"
                         % (means.shape[0], indices.numel(), counts.numel()))
    if not bool(torch.isfinite(counts).all()):
        raise ValueError("class_counts 含非有限值")
    if bool((counts < 0).any()):
        raise ValueError("class_counts 不能为负，实际 %s" % counts.tolist())
    if float(counts.sum().item()) <= 0:
        raise ValueError("类样本数之和必须为正")

    coarse = torch.tensor([projection.coarse_label(int(value)) for value in indices.tolist()],
                          dtype=torch.long, device=device)
    weight = counts / counts.sum()

    normal_rows = coarse == COARSE_NORMAL
    fault_rows = coarse == COARSE_FAULT
    loss = means.new_zeros(())
    if bool(normal_rows.any()):
        target = bank.normal_prototype.to(device).unsqueeze(0)
        distance = ((_direction(means[normal_rows], "正常类均值")
                     - _direction(target.to(means.dtype), "正常原型")) ** 2).sum(dim=1)
        loss = loss + (weight[normal_rows] * distance).sum()
    if bool(fault_rows.any()):
        composed = bank.soft_compose(means[fault_rows])
        distance = ((_direction(means[fault_rows], "故障类均值")
                     - _direction(composed, "故障软组合")) ** 2).sum(dim=1)
        loss = loss + (weight[fault_rows] * distance).sum()
    return loss


def class_means(embeddings, labels, num_classes):
    """按 fine 类求均值：返回 ``(means [C_present, D], class_indices, counts)``。

    只返回**本批实际出现**的类（spec §5.2：mini-batch 内缺失的 fine 类不构造伪原型）。
    """
    embeddings = torch.as_tensor(embeddings)
    labels = torch.as_tensor(labels).long().reshape(-1)
    if embeddings.dim() != 2 or embeddings.shape[0] != labels.shape[0]:
        raise ValueError("embedding 应为 [B, D] 且与标签数一致，实际 %s / %d"
                         % (tuple(embeddings.shape), labels.numel()))
    rows, indices, counts = [], [], []
    for index in range(int(num_classes)):
        mask = labels == index
        count = int(mask.sum().item())
        if count == 0:
            continue
        rows.append(embeddings[mask].mean(dim=0))
        indices.append(index)
        counts.append(count)
    if not rows:
        raise ValueError("本批没有任何可用类别")
    return torch.stack(rows, dim=0), indices, torch.tensor(counts, dtype=torch.float32,
                                                           device=embeddings.device)


def gram_matrix(representations):
    """类原型之间的**余弦** Gram 矩阵（尺度无关，与方向匹配口径一致）。"""
    unit = _direction(torch.as_tensor(representations, dtype=torch.float32), "关系矩阵输入")
    return unit @ unit.t()


def topology_anchor_from_loader(embed_fn, loader, num_classes, device=None):
    """用一次无梯度遍历生成本地关系锚点 $T_i\\in\\mathbb R^{K_i\\times K_i}$。

    $T_i$ 是"每个 fine 类的联合表示均值"之间的余弦 Gram，只由本客户端的 TRAIN 数据产生，
    属于**隐私侧**资产：永不上行，只存在本地/checkpoint 里（spec §4 M3）。

    联合表示取 **$[z^s,\\,z^p]$ 的拼接**而不是相加：$D_s$ 与 $D_p$ 允许不同（例如 128/64），
    相加在维度不等时无定义；拼接也与 fine head 实际消费的输入一致。

    缺失类（TRAIN 里没有样本的类）无法定义方向，其行列填 0 并记录；消费方
    （:func:`fedcosp_loss`）只会取"本批出现的类"构成的子矩阵，所以 0 行不会被用到。
    """
    sums = None
    counts = None
    with torch.no_grad():
        for batch in loader:
            shared, private = embed_fn(batch)
            shared = torch.as_tensor(shared, dtype=torch.float64)
            private = torch.as_tensor(private, dtype=torch.float64)
            if shared.shape[0] != private.shape[0]:
                raise ValueError("共享/私有表征的样本数不一致：%d vs %d"
                                 % (shared.shape[0], private.shape[0]))
            combined = torch.cat([shared, private], dim=1)
            labels = torch.as_tensor(batch[1]).reshape(-1).long()
            if combined.shape[0] != labels.shape[0]:
                raise ValueError("表征样本数 %d 与标签数 %d 不一致"
                                 % (combined.shape[0], labels.numel()))
            # 累加缓冲区必须跟随表征所在设备（GPU 上训练时表征在 cuda）
            if sums is None:
                sums = torch.zeros(int(num_classes), combined.shape[1], dtype=torch.float64,
                                   device=combined.device)
                counts = torch.zeros(int(num_classes), dtype=torch.float64,
                                     device=combined.device)
            if labels.device != combined.device:
                labels = labels.to(combined.device)
            sums.index_add_(0, labels, combined)
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float64))

    if sums is None:
        raise RuntimeError("TRAIN 没有任何样本，无法生成拓扑锚点")
    dim = int(num_classes)
    anchor = torch.zeros(dim, dim)
    present = [index for index in range(dim) if float(counts[index]) > 0]
    if len(present) < 2:
        raise ValueError("TRAIN 里只有 %d 个类，无法定义类间关系锚点" % len(present))
    means = torch.stack([sums[index] / counts[index] for index in present], dim=0)
    sub = gram_matrix(means.to(torch.float32)).to("cpu")     # 锚点常驻 CPU，用时再上设备
    index_tensor = torch.tensor(present, dtype=torch.long)
    anchor[index_tensor.unsqueeze(1), index_tensor.unsqueeze(0)] = sub
    return anchor, {"present_classes": present,
                    "num_classes": dim,
                    "missing_classes": [c for c in range(dim) if c not in present]}


def js_divergence(logits_a, probabilities_b, epsilon=1e-8):
    """两个分布之间的 Jensen–Shannon 散度（自然对数，取均值）。"""
    log_a = torch.log_softmax(logits_a, dim=1)
    a = log_a.exp()
    b = torch.as_tensor(probabilities_b, dtype=a.dtype, device=a.device)
    if a.shape != b.shape:
        raise ValueError("两个分布形状不一致：%s vs %s" % (tuple(a.shape), tuple(b.shape)))
    eps = _finite_scalar(epsilon, "epsilon", minimum=0.0)
    if eps <= 0:
        raise ValueError("epsilon 必须为正，收到 %s" % epsilon)
    b = b / b.sum(dim=1, keepdim=True).clamp_min(eps)
    middle = 0.5 * (a + b)
    log_middle = middle.clamp_min(eps).log()
    kl_a = (a * (log_a - log_middle)).sum(dim=1)
    kl_b = (b * (b.clamp_min(eps).log() - log_middle)).sum(dim=1)
    return 0.5 * (kl_a + kl_b).mean()


LOSS_TERMS = ("fine", "coarse", "match", "residual", "hierarchy", "topology")


def fedcosp_loss(outputs, local_y, projection, bank, weights, residual_budget,
                 semantic_y=None, topology_anchor=None):
    """FedCoSP 的联合损失（spec §4 M3 的总损失）。

    返回 ``(total, parts)``：``parts`` 里每一项都是可记录的标量，缺项的权重必须是 0。

    约定与检查：

    * ``weights`` 必须给全六个键（:data:`LOSS_TERMS`），全部有限且非负；
    * ``topology`` 项需要 ``topology_anchor``（本地 warm-up 快照或 EMA teacher，spec §10.4
      尚未定论），没有锚点却给了正权重会直接报错，而不是静默跳过；
    * ``match`` 项只对本批出现的类计算；本批只剩一个类时该项跳过（此时它本来就无定义）；
    * ``private_embedding`` **不进入 coarse head**，只用于 fine 分支、残差预算和关系矩阵。
    """
    if not isinstance(outputs, dict) or "fine_logits" not in outputs:
        raise ValueError("outputs 必须是模型返回的字典（含 fine_logits/coarse_logits/...）")
    missing = [key for key in ("shared_embedding", "private_embedding", "coarse_logits",
                               "fine_logits") if key not in outputs]
    if missing:
        raise ValueError("outputs 缺少 %s" % missing)
    if not isinstance(weights, dict) or set(weights) != set(LOSS_TERMS):
        raise ValueError("loss_weights 必须恰好给出 %s，收到 %s"
                         % (list(LOSS_TERMS), sorted(weights) if isinstance(weights, dict)
                            else type(weights)))
    weights = check_weights(weights)

    budget = _finite_scalar(_require_number(residual_budget, "residual_budget"),
                            "residual_budget", minimum=0.0)
    fine_logits = outputs["fine_logits"]
    coarse_logits = outputs["coarse_logits"]
    local_y = torch.as_tensor(local_y).long().reshape(-1).to(fine_logits.device)
    if local_y.numel() != fine_logits.shape[0]:
        raise ValueError("标签数 %d 与 fine_logits 的批大小 %d 不一致"
                         % (local_y.numel(), fine_logits.shape[0]))
    if int(local_y.max().item()) >= fine_logits.shape[1] or int(local_y.min().item()) < 0:
        raise ValueError("本地标签超出 [0, %d)" % fine_logits.shape[1])

    if semantic_y is None:
        semantic_y = projection.project_labels(local_y)
    semantic_y = torch.as_tensor(semantic_y).long().reshape(-1).to(coarse_logits.device)
    if semantic_y.numel() != coarse_logits.shape[0]:
        raise ValueError("coarse 标签数 %d 与 coarse_logits 的批大小 %d 不一致"
                         % (semantic_y.numel(), coarse_logits.shape[0]))

    parts = {}
    # 1) 本地细粒度分类（主任务）
    parts["fine"] = nn.functional.cross_entropy(fine_logits, local_y)
    # 2) 共享父语义分类
    parts["coarse"] = nn.functional.cross_entropy(coarse_logits, semantic_y)

    # 3) 原型匹配：只对本批出现的类计算；只剩一个类时该项无定义，跳过
    shared = outputs["shared_embedding"]
    means, indices, counts = class_means(shared, local_y, fine_logits.shape[1])
    if len(indices) >= 2 and bank.has_normal:
        parts["match"] = prototype_match_loss(means, indices, counts, projection, bank)
    else:
        parts["match"] = shared.new_zeros(())

    # 4) 样本级残差预算（防止正负残差在类均值里抵消）
    parts["residual"] = residual_budget_loss(outputs["private_embedding"], budget)

    # 5) 层级一致性：fine 概率经 P_i 投影回父语义后与 coarse head 保持一致
    fine_probabilities = torch.softmax(fine_logits, dim=1)
    projected = projection.project_fine_probabilities(fine_probabilities).to(coarse_logits.dtype)
    parts["hierarchy"] = js_divergence(coarse_logits, projected)

    # 6) 本地拓扑关系（里程碑 3）：需要锚点，且至少两个类才谈得上类间关系
    if weights["topology"] > 0:
        if topology_anchor is None:
            raise ValueError("loss_weights['topology'] > 0 但没有给 topology_anchor"
                             "（本地 warm-up 快照或 EMA teacher，spec §10.4）")
        anchor = torch.as_tensor(topology_anchor, dtype=torch.float32)
        expected = int(fine_logits.shape[1])
        if tuple(anchor.shape) != (expected, expected):
            raise ValueError("topology_anchor 应为完整的 [K_i, K_i] = [%d, %d]，实际 %s"
                             % (expected, expected, tuple(anchor.shape)))
        if len(indices) < 2:
            # 本批只有一个类：类间关系无定义，记 0（与 match 项同样的约定）
            parts["topology"] = shared.new_zeros(())
        else:
            # 与锚点一致：联合表示用 [z^s, z^p] 的**拼接**（$D_s$ 与 $D_p$ 允许不同）
            combined = torch.cat([shared, outputs["private_embedding"]], dim=1)
            combined_means = class_means(combined, local_y, expected)[0]
            current = gram_matrix(combined_means)
            # 锚点是 [K_i, K_i]，按**本批实际出现的类**取子矩阵再比较；
            # 不能直接比全矩阵，否则缺席的类会让形状对不上
            reference = anchor.to(device=current.device)[indices][:, indices]
            parts["topology"] = ((current - reference) ** 2).sum()
    else:
        parts["topology"] = shared.new_zeros(())

    total = None
    for name in LOSS_TERMS:
        term = parts[name] * weights[name]
        total = term if total is None else total + term
    for name in LOSS_TERMS:
        if not bool(torch.isfinite(parts[name].detach()).item()) and weights[name] > 0:
            raise ValueError("损失项 %s 不是有限值" % name)
    return total, dict((name, float(parts[name].detach().item())) for name in LOSS_TERMS)


def check_weights(weights):
    """校验（并返回）损失权重：必须给全六个键、已填写、有限且非负。"""
    if not isinstance(weights, dict) or set(weights) != set(LOSS_TERMS):
        raise ValueError("loss_weights 必须恰好给出 %s" % list(LOSS_TERMS))
    values = dict((name, _require_number(weights[name], "loss_weights[%s]" % name))
                  for name in LOSS_TERMS)
    return dict((name, _finite_scalar(values[name], "loss_weights[%s]" % name, minimum=0.0))
                for name in LOSS_TERMS)


def residual_budget_loss(private_embeddings, residual_budget):
    """$\\mathcal L_{res}=\\mathbb E_x[\\max(0,\\|z_i^p(x)\\|-\\rho)]^2$（样本级预算）。

    用样本级范数而不是类均值，避免正负残差在类均值里相互抵消而看起来"很小"。
    ``residual_budget`` 必须是有限非负数：NaN 会让整项损失变成 NaN，Inf 会让它恒为 0。
    """
    budget = _finite_scalar(residual_budget, "residual_budget", minimum=0.0)
    embeddings = torch.as_tensor(private_embeddings, dtype=torch.float32)
    if embeddings.dim() == 1:
        embeddings = embeddings.unsqueeze(0)
    if embeddings.numel() == 0:
        return embeddings.new_zeros(())
    # 范数在 float64 下算：float32 里 [3e38, 3e38] 这种逐元素有限的值范数会溢出成 Inf
    norms = _finite_norm(embeddings, "私有残差", dim=1)
    excess = torch.clamp(norms - budget, min=0.0)
    return (excess ** 2).mean().to(embeddings.dtype)


# ------------------------------------------- 客户端：上行 slot 统计量（C2）
def collect_slot_stats(embed_fn, train_loader, bank, projection, module):
    """按 fine 类在本地聚合并汇总成固定形状的父语义/slot 统计量。

    ``embed_fn(batch) -> (shared_embedding, private_embedding)``，两个张量都是 ``[B, D]``。
    ``module`` 是 ``embed_fn`` 用到的 ``nn.Module``（通常是模型本身），**必填**：
    ``torch.no_grad()`` 只切断计算图，既不会关闭 dropout，也不会阻止 BatchNorm 更新
    running 统计量。本函数会先 ``eval()`` 再遍历，结束后恢复原先的训练模式。

    返回的字典只含 :meth:`PrototypeBank.stat_keys` 里的四个键，形状与本地 $K_i$ 无关，
    不含逐 fine 类向量、类别名或类别数量——服务器侧不需要、也不能知道这些；全部张量
    已 ``detach``，不带 ``grad_fn``。
    """
    if not isinstance(module, torch.nn.Module):
        raise TypeError("module 必须是 nn.Module（用于切换/恢复 eval 模式），当前收到 %r"
                        % type(module))
    device = bank.normal_prototype.device
    dim = bank.embedding_dim
    num_classes = projection.num_classes
    class_sum = torch.zeros(num_classes, dim, device=device)
    class_count = torch.zeros(num_classes, device=device)

    was_training = bool(module.training)
    module.eval()
    try:
        # 统计遍历是**无梯度 + eval 模式**的：可训练表征不能把训练图带进上行统计量，
        # dropout / BN running 统计也不能因为这次遍历而被改动。
        with torch.no_grad():
            for batch in train_loader:
                shared, _private = embed_fn(batch)
                shared = torch.as_tensor(shared, dtype=torch.float32, device=device).detach()
                labels = batch[1].reshape(-1).long().to(device)
                if shared.shape[0] != labels.shape[0]:
                    raise ValueError("共享表征的样本数 %d 与标签数 %d 不一致"
                                     % (shared.shape[0], labels.shape[0]))
                class_sum.index_add_(0, labels, shared)
                class_count.index_add_(0, labels,
                                       torch.ones_like(labels, dtype=torch.float32))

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
    finally:
        # 无论遍历是否成功，都要把调用方模型恢复到原来的训练模式
        module.train(was_training)

    # 返回前再 detach 一次：即使调用方在有梯度的上下文里调用，上行张量也不带 grad_fn
    return dict((key, value.detach()) for key, value in stats.items())


def detach_stats(stats):
    """把统计量搬到 CPU 并 detach，便于上行序列化。"""
    return dict((key, torch.as_tensor(value).detach().cpu().clone())
                for key, value in stats.items())


def check_stat_shapes(stats, bank):
    """统计量契约校验：键、形状、**有限性**与**权重非负**。

    客户端在上传前调用，服务器在累加前也要独立调用一次（两个方向都不信任对方的数值）。
    拒绝 NaN/Inf 与负权重：NaN 权重会把原型直接写成 NaN，负权重会被误判成空 slot。
    """
    unknown = set(stats) - set(PrototypeBank.stat_keys())
    if unknown:
        raise ValueError("统计量含不允许的键 %s" % sorted(unknown))
    missing = set(PrototypeBank.stat_keys()) - set(stats)
    if missing:
        raise ValueError("统计量缺少键 %s" % sorted(missing))

    expected = {
        "normal_sum": (bank.embedding_dim,),
        "fault_slot_sum": (bank.num_fault_prototypes, bank.embedding_dim),
        "fault_slot_count": (bank.num_fault_prototypes,),
    }
    for key, shape in expected.items():
        value = torch.as_tensor(stats[key], dtype=torch.float32)
        if tuple(value.shape) != shape:
            raise ValueError("%s 形状应为 %s，实际 %s" % (key, shape, tuple(value.shape)))
        if not bool(torch.isfinite(value).all()):
            raise ValueError("%s 含非有限值" % key)

    count = torch.as_tensor(stats["normal_count"], dtype=torch.float32)
    if count.numel() != 1 or not bool(torch.isfinite(count).all()) or float(count) < 0:
        raise ValueError("normal_count 必须是非负有限标量，实际 %s" % count)
    slot_count = torch.as_tensor(stats["fault_slot_count"], dtype=torch.float32)
    if bool((slot_count < 0).any()):
        raise ValueError("fault_slot_count 不能为负，实际 %s" % slot_count.tolist())
    for key in ("normal_sum", "fault_slot_sum"):
        value = torch.as_tensor(stats[key], dtype=torch.float32)
        if not bool(torch.isfinite(value).all()):
            raise ValueError("%s 含非有限值" % key)

    # 零权重不得携带非零加权和：否则分子被污染而分母不变，单个客户端就能把原型拽走
    normal_sum = torch.as_tensor(stats["normal_sum"], dtype=torch.float32)
    if float(count) == 0.0 and float(normal_sum.norm().item()) != 0.0:
        raise ValueError("normal_count=0 但 normal_sum 的范数为 %.4f（零权重不能携带加权和）"
                         % float(normal_sum.norm().item()))
    zero_slots = torch.nonzero(slot_count == 0).reshape(-1)
    if zero_slots.numel():
        slot_sum = torch.as_tensor(stats["fault_slot_sum"], dtype=torch.float32)
        bad = [int(index) for index in zero_slots.tolist()
               if float(slot_sum[index].norm().item()) != 0.0]
        if bad:
            raise ValueError("fault_slot_count 为 0 但对应 slot %s 的加权和非零"
                             "（零权重不能携带加权和）" % bad)

    # 逐元素有限还不够：float32 范数可能溢出成 Inf，随后 mean/Inf 会把原型写成零向量
    _finite_norm(normal_sum, "normal_sum")
    slot_sum = torch.as_tensor(stats["fault_slot_sum"], dtype=torch.float32)
    for index in range(slot_sum.shape[0]):
        _finite_norm(slot_sum[index], "fault_slot_sum[%d]" % index)
    return True


def make_public_summary(bank):
    """**可以上行 / 写进服务器日志**的原型库摘要。

    只含维度、slot 数、温度、归一化约定、初始化策略与诊断量；**不含**任何客户端的
    ``class_names``、映射表或 $K_i$——本地类别体系不能出现在公开摘要里。
    """
    return {
        "prototypes": bank.state(),
        "stats_keys": list(PrototypeBank.stat_keys()),
        "match_convention": MATCH_CONVENTION,
        "spec": "FEDCOSP_METHOD_SPEC.md §4 M2",
        "tbd": ["fault_prototypes(M)", "prototype_temperature", "residual_budget",
                "loss_weights", "topology_anchor"],
    }


def make_local_summary(projection, bank=None):
    """**只允许留在客户端**的摘要：含本地 ``class_names`` 与 $\\pi_i$，禁止上行。

    与 :func:`make_public_summary` 分开是为了让"什么能上行"在代码层面就是显式的：
    这个函数返回的字典不能被塞进任何上行消息或服务器日志。
    """
    summary = {
        "local_only": True,
        "warning": "含本地 fine taxonomy，禁止上传或写入服务器日志",
        "projection": projection.state(),
    }
    if bank is not None:
        summary["prototypes"] = bank.state()
    return summary


def is_finite(value):
    """小工具：日志里判断标量是否有限。"""
    return isinstance(value, float) and math.isfinite(value)
