# FedCoSP 方法规格（MOMENT 适配微调版）

> 状态：设计已重新定锚，尚未进入方法代码实现。  
> 依据：`2026-09-29-费伟伦-备注版.pptx` 第 6--9 页及备注、MOMENT backbone 对照意见、`NOVELTY_REVIEW_FEDCOSP.md`。  
> 本文取代此前“冻结 MOMENT + 单一二分类头”作为最终方法的理解；已有二分类实验仅保留为共享语义工程基线。

## 1. 问题和核心主张

客户端 $i$ 有自己的细粒度诊断标签集 $\mathcal{Y}_i^{fine}$，其类别数 $K_i$ 可以不同；方法只依赖已审计的父语义映射，不要求不同客户端的故障类别一一对应。数据经映射 $\pi_i$ 投影到共享父语义：

$$
y_i^{coarse}=\pi_i(y_i^{fine}), \qquad
\mathcal{Y}^{coarse}=\{\mathrm{Normal},\mathrm{Fault}\}.
$$

FedCoSP（**Federated Common-Semantic Prototype Learning**）不构造细粒度标签并集，也不训练统一的细粒度全局分类器。它主张：

1. 只在已知可共享的 `Normal/Fault` 语义层协作；
2. 把 `Fault` 建模成多个共享语义原型，而不是一个故障中心；
3. 让共享表示服务于粗粒度语义，同时用客户端私有残差和私有细粒度头保留本地诊断边界。

这对应 PPT 中的三项挑战：

| 挑战 | FedCoSP 的回答 | 可检验结果 |
| --- | --- | --- |
| C1：在何处协作 | 语义投影 $\pi_i$，只在二元父语义上定义共同监督 | 不需要全局细粒度标签空间；各客户端仍按本地 $K_i$ 分类 |
| C2：共享什么 | 正常原型 $p_N$ 与多故障原型集 $\mathcal{P}_F$，本地 fine 类对 Fault slots 做软组合 | 相同 coarse 标签不再被默认视为同一个单中心 |
| C3：怎样不损失本地能力 | 共享表征分支 + 私有残差分支与 fine head；层级一致性和客户端内关系约束 | 在共享 coarse 语义获益时，本地 fine macro-F1 与类间关系仍被保留 |

`FedAvg` 仍是一个必要基线，但它只能聚合与标签空间无关的共享参数。跨 14 个客户端直接聚合不同维度的 fine classifier 是不成立的。

## 2. 最终任务和报告口径

### 2.1 主任务

每个客户端使用自己的 `local_y` 完成 $K_i$ 分类。主结果为各客户端 TEST macro-F1 的等权平均（`client_macro_f1`），并报告每个客户端的 macro-F1、worst-client F1 和均值/标准差（正式结果使用多个种子）。

### 2.2 辅助任务

`semantic_y` 的 `Normal/Fault` 二分类是共享语义监督，用于训练共享分支并报告 coarse macro-F1；它不是最终诊断结果的替代品。

### 2.3 已有结果的地位

`outputs/*local_only_moment*` 中“冻结 MOMENT + 线性二分类头”的结果只验证了数据、MOMENT 接入和共享语义任务可运行。它们不应与后续 multi-class fine diagnosis 主表混排，也不用于支撑 FedCoSP 的方法结论。

## 3. 模型：预训练 MOMENT 适配上的共享–私有学习

### 3.1 两种共享粒度必须分开

FedCoSP 的科学问题是**诊断语义粒度**：哪些语义能在异构客户端间共享，哪些细粒度诊断能力必须保留在本地。当前确定的共享父语义是 Normal/Fault；每个客户端的 $K_i$ 类 fine taxonomy 是私有任务。

MOMENT 哪些参数参与训练和聚合是**网络参数粒度**问题。它决定模型适配能力、通信量和计算量，但不构成第四个方法模块，也不替代 M1--M3。后续“不同物理语义层的迁移性及其共享范围”应留给博士论文的后续工作，不能提前与 FedCoSP 的语义层级选择混为一个贡献。

### 3.2 参数归属

MOMENT-1-base 是预训练基础表征器 $B$。主候选方案是“冻结低层 + 在高层插入共享 LoRA/adapter”；这提供内部表征适配能力，但不做 110M 参数的全量联邦训练。完全冻结和全参数微调保留为受控对照，不能先验地宣称任一方案更优。

| 组件 | 符号 | 是否训练 | 是否上传/聚合 | 作用 |
| --- | --- | ---:| ---:| --- |
| MOMENT 低层 | $B_{low}$ | F1/F2 冻结；F3 训练 | 仅 F3 | F2 固定基础表征；F3 检查全量微调的性能与成本 |
| MOMENT 高层原始权重 | $B_{high}$ | 仅 F3 | 仅 F3 | F3 的全参数容量对照 |
| 高层共享 LoRA/adapter | $\Delta\theta_s$ | 仅 F2 | 仅 F2 | F2 的主候选：调整内部表征以适配共享父语义 |
| 共享投影 | $P_s$ | F1/F2/F3 | F1/F2/F3 | 将预训练表征组织为 coarse semantic basis |
| 共享 coarse head | $h_c$ | 是 | 是 | `Normal/Fault` 预测 |
| 公共语义原型 | $p_N,\mathcal{P}_F$ | 服务器按汇总统计更新 | 是；客户端只上传按父语义/共享 slot 汇总的统计量 | 多模态公共故障空间 |
| 私有残差 adapter | $A_i$ | 是 | 否 | 记录客户端特异诊断残差 |
| 私有 fine head | $h_i$ | 是 | 否 | 输出本地 $K_i$ 个类别 |
| 本地关系锚点 | $T_i$ | 固定或 EMA，待验证 | 否 | 保持该客户端的细粒度类间关系 |

因此，服务器状态只能包含当前方案所启用的 $\Delta\theta_s$、$P_s$、$h_c$ 与原型库；F3 额外包含整个 MOMENT 的可训练原始权重。不得通过通用的“所有可训练参数”抽取接口，误把 $A_i,h_i$ 放入 FedAvg。

### 3.3 前向计算

对输入窗口 $x\in\mathbb{R}^{L\times1}$：

$$
u=B_{low}(x),\qquad h=B_{high}(u;\Delta\theta_s),\qquad z^s=P_s(h),\qquad z_i^p=A_i(h,z^s)
$$

$$
\hat y^{coarse}=h_c(z^s),\qquad
\hat y_i^{fine}=h_i([z^s,z_i^p]).
$$

F1 中 $\Delta\theta_s$ 与 MOMENT 原始权重均冻结；F2 中仅高层插入的 $\Delta\theta_s$ 可训练；F3 全参数微调 MOMENT 原始权重，具体范围必须在实验前固定。$P_s$ 是额外的共享投影，不等同于 MOMENT 内部 LoRA。fine head 只处理所属客户端的 $K_i$ 类；coarse head 只处理两个共享类别。

私有分支同时接收共享投影前特征 $h$ 和语义投影 $z^s$。这样，即使 coarse 监督使 $P_s$ 弱化部分本地细粒度信息，私有 adapter 仍可从 $h$ 中获得补偿。需要通过“仅输入 $z^s$”的消融验证这条旁路的作用。

### 3.4 可检验的 backbone 假设

- **H1：冻结表征已足够。** 完全冻结 MOMENT 时，共享投影、原型库、私有 adapter 和两类任务头已能同时支持共享语义和本地 fine diagnosis。
- **H2：表征需面向异构诊断适配。** F2 的共享高层 LoRA/adapter 能显著优于同一 FedCoSP 下的 F1；这说明仅在固定表征上重组信息不足。

F3 只用于判断全参数更新是否仍有足以抵消其显存、通信和优化成本的额外收益。F2 优于 F1 不能单独证明 FedCoSP 的语义机制有效；同一 backbone 策略下还必须比较完整 FedCoSP 与去除 M2/M3 的版本。

## 4. 三个方法模块

### M1. Semantic Projection（已具备数据基础）

`FederatedNpyDataset` 已同时输出 `(x, local_y, semantic_y, padding_mask)`。实现时把每个客户端的映射保留为显式的 `semantic_projection`，并生成矩阵 $P_i\in\{0,1\}^{2\times K_i}$：第 $c$ 列为 $\pi_i(c)$ 的 one-hot 编码。这个矩阵用于层级一致性损失，不能默认“fine label 0 一定是 normal”。

### M2. Common-Semantic Multi-Prototype Learning

共享原型为一个正常原型和 $M$ 个故障原型：

$$
\mathcal{P}=\{p_N\}\cup\mathcal{P}_F,
\qquad \mathcal{P}_F=\{p_F^1,\ldots,p_F^M\}.
$$

客户端在本地计算每个 fine 类 $c$ 的共享分支均值 $q^s_{i,c}$ 和私有残差均值 $r_{i,c}$，两分支输出维度同为 $D$。故障类在共享空间对无 fine-label ID 的 Fault slots 做软分配：

$$
a_{i,c,m}=\operatorname{softmax}_m\left(\frac{\cos(q^s_{i,c},p_F^m)}{\tau_p}\right),
\qquad
q^{fine}_{i,c}=q^s_{i,c}+r_{i,c}
\approx\sum_{m=1}^{M}a_{i,c,m}p_F^m+r_{i,c}.
$$

$q^s_{i,c}$ 从 $z^s$ 求均值，$r_{i,c}$ 从 $z_i^p$ 求均值；两者只在本地按 $y_i^{fine}$ 分组计算。训练时以 $q^s_{i,c}$ 到软组合的距离构成 $\mathcal L_{match}$，并对过大的**样本级**残差加预算惩罚 $\mathcal L_{res}=\mathbb E_x[\max(0,\|z_i^p(x)\|-\rho)]^2$，防止正负残差在类均值中抵消。残差只进入私有 fine 分支，不能输入共享 coarse head。预算 $\rho$ 仍须经 VAL 与消融确定，不能为压低残差而破坏本地分类。

匹配口径固定为 **`cosine_direction`：两侧都先归一化到单位范数再比较方向**。公共原型本身已是单位范数（§5 第 4 步的归一化），因此这里也把类均值与软组合归一化，记 $\hat v=v/\|v\|_2$：

$$
\mathcal L_{match}
=\sum_{c:\pi_i(c)=N}w_{i,c}\left\|\hat q^s_{i,c}-\hat p_N\right\|_2^2
+\sum_{c:\pi_i(c)=F}w_{i,c}
\left\|\hat q^s_{i,c}-\widehat{\left(\sum_m a_{i,c,m}p_F^m\right)}\right\|_2^2,
\qquad w_{i,c}=\frac{n_{i,c}}{\sum_{c'}n_{i,c'}}.
$$

该式**不约束表征模长**：同一方向、模长 $1/2/10$ 的类均值给出完全相同的损失。这必须显式写明，因为未归一化的欧氏距离 $\|q^s_{i,c}-p_N\|_2^2$ 会顺带把 $\|q^s_{i,c}\|$ 拉向 1，等于偷偷引入一个尺度约束。若后续要让尺度也参与匹配，必须**另立一项**（例如 $\lambda_s(\|q^s_{i,c}\|-\|p\|)^2$）并做消融，不能直接改回未归一化形式。实现与 :data:`models.fedcosp_modules.MATCH_CONVENTION` 一一对应，公开摘要里会记录该口径。

客户端先在本地把 fine 类统计量按**共享 slot**汇总：

$$
S_{i,m}=\sum_{c:\pi_i(c)=F}n_{i,c}a_{i,c,m}q^s_{i,c},
\quad N_{i,m}=\sum_{c:\pi_i(c)=F}n_{i,c}a_{i,c,m}.
$$

正常类只形成 $(S_{i,N},N_{i,N})$。服务器只接收固定大小的 $(S_{i,N},N_{i,N},\{S_{i,m},N_{i,m}\}_{m=1}^{M})$，按 $\sum_iS/\sum_iN$ 更新并归一化公共原型；空 slot 保留旧值并记录。**不上传逐 fine 类原型 $q^s_{i,c}$、fine 类 ID/名称/数量、$r_{i,c}$ 或样本级表征。**这些统计量仍可能泄露分布信息，因此只能声称“原始数据与本地 fine taxonomy 不上传”，不能声称形式化隐私保证。

第一版统计更新的公共原型在客户端损失中作为下发锚点，不通过客户端反向传播更新；因此不能把仅依赖原型间距离的 `prototype separation loss` 写进客户端总损失并声称它能训练原型。所有客户端使用同一轮下发的原型库，保证 slot 索引一致。需记录 slot 占用率、两两相似度和有效 slot 数；若发生坍塌，先按预先写明的服务器重置规则或可训练原型方案作为独立变体验证，不在正式运行中临时更换更新方式。

**两条预先声明的更新规则**（2026-10-26 定，依据 `FEDCOSP_HYPERPARAMETER_PLAN.md` §1.2 的机理探针）：

1. **原型 warm-up**：前 `prototype_warmup_rounds` 轮只计算 $\mathcal L_{match}$、**不用统计量更新原型库**。原因是未训练的共享投影会让各 fault 类均值几乎同向（实测两两余弦 0.997–0.999），此时无论 $\tau_p$ 取多少，每个 slot 的加权和都平行于同一方向，归一化后必然相同——多原型会在第一轮就退化成单中心。这段 warm-up 让 $\mathcal L_{fine}+\mathcal L_{coarse}$ 先把故障类型在 $z^s$ 中分开。
2. **坍塌守卫**：每次更新前先在副本上试算，若候选库的最大两两余弦超过 `prototype_collapse_threshold`（$[-1,1]$ 内、必须显式配置），则**保留旧库**并在轮次记录里标记 `collapse_guard`，绝不写入坍塌统计。

同时记录 `slot_share`（单个 slot 占总权重的最大比例）：只看 fine macro-F1 无法区分"多原型有效"与"多原型退化成单原型"，所以 $M{=}1$ 与 $M{>}1$ 的消融必须同时报告该指标。

原型数量 $M$、共同原型初始化方式与空 slot 的处理阈值是待选项，不应在论文中预设为事实。先在 $M\in\{2,4,6\}$ 上使用 VAL 选择，再固定后进行正式多种子实验。

### M3. Hierarchical Personalization

细粒度分类损失是主任务：

$$
\mathcal L_{fine}=\operatorname{CE}(\hat y_i^{fine},y_i^{fine}).
$$

共享语义损失为：

$$
\mathcal L_{coarse}=\operatorname{CE}(\hat y^{coarse},y_i^{coarse}).
$$

将 fine head 的预测投影回 coarse 空间：

$$
p_{i\to coarse}=P_i\operatorname{softmax}(\hat y_i^{fine}),
$$

并用 Jensen–Shannon divergence 或对称 KL 与 `coarse head` 的 softmax 保持一致：

$$
\mathcal L_{hier}=\operatorname{JS}\bigl(\operatorname{softmax}(\hat y^{coarse}),p_{i\to coarse}\bigr).
$$

客户端内关系保护采用本地 fine 类原型的相似度矩阵 $G(\cdot)$（**余弦** Gram，与方向匹配口径一致）。$T_i$ 由只使用 TRAIN 的本地 warm-up 模型产生：训练中使当前 fine 表征的关系矩阵接近 $T_i$：

$$
\mathcal L_{topo}=\left\|G(Q_i)-T_i\right\|_F^2,
\qquad Q_i=\{\operatorname{mean}([z^s,z_i^p]\mid y_i^{fine}=c)\}_{c\in\mathcal Y_i^{fine}}.
$$

联合表征取 **$[z^s,\,z_i^p]$ 的拼接**而非相加：$D_s$ 与 $D_p$ 允许不同（例如 128/64），相加在维度不等时无定义；拼接也与 fine head 的实际输入一致。

$T_i$ 的空间是 $K_i\times K_i$：第 $c$ 行第 $c'$ 列是类 $c$ 与类 $c'$ 的联合表征均值余弦。TRAIN 中缺席的类无法定义方向，其行列填 0 并记录；损失只取**本批实际出现的类**构成的子矩阵，因此不会用到 0 行。这样即使某轮某类缺席也不需要"零向量代替"。

锚点来源固定为**本地 warm-up 快照**（EMA teacher 留作后续变体）：客户端保存当前共享/私有状态 → 只用本地 TRAIN 训练 `topology_warmup_epochs` 个 epoch（只算 $\mathcal L_{fine}+\lambda_c\mathcal L_{coarse}$）→ 无梯度遍历求 $T_i$ → **恢复保存的状态**。因此 $T_i$ 是一份被丢弃的本地模型的关系几何，联邦训练的起点仍在所有客户端之间保持一致；$T_i$ 属于隐私侧资产，永不上行。

这项约束只在一个客户端内部计算和保留，不能把各客户端类别错误地对齐。

总损失为：

$$
\mathcal L_i=\mathcal L_{fine}
+\lambda_c\mathcal L_{coarse}
+\lambda_p\mathcal L_{match}
+\lambda_r\mathcal L_{res}
+\lambda_h\mathcal L_{hier}
+\lambda_t\mathcal L_{topo}.
$$

$\mathcal L_{match}$ 只作用于共享表示的 fine 类均值与共享原型的软组合（按上文 `cosine_direction` 口径，两侧归一化后比方向）；正常类匹配 $p_N$。$\mathcal L_{res}$ 限制私有残差过度吸收公共信息；实际是否需要该项以及预算 $\rho$ 由本地 fine macro-F1 和原型占用消融决定。服务器统计更新与本地可微损失的作用位置必须在代码中分开。所有权重只由 VAL 选择，不能用 TEST 调参。

## 5. 每轮联邦流程

1. 服务器下发**当前配置启用的**共享投影、coarse head、LoRA/可训练 backbone 状态及公共原型库；客户端自己的私有 adapter/fine head 保持原状。
2. 客户端以本地 fine 标签、coarse 投影和原型库计算联合损失，训练 `shared_state + private_state`。mini-batch 内缺失的 fine 类不构造伪原型；原型匹配只对本批出现的类计算。
3. 本地训练结束后，客户端由 TRAIN 生成固定大小的父语义/slot 汇总统计量；上行共享参数与这些统计量，不上传 `private_state`。统计量若用额外一次无梯度 TRAIN 遍历获得，必须把这部分计算计入实验成本。
4. 服务器按 TRAIN 样本数 FedAvg `shared_state`，用原型充分统计量更新公共原型库。
5. 服务器向全部客户端广播新的共享状态和原型库；下一轮继续。VAL 按 fine `client_macro_f1` 选择 checkpoint，TEST 只在最终最佳 checkpoint 上评估一次。

当前项目的单一 `global_state` 设计可以复用到共享状态，但需要把“可训练状态”拆成 `shared_state` 和 `private_state`。它不能直接复用 `get_trainable_state(model)`，否则 private head 会因形状不同而在跨客户端聚合时失败。轻量联邦仿真可顺序训练客户端并复用**一个物理 MOMENT 实例**，但切换客户端时必须装入其私有状态和当轮下发的共享状态，再保存训练后的两类状态；不能让多个客户端共享同一可变 LoRA 对象而相互覆盖。

## 6. 建议的代码边界和接口

保持现有 `data_provider/` 与基础 `federated/` 框架，新增少量直接的文件，不建立策略注册器或通用插件层。

```text
models/
├── moment_fedcosp.py          # MOMENT + shared/private adapters + two heads
└── fedcosp_modules.py         # prototype bank、projection matrix、loss helpers
federated/
├── client_fedcosp.py          # 本地联合训练、原型充分统计量
├── server_fedcosp.py          # 共享状态与原型库的调度/聚合
└── state_partition.py         # 显式划分 shared/private state
configs/fedcosp/
└── rotatebearing_fedcosp_setting2.json
tests/
└── verify_fedcosp.py
```

核心接口保持朴素：

```python
class FedCoSPModel(nn.Module):
    def forward(self, x: Tensor, padding_mask: Tensor | None = None) -> dict[str, Tensor]:
        # {"shared_embedding": [B,D], "private_embedding": [B,D],
        #  "coarse_logits": [B,2], "fine_logits": [B,K_i]}

class PrototypeBank:
    def assign_fault(self, shared_class_prototypes: Tensor) -> Tensor: ...
    # [C_fault,D] -> [C_fault,M]；仅在客户端本地使用
    def update_from_stats(self, stats: list[dict[str, Tensor]]) -> None: ...
    # 每条仅含 normal_sum/count、fault_slot_sum/count，形状与本地 K_i 无关

def split_fedcosp_state(model: nn.Module) -> tuple[dict[str, Tensor], dict[str, Tensor]]: ...
def load_shared_state(model: nn.Module, state: dict[str, Tensor]) -> None: ...
def project_fine_probabilities(fine_prob: Tensor, projection: Tensor) -> Tensor: ...
def fedcosp_loss(outputs: dict[str, Tensor], local_y: Tensor, semantic_y: Tensor,
                 projection: Tensor, bank: PrototypeBank, topology_anchor: Tensor | None,
                 weights: dict[str, float], residual_budget: float) -> tuple[Tensor, dict[str, float]]: ...
def collect_slot_stats(model: nn.Module, train_loader: DataLoader,
                       bank: PrototypeBank, device: torch.device) -> dict[str, Tensor]: ...
# 本地按 fine 类计算后即汇总为 normal 与 M 个 Fault slot；返回固定形状统计量
```

`Exp_Federated` 和 `run_federated.py` 只负责构造 model/client/server 与配置覆盖；不应把多头损失、状态划分或原型更新塞入入口脚本。

## 7. 实施顺序和消融对应

论文叙事按 M1 → M2 → M3 展开；实现按可验证依赖推进：

| 里程碑 | 新增能力 | 要回答的问题 | 对照/消融 |
| --- | --- | --- | --- |
| 0. 任务校正 | local fine 多分类为主，coarse 二分类为辅 | 指标和标签是否正确 | 已有二分类结果只作为工程基线 |
| 1. Shared–private MOMENT adaptation | 共享投影与 coarse head；private adapter + $K_i$ fine head；一致性损失 | 有共享父语义时，共享是否伤害 local fine task | Frozen、LoRA、全量微调三种容量设置；FedRep 风格 shared representation + private head；去掉 hierarchy |
| 2. Multi-prototype bank | 正常单原型 + 故障多原型，本地软匹配及固定形状 slot 统计聚合 | 单一故障中心是否过度压缩 | 单 fault prototype；无 prototype；检查有效 slot 数 |
| 3. Local topology preservation | $T_i$ 和 $\mathcal L_{topo}$，联合私有残差预算 | 共性学习能否保留本地子类几何 | 去掉 topology；去掉 private residual；private 仅输入 $z^s$ |
| 4. Full FedCoSP | M1+M2+M3 联合，固定全部超参 | 三项挑战是否同时成立 | 全部模块和逐项消融 |

`FedAvg` 与 `FedProx` 的现有多分类运行只能用于标签一致的同质客户端子组，或改造成“只聚合 shared PEFT、保留 private fine head”的 FedPer 风格基线。对于 Setting2 的 14 个异构客户端，后者才是主比较口径。

### 7.1 Backbone 适配的受控比较

所有行都以 local fine macro-F1 为主指标、coarse macro-F1 为辅助指标，使用相同数据划分、客户端集合、VAL 选择规则和可比的训练预算。F0a/F0b 没有独立 coarse head，其 coarse 指标由本地 fine 概率经 $P_i$ 投影得到，并与 F1--F3 的独立 coarse head 结果分列。不同可训练范围可单独在相同 VAL 协议下选择学习率；记录通信量、显存和用时。此前的二分类 local-only 结果不能替代下表的 fine-task 基线。

| 配置 | MOMENT 策略 | 联邦语义模块 | 目的 |
| --- | --- | --- | --- |
| F0a | 冻结 + local linear/MLP head | 无联邦通信 | 本地 fine diagnosis 的起点 |
| F0b | 冻结 + 共享投影、私有 fine head | FedRep 风格共享表征；无父语义监督与原型 | 隔离普通共享表征的收益 |
| F1 | 完全冻结 | 完整 FedCoSP：M1--M3 | 检验后续语义学习能否在固定表征上完成任务 |
| F2 | 低层冻结；高层共享 LoRA/adapter | 与 F1 完全相同 | **主要候选方案**：只考察内部表征适配带来的增益 |
| F3 | MOMENT 全参数微调 | 与 F1 完全相同 | 性能上限及成本敏感性；若资源不允许，明确标为未执行 |

执行顺序为 F0a/F0b → F1 → F2，F3 在资源允许时做上限检查。为了判断语义机制的独立作用，须另做 F2 共享 LoRA + 私有 fine head 的 FedRep 风格对照，并在同一 F2 backbone 策略下逐项去掉 M2/M3；F1 也作对应消融以判断冻结表征时机制是否成立。F1 与 F2 的直接差异包含可训练容量，不能把该差异单独归因于语义机制。

## 8. 配置要求

新增方法配置应明确且可复现，不再使用单一 `task.target=shared/local` 表达最终方法：

```json
{
  "model": {
    "name": "MOMENTFedCoSP",
    "moment_model_path": "pretrained/MOMENT-1-base",
    "backbone_adaptation": "TBD: frozen | upper_lora | full_finetune",
    "peft": {"type": "TBD: lora | adapter", "rank": "TBD", "alpha": "TBD", "target_modules": "TBD"}
  },
  "fedcosp": {
    "coarse_classes": 2,
    "fault_prototypes": "TBD",
    "prototype_temperature": "TBD",
    "prototype_update": "slot_weighted_mean",
    "residual_budget": "TBD",
    "loss_weights": {"coarse": "TBD", "match": "TBD", "residual": "TBD", "hierarchy": "TBD", "topology": "TBD"},
    "topology_anchor": "TBD"
  },
  "evaluation": {"selection_metric": "client_macro_f1"}
}
```

`TBD` 不得在代码中以隐式默认值替代。确定的值应写入 `config_effective.json`，并在 `BUILD_LOG.md` 记录选择依据。

## 9. 必须通过的测试与服务器门槛

1. **映射完整性**：每个客户端的 every `local_y` 都能经 $\pi_i$ 投影到粗语义；`P_i` 的列和为 1。
2. **异构头检查**：14 个客户端可拥有不同 $K_i$，shared-state 的键中不含 `private_adapter` 或 `fine_head`。
3. **前向/损失检查**：同一批数据同时得到 `[B,2]` coarse logits 和 `[B,K_i]` fine logits；六项损失均为有限值，缺失 fine 类时可跳过对应原型/拓扑项；私有残差不进入 coarse head。
4. **原型检查**：上传字典只含 normal 与 $M$ 个 Fault slot 的加权和/权重，不含逐 fine 类向量或标识；服务器更新后检查原型维度、范数、空 slot 和有效 slot 数。
5. **聚合检查**：两个 $K_i\neq K_j$ 的客户端能够聚合 shared-state，而私有状态逐元素不变。
6. **服务器工程验证**：提交后在 A6000 上以完整 Setting1、全部 5 个客户端、`rounds=1`、`local_epochs=1` 跑通。该门槛只证明本轮代码可运行，不报告为实验结果。
7. **正式实验**：直接用完整 Setting2 训练；不以缩小客户端、缩小数据或一轮结果代替实验。每个结论至少以预先固定的多种子协议报告。

8. **容量对照**：F1、F2 和 F3 的 shared/private state 键与通信字节数可审计；F1/F2 的 M1--M3 损失、数据、模型输出和 VAL 选择协议一致。

## 10. 尚待决定，不能在实现中自行假定

1. **PEFT 的具体位置和形式**：MOMENT 当前 `momentfm` API 能否稳定注入高层 LoRA。外接 bottleneck adapter 只调整 backbone 输出，应单列为“冻结 backbone + 后接可训练模块”的容量对照，不能当作 F2 的内部表征适配；少量原始高层解冻也须单列，不能和 LoRA 合并记为同一个配置。
2. **故障原型数 $M$**：候选为 2/4/6，按 VAL 决定；正常原型是否也需要多模态化须由数据分布和消融决定。
3. **原型初始化与更新**：第一版按父语义/slot 汇总统计量做服务器加权均值；初始化、空 slot 阈值和可能的重置规则须在实验前固定。若表现不稳，再评估服务器可训练原型，两者不能混用而不做消融。
4. **拓扑锚点**：本地 warm-up 快照与 EMA teacher 二选一；先比较稳定性和开销，再固定。
5. **loss 权重、残差预算、warm-up 和训练轮次**：需在 VAL 上预先选择并固定，不能从当前二分类基线直接继承。
6. **细粒度诊断的标签定义**：继续以当前 Dataset Audit 中的 4/5 类为准；若加入“故障位置/严重度”等更细层级，必须先更新审计、映射与所有比较方法。

## 11. 目前明确不做的事

- 不构造所有客户端 local label 的 class union；
- 不对不同 $K_i$ 的 fine head 运行全局 FedAvg；
- 不上传原始振动窗口、样本级 embedding 或私有 residual；
- 不上传逐 fine 类原型、类别名称或 fine 类数量；上行的 slot 汇总统计仍应记录潜在分布泄漏风险；
- 不把“冻结 MOMENT + 二分类头”的结果写成最终多分类 FedCoSP 结果；
- 不把“哪些 backbone 层参与聚合”定义为 FedCoSP 的第四项创新或第三项挑战；
- 不在没有转速/物理元数据的当前数据上额外引入未被 PPT 定义的客户端图或周期谐波模块。
