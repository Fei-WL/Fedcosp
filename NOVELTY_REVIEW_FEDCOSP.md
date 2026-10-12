# FedCoSP 查新与贡献边界评审

> 日期：2026-10-12  
> 状态：方案性查新，尚无实验性能结论。  
> 原则：先识别可保留的技术核，再用最接近工作的真实设定和机制检验它；不因表面相似否定 idea，也不把已有组件的并置写成创新。

## 1. 被审查的方法

客户端 $i$ 保有不可强行统一的本地细粒度诊断标签集 $\mathcal{Y}^{fine}_i$，类别数 $K_i$ 可不同。已知的唯一跨客户端接口是父语义映射

$$
\pi_i: \mathcal{Y}^{fine}_i \rightarrow \{\mathrm{Normal}, \mathrm{Fault}\}.
$$

FedCoSP 不构造细粒度标签并集，也不假定存在完整的共同 taxonomy。它要验证三件事：

1. 以父语义而不是细粒度类别作为联邦协作对象；
2. 用一个正常原型和多个 Fault 语义原型表示可共享故障共性。每个本地 fine 类原型以共享 Fault 原型的软组合加本地残差表示；
3. 用私有 residual adapter、私有 $K_i$ 类诊断头、fine-to-coarse 一致性和客户端内拓扑保护，避免共享 Fault 空间压扁本地细粒度诊断结构。

MOMENT 的 LoRA 或部分微调只提供表征适配能力，不是方法贡献。

## 2. 检索范围与判断尺度

检索覆盖了 2021--2026 的联邦故障诊断、标签空间异构、层级监督、原型学习、个性化联邦学习和基础模型联邦适配。重点深读或核查了最可能覆盖 FedCoSP 的工作，而不是只比较标题：

- 不一致故障模式：FedIFL；
- 非相同客户端类别集合：FedAlign、Fed-GCD；
- 冻结预训练模型与原型通信：FedPCL；
- 原型 PFL 与工业故障诊断：FedProto、FedTGP、FedCRL/FedCoSR、FedCPG、FedCPD；
- 客户端层级标签与粗细粒度学习：FedBDFT、FedMGP；
- 共享表征与私有头、基础模型适配：FedRep、FedDPA。

判断采用三个连续条件：问题设定是否相同、关键机制是否同构、主要输出任务是否相同。只有三者均高度一致，才视为不可绕开的硬撞车。

## 3. 最接近工作及真实差异

| 工作 | 真实问题与机制 | 与 FedCoSP 的交集 | 关键差异与风险 |
| --- | --- | --- | --- |
| [FedIFL](https://arxiv.org/abs/2505.07315), 2025 | 面向电机驱动系统的 fault-mode inconsistency。显式构造全局标签并集 $Y_g=\cup_kY_k$；用跨客户端特征生成器、invariant/specific disentanglement、实例一致性/个性化/正交损失，形成可覆盖全局类别空间的诊断模型。 | 都处理故障模式或标签不一致，也都分离共享与特异表征。 | **最接近的应用工作。** FedIFL 的目标是全局标签并集、源到目标泛化和多分类器投票；FedCoSP 的前提是拒绝 fine-label union，只共享已知父语义并保留每个客户端的本地 fine task。若 FedCoSP 改成全局类别并集或泛化的 invariant/specific disentanglement，便会与其严重重合。 |
| [FedAlign](https://arxiv.org/abs/2301.00489), KDD 2023 | 非相同、甚至不重叠的客户端类别集合；以自然语言标签名锚定全局类别表示，并为本地未知类别生成伪标记，目标是一个适用于类别并集的全局分类器。 | 都正面处理非同一 label space。 | FedAlign 假定可用标签名建立全球类别语义并服务于类别并集。FedCoSP 不要求 fine-label 名称、细粒度对应或所有类别的统一模型，只要求父语义映射。必须在论文中明确这种较弱且工业上可获得的监督接口。 |
| [FedPCL](https://proceedings.neurips.cc/paper_files/paper/2022/file/7aa320d2b4b8f6400b18f6f77b6c1535-Paper-Conference.pdf), NeurIPS 2022 | 多个冻结预训练 backbone，客户端私有投影网络；用 global/local class-wise prototypes 做对比学习。其 label-skew 设置给本地原型补齐所有全局类别。 | 冻结预训练表征、私有投影、原型通信、个性化表示均相近。 | FedPCL 的 prototype 是有对应关系的类别原型，服务于相同类别身份；不是父 Fault 语义下无类别对应的多模态基底。若 FedCoSP 只在 frozen MOMENT 输出上做普通 class-prototype contrast，则属于 FedPCL 风格的直接改造。 |
| [FedProto](https://ojs.aaai.org/index.php/AAAI/article/view/20819), AAAI 2022；[FedTGP](https://ojs.aaai.org/index.php/AAAI/article/view/29617), AAAI 2024 | FedProto 聚合同类本地 prototype；FedTGP 解决简单 prototype 平均的 margin shrink，用服务器可训练全局类别 prototype 和自适应 margin 对比损失。 | 都使用服务器端原型和局部表征约束。 | 两者以可对应的类别为 prototype 索引。FedCoSP 的 $M$ 个 Fault slot 不能被写成未知的全局 fine 类；它们必须被定义为父 Fault 语义的共享组成基底，并以软组合服务于不同本地 fine 类。FedTGP 是原型更新与分散正则的强基线来源。 |
| [FedCRL/FedCoSR](https://arxiv.org/abs/2404.17916), 2024；[FedCPD](https://www.ijcai.org/proceedings/2025/0612.pdf), IJCAI 2025 | 前者共享浅层与典型表征并进行 local/global contrast；后者把 FedRep 式 extractor/head 分离、global class prototype、prototype alignment/contrast 和历史特征蒸馏结合。 | 共享私有解耦、prototype alignment、保护本地表示均有交集。 | 它们面向 label-distribution skew 或共同类别维度 $C$。FedCoSP 不应把 shared-private、对比或拓扑蒸馏本身列为新颖；可主张的是它们被放入无 global fine taxonomy 的父语义多原型分解中。 |
| [FedCPG](https://doi.org/10.1016/j.compind.2024.104180), Computers in Industry 2025 | 跨工厂 fault detection；聚合 backbone、保留 local head，以 class prototypes 约束本地个性化更新。 | 与工业故障诊断、共享 backbone/私有头、原型引导非常接近。 | 论文公开说明未给出 taxonomy projection 或无类别对应的原型组成机制。它是必要的强工业 baseline；若 FedCoSP 不展示 local taxonomy mismatch 与 coarse-to-fine 保护，就会显得只是其复杂化版本。 |
| [Guo et al.](https://arxiv.org/abs/2211.09406), 2022 | 将机器按时频特征聚类；共享公共特征块，对机器组聚合多任务分类块。 | 都是旋转机械 PFL，也有共享/组特异结构。 | 其 hierarchy 是客户端相似度和模型聚合层级，不是标签语义层级；没有父语义投影、原型组成或本地 fine-to-coarse 一致性。 |
| [FedBDFT](https://arxiv.org/abs/2608.09236), 2026 preprint | 同一真实语义类别在客户端被标到一棵已知共享 taxonomy 的不同深度；学习一个全局层级分类器的 branch-wise fine-tuning。 | 都用 coarse/fine 层级处理标签粒度异构。 | FedBDFT 依赖完整共享 taxonomy，客户只是在同一树上提供不完整深度的监督；FedCoSP 只共享父语义，各客户端 fine taxonomy 不需要同树。若实验数据实际可建立完整共同 taxonomy，却不与 FedBDFT 型设定区分，C1 的论证会被削弱。 |
| [FedMGP](https://arxiv.org/abs/2407.00113), KDD 2024；[FedDPA](https://papers.nips.cc/paper_files/paper/2024/hash/45a30141c6719e9cfedfb51f1c665a37-Abstract-Conference.html), NeurIPS 2024 | FedMGP 以 global coarse prompt 和 local fine prompt 解决联邦持续学习的时空遗忘；FedDPA 用 global/local adapter 应对基础模型测试时分布偏移。 | coarse/global 与 fine/local 分支、基础模型 adapter 有表面相似。 | 目标分别是持续遗忘和测试时偏移，不是诊断 taxonomy mismatch。它们说明 adapter 切分不是 novelty，因此只能作为 F2 backbone 策略和 PFL baseline 的参考。 |
| [Fed-GCD](https://arxiv.org/abs/2305.14107), CVPR 2024 | 客户端含部分标注、未知类别和 client-specific categories；以 local/global GMM、服务器 client semantics association 和对比学习做类别发现。 | 都从异构类别中聚合多模态潜在结构。 | 目标是 generalized category discovery 与未知类发现，使用无监督 GMM 形成通用类别模型；FedCoSP 不发现或统一 fine 类，而在已知父语义下保持局部监督任务。GMM association 是多原型 server update 的强比较思路。 |

## 4. 分项 novelty 判定

| 主张 | 判定 | 依据 |
| --- | --- | --- |
| C1：不同 fine taxonomy 仅经共同父语义协作 | 中等偏高 | 标签空间不一致已有 FedIFL、FedAlign、Fed-GCD；但它们都追求类别并集、全局类别发现或完整共享 taxonomy。只需要父映射而不恢复/统一 fine taxonomy 的诊断协作设定具有清楚的独立边界。 |
| C2：Fault 作为无类别对应的多原型共享组成基底 | 中等 | 多原型和可训练 prototype 已有 FedPCL/FedTGP/Fed-GCD。可保留的差异只在于 local fine prototype 到父语义 prototype mixture 加 residual 的表示目标，而非“使用多个 prototypes”。 |
| C3：共享共性但保护 local fine diagnosis | 中等偏低，必须靠机制和实验支撑 | FedRep、FedCPG、FedCPD、FedIFL、FedMGP 都有共享私有分离。只有 private branch 读取 $h$ 与 $z^s$、fine-to-coarse posterior consistency、以及客户端内几何不塌缩共同服务于无共享 fine taxonomy 时，才构成对 C3 的针对性回答。 |
| 三者的组合 | 可推进，但有条件 | 没有检索到同时采用“仅父语义接口 + 无类别对应多原型分解 + 保留异构本地 fine task”的同构工作。它是一个有价值的组合性方法论文，不宜宣称单个组件首次出现。 |

## 5. 可辩护的 novelty 论证

现有类别异构 FL 通常走向两个方向：将本地类别显式纳入一个全局类别并集，或假定所有客户端属于同一完整 taxonomy。前者以 FedIFL、FedAlign 为代表，目标是学习能够覆盖全局 fine-label space 的模型；后者以 FedBDFT 为代表，目标是在同一树状标签体系下吸收不同深度的监督。它们都要求服务器定义或恢复细粒度类别之间的共同语义关系。

FedCoSP 推进的是一个更弱、也更贴合跨设备诊断数据治理约束的协作接口：客户端不交换或统一 fine taxonomy，只公开每个本地标签是否属于已知父语义 Normal/Fault。关键不在把所有 Fault 拉到一个中心，而在把局部细粒度故障类表示为若干共享 Fault 语义成分的软组合及私有残差。这样，共享的是可跨客户端复用的父语义成分，保留的是无法安全或自然对齐的本地诊断边界。私有分支读取投影前特征并与共享语义表示融合，fine-to-coarse 一致性和客户端内几何约束使“共享父语义”不能以牺牲本地 fine diagnosis 为代价。这个论证只有在不构造 global fine-label union、并以 local fine macro-F1 验证保护效果时才成立。

## 6. 必须补强的技术定义

1. **父语义原型不可退化为 class prototype。** 服务器只维护 $p_N$ 和 $M$ 个无 fine-label ID 的 Fault slots；客户端在本地利用 local fine prototype、样本数和 soft assignment 形成按 slot 汇总的固定形状统计量，上行只包含这些汇总量，不能包含逐 fine 类向量、标识或人为对齐后的 global fine label。
2. **残差分解必须可辨识。** 仅写 $q_{i,c}=\sum_ma_{i,c,m}p_m+r_{i,c}$ 会有任意残差吸收全部信息的退化。至少需加入 residual-norm budget、原型分散约束和父语义监督；更强的选择是限制 residual 只能进入 local fine head，而不能替代 shared coarse branch。
3. **C3 需要实际保护目标。** 建议以 local warm-up teacher 或 EMA teacher 形成每个客户端的 class-prototype relation matrix。只做 supervised CE 或泛化 contrast 不足以称为 topology preservation。
4. **层级一致性必须是可计算的。** 由 $\pi_i$ 生成 $P_i\in\{0,1\}^{2\times K_i}$，将 local fine posterior 投影回 coarse posterior，并与 shared coarse head 计算 JS 或对称 KL。这个约束不需要共享 fine 类含义。
5. **问题设置必须可复核。** Dataset Audit、配置和代码只保存 local label ID、$K_i$ 与 $\pi_i$；不得在训练脚本中悄悄构造 global fine classifier、fine-label union 或跨客户端类别名称表。

## 7. 必须完成的反证实验

| 要检验的主张 | 必要对照 | 若未通过的含义 |
| --- | --- | --- |
| 只共享父语义有价值 | Local-only；FedRep-style shared representation/private head；冻结与 LoRA 两种 backbone 容量 | 若无增益，C1 只是重述数据映射，不构成学习机制 |
| 多原型真的避免过压缩 | 单 Fault prototype；无 prototype；按 local fine 类强行对应的 class-prototype 变体 | 若多原型不优或原型占用塌缩，C2 不能成立 |
| private protection 有必要 | 去 residual；private branch 仅接收 $z^s$；去 hierarchy；去 topology | 若 fine macro-F1、worst client 和局部类间距离均无变化，C3 不成立 |
| 增益来自语义机制而非容量 | 在 F1 和 F2 内分别比较完整方法、无 M2、无 M3；FedRep baseline 使用同样的共享 LoRA/adapter 参数预算 | 若只在 F2 增益且无机制消融，结果可由更多参数解释 |
| 不同 taxonomy 的设定真实存在 | 列出每个客户端 local label space、$K_i$、$\pi_i$ 和禁止 fine-label union 的协议 | 若可无争议地完全对齐为同一 taxonomy，需改写问题或直接纳入 FedBDFT/FedAlign 型比较 |

## 8. 不可主张的说法

- 不能声称“首次处理不一致标签空间的联邦故障诊断”：FedIFL 已直接处理该问题；
- 不能声称“首次在联邦学习中使用 prototype、多 prototype、shared-private branch 或 global/local adapter”；
- 不能把 MOMENT、LoRA 或层选择单独写成 FedCoSP 的核心创新；
- 不能以 coarse binary F1 代替 local fine diagnosis 的主结果；
- 不能因 fine taxonomy 名称不同就自动宣称不可对齐，必须说明没有采用共同 fine taxonomy 的现实原因和实验协议；
- 不能把 FedIFL、FedPCL、FedCPG/FedCPD 只列在 related work 而不做针对性消融或至少设置差异说明。

## 9. 决策

**建议：PROCEED WITH CAUTION。**

当前未发现不可绕开的同构论文，因此不应放弃 FedCoSP。高风险是把它实现成 FedRep 加 prototype loss，或把多原型写成普通 global class prototypes；那样贡献会被上述工作覆盖。下一步应在实现前固定“父语义接口、软组成残差分解、共享前特征旁路和 local fine-preservation”四项不可删除的算法边界，并将第 7 节的反证实验写进实验计划。

## 10. 精确英文 novelty 段落（158 words）

Federated fault diagnosis across organizations is often formulated by reconciling local fault labels into a global label union or by assuming a complete taxonomy shared by all sites. These assumptions are difficult to satisfy when sites retain their own diagnostic conventions, while still agreeing on a coarser health semantics. We study federated diagnosis under this weaker supervision interface: each client preserves its private fine-grained label space and only maps local labels to shared Normal/Fault semantics. FedCoSP models the shared Fault concept as a bank of latent semantic prototypes rather than a single center or a set of globally matched fine classes. Each local fine-class prototype is represented by a soft composition of the shared prototypes plus a client-private residual. A shared coarse branch is trained collaboratively, whereas a private branch uses both backbone and shared-semantic features for local fine diagnosis; posterior consistency and local relational preservation prevent semantic sharing from collapsing local diagnostic boundaries. Thus, FedCoSP shares common fault factors without requiring fine-label reconciliation or sacrificing client-specific diagnosis.
