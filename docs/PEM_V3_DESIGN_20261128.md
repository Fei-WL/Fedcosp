# PEM v3 设计定稿（2026-11-28）

> 综合 Gemini 与 Codex 两份评审后的收敛版本。核心变化：
> ① 一个类 = **多个 motif 的组合**（不是一个类一个槽位）；
> ② 服务器掩码对象是**客户端—槽位对 $(i,m)$**（不是全局槽位）；
> ③ 客户端顺序：编码 → 两级中心化 → 槽位分解；
> ④ 跨组只有父语义与 motif 对齐，**fine ID 只在组内有效**。

## 1. 三层语义结构

| 层 | 对象 | 作用域 | 含义 |
|---|---|---|---|
| L1 | 父语义锚 $p_{i,N}$、$d_i$ | 全局（所有客户端） | Normal 锚 + 共同 Fault 方向 |
| L2 | 匿名物理 motif 槽位 $S=\{s_m\}_{m=1}^{M}$ | 全局（持久身份，服务器下发） | 跨 taxonomy 共享的"无名故障模式基" |
| L3 | 组内组合原型 $a_{g,c}\in\Delta^{M}$ | 组内（同 taxonomy） | 组内 fine 类 = motif 的非负组合 |

## 2. 数学定义（客户端 $i$、组内类 $c$）

类均值 $q_{i,c}$、父锚 $q_{i,N}$：

$$\delta_{i,c}=q_{i,c}-q_{i,N},\qquad
d_i=\frac{\sum_{c\ne N}w_{i,c}\delta_{i,c}}{\|\sum_{c\ne N}w_{i,c}\delta_{i,c}\|}$$

$$\gamma_{i,c}=d_i^\top\delta_{i,c},\qquad
r_{i,c}=(I-d_id_i^\top)\delta_{i,c}$$

残差分解为 motif 组合：

$$r_{i,c}\approx\sum_{m=1}^{M}a_{i,c,m}s_m,\quad
a_{i,c,m}\ge 0,\ \sum_m a_{i,c,m}\le 1$$

完整原型：

$$q_{i,c}\approx q_{i,N}+\gamma_{i,c}d_i+\sum_m a_{i,c,m}s_m$$

- Comb/组合故障天然由多个 motif 组成；
- 严重度由 $\gamma_{i,c}$（幅值/强度）承载，不占用 motif 个数；
- 跨组共享 $s_m$，组内保存 $a_{g,c}$；一致性检验比较 $a_{i,c}$ 而不是强迫同槽位。

## 3. 客户端流程（顺序固定）

1. **编码**：异构主干 + 轻量 self-similar motif graph（节点=时间 patch；边=时间邻接 + Top-k 特征自相似）；不声称严格阶次不变，除非做角域重采样；
2. **两级中心化**（嵌入空间）：$\Delta z=\mathrm{norm}(z-p_{i,N}-c_{fault})$；
3. **槽位分解**：以上一轮服务器下发的持久槽位 $S^{t}$ 为查询，做**不平衡最优传输**（方差不平衡、带 dustbin/null slot、零支撑显式 mask）得到 $a$；
4. **上行包**：$\{p_{i,N}, d_i, \{s_{i,m}, n_{i,m}, \kappa_{i,m}\}, a_{i,c}, R\in\mathbb{R}^{M\times M}\}$。

不用平衡 Sinkhorn（会强迫使用所有槽位，与缺类冲突）。

## 4. 服务器流程

1. **初值**：来源组等权 + 组内可靠性加权（$n_{i,m}\cdot\kappa_{i,m}$ 截断）球面共识 → 持久槽位；
2. **掩码原型精炼器**（2 层 Set-Transformer，称 server-side prototype refiner，不称大模型）：
   - 输入：$N\times M$ 客户端—槽位矩阵 + 父锚 + 元信息 + $R$ + mask；
   - 训练：只遮住**原本真实存在**的 $(i,m)$，输入聚合排除目标（防 target leakage），损失为余弦重建加权 $\rho_{i,m}$；
   - 跨轮历史 buffer（最近 10–20 轮）缓解 14 客户端样本不足；
   - 输出：精炼槽位 + **补全不确定度**（低支撑/高分歧时 abstain）。
3. **蒸馏**：统一定义槽位后验
   $$P_T(m\mid x)=\mathrm{softmax}\big(\cos(h(x),\tilde s_m)/\tau_T\big)$$
   客户端对本地槽位后验做 KL；蒸馏的是 motif 分配，不是跨组 fine 软标签。

## 5. 组内 / 跨组边界与指标

| 范围 | 允许 | 指标 |
|---|---|---|
| 组内（同 taxonomy） | fine ID 可用；缺类时从同组其他客户端得到 $a_{g,c}$ | seen fine F1、**组内 unseen fine F1** |
| 跨组（不同 taxonomy） | 只有父语义 + motif 对齐 | coarse healthy/faulty balanced accuracy；motif 层面：Hungarian-matched F1、ARI/NMI、检索准确率 |
| 全联盟 | 父语义 | worst-client、per-source macro |

跨组**不能**直接算 fine-class F1（没有可对应的输出节点）。

## 6. 验证闭环（两条核心实验）

**E1 槽位是否真的对齐**
- 指标：跨转速同类 motif-composition 相似度、跨类碰撞率、槽位利用率、跨轮槽位稳定度；
- 对照：本地独立槽位 / 平衡 Sinkhorn / 持久槽位+UOT。

**E2 服务器是否真的补全**
- 人为遮掉原本观测到的 $(i,m)$，输入不含目标；
- 对照：简单平均 / Karcher mean / 低秩矩阵补全 / Set-Transformer；
- 指标：重建余弦误差、置信度—覆盖率曲线、组内 unseen macro-F1。

## 7. 措辞与隐私

- 不叫"大模型"；叫 **server-side prototype refiner** / asymmetric prototype teacher；
- 不声称"只传原型就解决隐私"；只说**降低原始数据暴露**，原型仍可能被成员/属性推断。

## 8. 通信成本（$M=16,D=128$, fp32）

- 槽位 $16\times128\times4\approx 8$ KB；关系矩阵 $16^2\times4\approx 1$ KB；双锚+元信息~1 KB → **约 10 KB/客户端/轮**。

## 9. 与近邻工作的差异

| 工作 | 已覆盖 | 我们的差异 |
|---|---|---|
| FedTGP (AAAI'24) | 服务器可训练全局类原型 + 自适应 margin | 我们用**持久匿名 motif + 组合权重**，不是类原型；且面向无 fine ID |
| FedLSA (AAAI'25) | 可学习语义锚点 | 锚点=父语义层；motif 层与组内组合是新的 |
| FedGP (Info Sci'26) | 支撑数/集中度、Karcher 均值、缺类软指导 | 我们做客户端—槽位掩码补全，不只球面共识 |
| FedHarmony (CVPR'26) | 标签关系矩阵 | 我们用 **motif 共激活矩阵**（跨组可聚合），不依赖可识别标签 |
| FedDAPR / FedExIT | 原型重训分类器/合成嵌入去偏 | 下放到客户端本地校准，不做服务器分类器 |

**核心 claim**：persistent physical motif slots + group-local compositional prototypes + leave-one-client-out masked completion。
