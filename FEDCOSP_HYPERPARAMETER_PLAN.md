# FedCoSP 超参数方案（待确认）

> 状态：**提案，未生效**。`configs/fedcosp/rotatebearing_fedcosp_setting2.json` 里的 TBD 保持不变，
> 你确认（或改数）后我才写入正式配置并开跑。
> 依据：`FEDCOSP_METHOD_SPEC.md` §4/§7.1/§8/§10、门槛实测（`outputs/fedcosp_gate_setting1`）、
> 多分类 local-only 基线（Setting2 macro-F1 0.7302 / Setting1 0.7788）、本次坍塌机理探针。

## 0. 摘要：建议取值

| 参数 | 建议值 | 理由一句话 |
| --- | --- | --- |
| `shared_dim` ($D_s$) | **128** | 共享状态 385 KB，比 $D_s=768$ 的 2.3 MB 小 6 倍，且私有分支仍能吃满 768 维 $h$ |
| `private_dim` ($D_p$) | **128** | 私有侧不上行，给足容量；$[h,z_s]=896\to128$ |
| `fault_prototypes` ($M$) | **4** | spec §10.2 的中间候选，先用 4 再扫 {2, 6} |
| `prototype_temperature` ($\tau_p$) | **0.1** | 比门槛的 0.5 锐利（余弦差 0.05 时比值 1.65 vs 1.11）；但**它救不了冷启动坍塌**，见 §2 |
| `prototype_warmup_rounds` | **10**（**新增参数**） | 让表征先靠 $L_{fine}+L_{coarse}$ 区分故障类型，再让统计量接管原型库 |
| `prototype_update_guard` | **开**（**新增参数**） | 候选原型若退化（有效 slot < 2 或最大两两余弦 > 0.999）就**保留旧库并记录**，不写入坍塌统计 |
| `residual_budget` ($\rho$) | **1.0 起步 → 按 P90 校准** | 门槛实测 $\|z_p\|<1$（残差项恒 0，不构成约束），先放松、再用 pilot 的 90 分位收紧 |
| `loss_weights.fine` | 1.0（固定） | 主任务基准尺度 |
| `loss_weights.coarse` ($\lambda_c$) | **0.5** | 与 fine 同为 CE，0.5 让共享空间既有语义又不压过主任务 |
| `loss_weights.match` ($\lambda_p$) | **0.1** | 门槛中 match/coarse 的量级比约 1.0/0.67，0.1 让它起约束而不主导 |
| `loss_weights.residual` ($\lambda_r$) | **0.05** | 起步小，避免早期把私有分支压死 |
| `loss_weights.hierarchy` ($\lambda_h$) | **0.1** | JS 量级约 0.04，0.1 权重对应总损失 ~0.004 |
| `loss_weights.topology` | 0.0 | 里程碑 3，锚点未定 |
| `federated.rounds` / `local_epochs` | **100 / 1** | 与两条基线同口径（基线都跑满 100 轮） |
| `evaluation.stop_metric` | **client_macro_roc_auc** | AUC 阈值无关；基线 AUC 0.93–0.95 远高于 macro-F1，且 FedAvg 误停就是阈值化指标导致 |
| `evaluation.patience` / `min_rounds` | **15 / 20** | 方法曲线早期可能因适配器校准下探，给更宽的容忍 |
| 种子 | **仅 3407** | 用户 2026-10-26 决定：先单种子跑通并看清方法是否有效；多种子均值±std 留到结论确认后补，正式表须标注单种子 |

不扫、直接继承基线的量：`optimizer=radam`、`lr=1e-3`、`weight_decay=0`、`batch=64`、
`participation=1.0`、`dropout=0`。**理由是与 local-only 基线完全同口径**，差值才能归因于方法本身；
代价是各新头可能更偏好别的 lr，这条作为已知局限写进实验记录。

## 1. 逐参数理由

### 1.1 结构维度

$D_s=128$：共享侧参数量 $768\times D_s+D_s+2D_s+2$，$D_s{=}128$ 时 **98,690 个（385 KB）**；
$D_s{=}768$ 时 592,130（2.3 MB）。两者的通信都可忽略（对照 F3 全参 418 MB/轮），所以选择依据不是
通信而是**正则效果**：共享空间是"父语义基"，低维能迫使它只保留 coarse 可用的信息，把细粒度留给私有
分支。私有分支的输入是 $[h,z_s]$（896 维），$h$ 未经投影，**所以 $D_s$ 压小不会掐掉 fine 任务的信息**
（这是第一轮复查后改的旁路设计，见 spec §3.3）。
风险：$D_s$ 过小会削弱 coarse head 与原型可分性。因此扫 $\{128, 256\}$ 两点。

$D_p=128$：只影响本地容量，不上行。以 F0a（本地线性头，无 adapter）为下界对照，若 F1 的 fine
macro-F1 明显低于 F0a，则优先怀疑私有侧容量不足，而不是 $D_s$。

### 1.2 $M$ 与 $\tau_p$：坍塌机理决定了它们的作用边界

本次探针（三类均值两两余弦 0.997–0.999，模拟未训练的共享投影）：

| $\tau_p$ | 软分配 | 更新后 slot 方向最大两两余弦 | 判定 |
| ---: | --- | ---: | --- |
| 0.5 | 三 slot 各拿 ~1/3 | 1.000000 | 坍塌 |
| 0.1 | 全压到 slot0（0.9999） | 其余 slot 权重≈0 | 退化（单 slot 承载全部故障） |
| 0.02 | 全压到 slot0（1.0） | slot1/2 变空 | 仍是单模态 |

并且：**固定正交锚点时，$L_{match}$ 也拉不开这三类**——三类都被判给同一个最近锚点，梯度把它们一起
拉向该锚点。所以：

- **$\tau_p$ 不能制造多样性**，它只决定"已有差异时分配多锐利"。取 0.1（比门槛更锐利），并在 $M$ 确定后
  再扫 $\{0.05, 0.1, 0.2\}$。
- **原型库是表征的统计量，不是多样性的来源。** 多原型只有在 $L_{fine}+L_{coarse}$ 已经把故障类型在
  $z_s$ 中分开之后才有意义。
- 因此新增两条**预先声明的规则**（spec §4 M2 要求"若坍塌，先按预先写明的规则处理"）：
  1. `prototype_warmup_rounds=10`：前 10 轮只计算 $L_{match}$、**不用统计量更新原型库**，让表征先分开；
  2. `prototype_update_guard`：每次更新前先算候选库的 `max_pairwise_cosine` 与有效 slot 数，
     若退化则**保留旧库**并记 `degenerate_update`，绝不把坍塌统计写进去。
- 监控项（每轮日志已打印，新增两项）：`max_pairwise_cosine`、`effective_slots`、**`slot_share`**
  （单个 slot 占总权重比例）、`assignment_entropy`。**消融必须一并报告这几个量**，否则
  "M=1 vs M=4" 的差异可能只是坍塌程度不同。

$M$ 取 4 起步：基线逐类 F1 显示难点在"同类不同损伤程度"（CWRU 的 InnerRace 0.159–0.442、SEU gear 的
Miss 0.178、PU 全类 0.30–0.73），所以 $M{=}2$（一个 slot 一种"严重程度轴"）大概率不够；$M{=}6$ 在
~12k 故障样本下可能 slot 饥饿。先 4，再扫 2 与 6。

### 1.3 残差预算 $\rho$

门槛实测 `residual=0.0`：说明 $\|z_p\|<1$ 对所有样本成立，$\rho=1.0$ **完全不约束**。所以：
先用 $\lambda_r=0$ 跑 5 轮 pilot，记录每个样本 $\|z_p\|$ 的 **P90**，把 $\rho$ 设为该值（取整到 0.1），
再在 $\{\rho/2,\ \rho,\ 2\rho\}$ 上筛。这样 $\rho$ 有数据依据，不是拍脑袋。

### 1.4 损失权重：坐标式搜索，且"关掉某权重"就是消融点

先验量级（门槛单轮实测）：`fine 1.39 / coarse 0.67 / hierarchy 0.037 / match 1.07（未训练时）/
residual 0`。据此把 $\lambda_c=0.5$、$\lambda_h=0.1$、$\lambda_p=0.1$、$\lambda_r=0.05$ 作为起点，
再逐坐标扫（每次只动一个）：

| 坐标 | 扫描点 | 其中"关闭"点对应的消融 |
| --- | --- | --- |
| $\lambda_c$ | 0.1 / 0.5 / 1.0 | 0 = 去掉父语义监督（F0b 方向） |
| $\lambda_p$ | 0 / 0.1 / 0.5 | 0 = **去掉 M2（无原型匹配）** |
| $\lambda_h$ | 0 / 0.1 / 0.5 | 0 = **去掉 M3 层级一致性** |
| $\lambda_r$ | 0 / 0.05 / 0.2 | 0 = **去掉残差预算** |

**这套搜索本身就是消融矩阵**：每个坐标的"关闭点"就是 spec §7.1 要求的一行消融，不额外花算力。

## 2. VAL 选择协议

| 阶段 | 目的 | 设置 | 轮数 | patience | 种子 | 选什么 |
| --- | --- | --- | ---: | --- | --- | --- |
| P0 pilot | 校准 $\rho$、检查槽位诊断是否工作 | Setting2 全量 | 5 | 0 | 3407 | 只测 $\|z_p\|$ 分布与 slot 诊断，不看精度 |
| S 筛选 | 逐坐标选超参 | Setting2 全量 | **50** | **0**（所有配置等预算，公平比较） | 3407 | **VAL fine client_macro_f1 的最大值** |
| C 确认 | 选定配置的**全量正式结果** | Setting2 全量 | **100** | 15（AUC 判停） | 3407 | TEST 只评估一次 |
| T 压力测试 | 跨源压力 | Setting1 全量 | 100 | 15 | 3407 | TEST 一次 |

**口径说明（避免把筛选当成结果）**：

* **只有 C 与 T 阶段是可报告的结果**；P0 是诊断、S 是选参，两者的精度数字一律不进结果表。
* "全量"指：完整 Setting2 的 **14 个客户端全部参与**、完整 TRAIN/VAL/TEST
  （35,760 / 10,063 / 4,881，不抽样）、`local_max_batches=0`（不截断批次）、`participation=1.0`、
  100 轮、TEST 在最佳 checkpoint 上只评估一次。**不是 smoke test**（门禁用的是 Setting1、1 轮、
  占位超参，且在 `outputs/fedcosp_gate_setting1/`，与本次运行完全分开）。
* S 阶段仍是全客户端全数据，只是**轮数减半（50）**用于等预算比较——这不是 smoke，但也不是最终数字。

规则：

1. **只看 VAL**。TEST 只在 C/T 阶段、最佳 checkpoint 上评估一次；筛选阶段禁止看 TEST（`summary.json`
   里 TEST 字段在筛选期一律不用于决策）。
2. 筛选阶段 `patience=0`，所有配置跑满 50 轮 → 等预算比较，避免"运气好早停"的假优势。
3. 判据用 **VAL fine `client_macro_f1`**（与基线同指标）；同时记录 VAL coarse macro-F1 与 AUC 作为
   辅助证据，但不参与选择。
4. 每个坐标按"当前最优 + 新点"逐个替换，共 3 点；坐标顺序：$\lambda_c \to \lambda_p \to \lambda_h \to
   \lambda_r \to M \to \tau_p \to D_s$（先语义、后容量、最后敏感度低的）。
5. 一旦某坐标选定，后续坐标搜索期间**不再回改**（避免组合爆炸）；最终配置在 C 阶段用三 seed 确认。
6. 所有选择依据写入 `BUILD_LOG.md`，并把最终值写进正式配置（不再有 TBD）。

## 3. 消融矩阵（对齐 spec §7.1）

| 行 | 配置 | 回答的问题 | 已有/待跑 |
| --- | --- | --- | --- |
| **F0a** | `task.target=local`，每客户端私有 4/5 类头 | 本地起点 | ✅ 已有（0.7302 / 0.7788） |
| **F0b** | 全部 $\lambda=0$（只 $L_{fine}$），但聚合 $P_s$ | 普通共享表征（FedRep 风格）的收益 | 待跑 |
| **F1** | 选定超参的完整 FedCoSP（冻结骨干） | 完整方法 | 待跑 |
| −M1 | $\lambda_c=0$（去掉父语义监督） | 语义投影/父语义的作用 | 搜索点 |
| −M2 | $\lambda_p=0$ | 无原型匹配 | 搜索点 |
| −M2' | $M=1$ | **单故障中心**是否过度压缩 | 搜索点 |
| −M3h | $\lambda_h=0$ | 层级一致性 | 搜索点 |
| −M3r | $\lambda_r=0$ | 残差预算 | 搜索点 |
| −M3p | 私有 adapter 只输入 $z_s$（**需代码开关**） | 私有旁路是否必要（spec §3.3 要求消融） | 待实现 |
| **F2** | + 高层共享 LoRA | 内部表征适配的增益 | 未实现 |
| **F3** | 全参微调 | 上限与成本敏感性 | 未实现 |

所有消融行必须同时报告：fine macro-F1（主）、coarse macro-F1（辅）、`effective_slots`、`slot_share`、
`max_pairwise_cosine`、通信字节数、显存与耗时。

## 4. 计算预算

实测：Setting2 每轮 1.63 min → 50 轮 ≈ 1.4 h，100 轮 ≈ 2.7 h；4 张 A6000 全空。

| 阶段 | 运行数 | GPU 小时 | 4 卡墙钟 |
| --- | ---: | ---: | ---: |
| P0 pilot | 1 | 0.2 | 5 min |
| S 筛选（7 坐标 × ~3 点 + F0b） | ~22 | 31 | ~8 h |
| C 确认（F0b + F1，各 1 seed） | 2 | 5.4 | ~1.5 h |
| T 压力测试（Setting1） | 1 | 4.3 | ~1.2 h |
| 消融确认（−M2、−M2'、−M3h、−M3r，各 1 seed） | 4 | 11 | ~3 h |
| **合计** | ~30 | **~52** | **~14 h** |

多种子补跑（若方法有效再追加）：每个配置 +2 seed × 2.7 h。

F2/F3 另计（F2 需先做 LoRA 注入可行性，F3 需改显存策略）。

## 3b. 三个模块的覆盖情况

按 spec §7 的里程碑 4「Full FedCoSP = M1+M2+M3 联合」，2026-10-26 完成 topology 后**三项齐备**：

| 模块 | 子项 | 状态 |
| --- | --- | --- |
| **M1** 语义投影 | $\pi_i$、$P_i$、$\mathcal L_{coarse}$ | ✅ |
| **M2** 多原型 | 原型库、软分配 $\mathcal L_{match}$、slot 聚合 + warm-up + 坍塌守卫 | ✅ |
| **M3** 层级个性化 | 私有 adapter + 私有 fine head | ✅ |
| M3 | 层级一致性 $\mathcal L_{hier}$（JS） | ✅ |
| M3 | 残差预算 $\mathcal L_{res}$ | ✅ |
| **M3** | **本地拓扑保持 $\mathcal L_{topo}$ + $T_i$** | ✅ 2026-10-26 实现（warm-up 快照来源） |

$T_i$ 的实现要点（与 spec §4 M3 同步）：

- 联合表征取 $[z^s,z^p]$ 的**拼接**（$D_s\neq D_p$ 时才成立，相加无定义）；
- $T_i$ 是 $K_i\times K_i$ 的余弦 Gram，TRAIN 缺席类的行列填 0 并记录，损失只取本批出现类的子矩阵；
- 来源固定为本地 warm-up 快照：保存状态 → 本地训练 `topology_warmup_epochs` 轮（只用
  $\mathcal L_{fine}+\lambda_c\mathcal L_{coarse}$）→ 无梯度遍历求 $T_i$ → **恢复状态**。
  锚点属隐私侧资产，永不上行。

warm-up 的额外开销：3 epoch 训练 + 1 次前向 ≈ 每轮 Setting2 全量的 3.5 倍 ≈ **6 min/次运行**。


## 5. 需要新增的代码（约 40 行 + 测试）

| 项 | 位置 | 说明 |
| --- | --- | --- |
| `fedcosp.prototype_warmup_rounds` | `server_fedcosp.run_round` | 前 N 轮跳过 `update_from_stats`，原型库保持正交锚点 |
| `fedcosp.prototype_update_guard` + 阈值 | 同上 + `PrototypeBank` | 候选库退化时保留旧库并记 `degenerate_update`；阈值必须显式配置 |
| `slot_share` / `assignment_entropy` 诊断 | `PrototypeBank.diagnostics` | 消融可比性的必要条件 |
| 私有旁路开关（`private_inputs`） | `FedCoSPModel` | 支持 `h+zs`（默认）与 `zs-only` 两种，用于 −M3p 消融 |
| `--set` 支持嵌套（已完成 ✅） | `exp/exp_fedcosp.py` | 便于逐坐标覆盖 |

## 6. 待你确认的 6 个决定

1. **结构维度**：$D_s=128$、$D_p=128$（要不要先只跑 128，省掉 256 那一点？）
2. **$M$ 起步 4**，再扫 {2, 6}；$\tau_p$ 起步 0.1，再扫 {0.05, 0.2}
3. **新增两个规则**：`prototype_warmup_rounds=10`、`prototype_update_guard`（含 0.999 阈值）——这是对方法行为
   的实质约定，需要你同意后我才写进代码与 spec
4. **$\rho$ 用 pilot 的 P90 校准**（而不是直接定死 1.0）
5. **搜索预算**：50 轮筛选 + 3 点/坐标，总 ~85 GPU 小时（4 卡约 22 h）
6. **种子冻结**为 {3407, 2025, 7777}

## 7. 确认后的执行顺序

```bash
# P0：校准 rho + 检查槽位诊断（5 轮，约 8 min）
python run_fedcosp.py --config configs/fedcosp/rotatebearing_fedcosp_setting2_proposed.json \
  --rounds 5 --set evaluation.patience=0 --set fedcosp.loss_weights.residual=0 \
  --output-dir outputs/p0_pilot

# S：逐坐标筛选（每个 50 轮，4 卡并行）
python run_fedcosp.py --config ...proposed.json --rounds 50 --set evaluation.patience=0 \
  --set fedcosp.loss_weights.match=0.1 --output-dir outputs/s_match_0p1

# C：确认（100 轮 × 3 seed，正式结果）
python run_fedcosp.py --config ...final.json --rounds 100 --seed 3407 \
  --output-dir outputs/final_seed3407
```
