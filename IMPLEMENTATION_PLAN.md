# FedCoSP 代码迁移与实施方案

> 状态：第一步代码迁移已完成；第二步联邦数据读取尚未开始，2026-10-11。本文规定本地开发、Git 同步和服务器验证的固定边界。

## 1. 已确定的基础条件

- **目标工程**：`E:\Code\FedCoSP`。
- **迁移来源**：`E:\Code\time-series-lib` 的干净提交 `001f421bb716e0f48112fba2505f9359b468703b`。不带入来源目录当前未提交改动，也不直接修改来源目录。
- **首批正式数据**：`E:\Code\RotateBearing\00Base\Setting2`，14 个客户端；每个输入为单通道 `[N, 1024, 1]`、10 kHz、50% 窗口步长。
- **压力测试数据**：`Setting1` 的 5 客户端组合，用于更强的跨数据源异质性。
- **共享语义任务**：`normal=0`，所有细粒度故障为 `fault=1`。每个客户端同时保留原来的 4/5 类本地诊断标签。
- **预训练主骨干**：MOMENT-1-base，以 embedding 模式接入；Transformer 与其他已保留模型作为从零训练对照。Graphformer 家族（模型与图机制）已于 2026-10-11 删除，见 `MIGRATION_MANIFEST.json` 的 `removals`。
- **服务器 GPU**：NVIDIA A6000；通过已配置的 SSH 可直接登录。
- **服务器项目目录**：`/home/fwl/Project/fedcosp`。
- **服务器数据根目录**：`/home/fwl/Project/dataset/RotateBearing`；联邦数据读取从其 `00Base/Setting1` 或 `00Base/Setting2` 子目录定位客户端数据。
- **服务器运行环境**：现有 PyTorch 环境。每次验证先记录 Python、torch、CUDA 和 GPU 信息，不在未记录的情况下更换环境或安装依赖。

数据细节、标签映射和预处理限制见 `DATASET_AUDIT_ROTATEBEARING.md`。MOMENT 的接入边界见 `MOMENT_BACKBONE_DECISION.md`。

## 2. 实施原则

1. 先迁移可复用代码，再加联邦数据层和联邦训练层；不在旧训练流程中混入大量 server/client 分支。
2. 联邦训练层必须能驱动已有的、满足分类输入协议的模型；不让 FedAvg 与某个特定模型实现绑定。
3. 正式实验直接使用完整 `Setting2` 数据和预先写入配置的训练轮数、客户端数与随机种子。服务器的一轮一 epoch 验证只用于检查本轮代码是否可运行，不产生或报告实验结论。
4. 代码保持平铺、直接：函数只封装重复且有明确边界的逻辑；配置使用 JSON；不引入 Flower、Ray、分布式 RPC、注册器层级或不必要的策略类。
5. 每次迁移、接口变更、配置变更和验证结论都追加到 `BUILD_LOG.md`，不覆盖已有记录。

## 3. 每轮本地—服务器验证流程

每轮代码工作严格采用以下三个步骤，Git 是唯一同步方式；不通过手工复制文件、scp 或直接编辑服务器代码。

### 步骤 1：本地编写代码

- 仅在 `E:\Code\FedCoSP` 修改代码、配置和文档。
- 修改完成后，在本地做静态检查和必要的接口检查；这类检查不构成实验。
- `BUILD_LOG.md` 记录本轮变更、已知限制和待服务器验证的提交。
- 提交前确认工作区只包含本轮相关文件。

### 步骤 2：Git 上传，服务器拉取

```text
本地：git add <本轮文件> -> git commit -> git push origin master
服务器：cd /home/fwl/Project/fedcosp -> git pull --ff-only origin master
```

服务器拉取后必须记录 `git rev-parse HEAD`，并与本地已推送提交一致。发生未提交改动、非快进拉取或提交不一致时，本轮停止验证；先在本地解决 Git 状态，再重新执行本步骤。

### 步骤 3：服务器验证与本地修复循环

服务器验证使用 Setting1 的全部 5 个客户端、1 个全局联邦轮次、每个参与客户端 1 个本地 epoch：

```text
dataset.root             = /home/fwl/Project/dataset/RotateBearing
dataset.base_dir         = 00Base
dataset.setting          = Setting1
federated.rounds         = 1
federated.local_epochs   = 1
federated.participation  = 1.0
```

通过条件是：进程以零退出码结束、5 个客户端均完成本地训练和聚合、没有 traceback，并写出本轮预期的日志与 checkpoint。该验证使用完整 Setting1 数据，但只运行一轮一 epoch；它是代码门槛，不能进入实验结果、消融表或模型选择。

验证前记录 `nvidia-smi`、Python 版本、`torch.__version__`、`torch.version.cuda`、`torch.cuda.get_device_name(0)`、执行命令和 Git commit。验证失败时，记录完整 traceback、服务器 commit、配置和环境信息到本地 `BUILD_LOG.md`，随后只在本地修改代码并从步骤 1 重新开始；不在服务器工作树上直接修补代码。

推荐新增专用配置 `configs/fedcosp/server_validation_setting1.json`。它仅覆盖数据路径、Setting1、`rounds=1`、`local_epochs=1`、全参与和验证输出目录；正式 Setting2 的轮数、epoch、随机种子和结果配置不得被这个文件覆盖。

## 4. 三步基础建设

### 第一步：迁移已有代码

目标是把现有时序分类能力完整、可追溯地移入 FedCoSP，以减少重新实现和参数不一致。

迁移清单：

| 来源 | 目标 | 用途 |
| --- | --- | --- |
| `models/` | `models/` | 已有分类模型，包括 Transformer、CNNLSTM、WDCNN、PatchTST、iTransformer 等；时序基础编码层保留，Graphformer 家族已删除。 |
| `layers/` | `layers/` | 已有模型依赖层。 |
| `utils/` | `utils/` | 指标、随机种子、训练辅助函数。 |
| `data_provider/` | `data_provider/` | 原有单机 `.npy` 数据读取与 padding 约定。 |
| `exp/exp_basic.py`、`exp/exp_classification.py` | `exp/` | 单机分类参考训练流程。 |
| `run.py`、`requirements.txt` | 根目录 | 上游单机复现入口与依赖基线。 |

不迁移 `checkpoints/`、`results/`、`log/`、`analyze/`、`tutorial/`、实验输出和与分类无关的脚本。每个复制文件记录来源相对路径、来源提交和 SHA-256，写入 `MIGRATION_MANIFEST.json`。迁移后的代码先保留原有 import 路径和单机行为；联邦功能全部在新增文件中实现。

迁移完成条件：完整迁移清单可追溯；上游分类入口的 import 能在新工程解析；不以缩减数据集的训练成绩作为迁移验收。

### 第二步：增加联邦数据读取

目标是在不改写 `E:\Code\RotateBearing\00Base` 的前提下，为每个客户端产生独立 TRAIN、VAL、TEST DataLoader，并同时提供本地细粒度标签与共享二分类标签。

新增文件限定为：

```text
data_provider/
├── federated_dataset.py   # 客户端 Dataset、标签映射、collate
├── federated_data.py      # Setting 解析与 DataLoader 构建
└── dataset_audit.py       # 只读审计入口
configs/fedcosp/
└── rotatebearing_setting2.json
```

核心接口：

```python
class FederatedNpyDataset(torch.utils.data.Dataset):
    def __init__(self, client_dir: str, split: str, local_map: dict, semantic_map: dict): ...
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...
    # x: [L, C] float32
    # local_y: [1] int64，原始 4/5 分类
    # semantic_y: [1] int64，normal/fault 二分类

def federated_collate(batch):
    # -> x:[B,L,C], local_y:[B,1], semantic_y:[B,1], padding_mask:[B,L]
    ...

def build_client_loaders(cfg: dict) -> dict[str, dict[str, torch.utils.data.DataLoader]]:
    # -> {client_id: {'train': ..., 'val': ..., 'test': ...}}
    ...

def audit_setting(data_root: str, setting: str) -> dict:
    # 只读检查形状、dtype、有限值、标签、split 约定和样本数
    ...
```

`TRAIN` 可以 shuffle；`VAL` 与 `TEST` 必须固定顺序。读取时统一将 CWRU/PU 的 `float64` 转为 `float32`，标签转为 `int64`。`*_ids.npy` 只作来源追踪，不作为窗口唯一 ID 或训练特征。

迁移前已有的单机 `data_provider()` 保持不变；联邦读取只调用 `build_client_loaders()`。这可以避免影响已有模型和脚本。

### 第三步：增加通用联邦学习代码

目标是让 FedAvg 等基础联邦算法能够使用任一已迁移、符合分类调用协议的模型训练和调试，而不改变这些模型本身的算法结构。

新增目录：

```text
federated/
├── aggregation.py     # 参数提取、FedAvg、可选 FedProx 项
├── client.py          # 单客户端局部训练和评估
├── server.py          # 广播、轮次调度、聚合、checkpoint
├── model_io.py        # 统一现有模型的分类前向输出
└── metrics.py         # 客户端级与汇总指标
exp/
└── exp_federated.py   # 从配置创建模型、数据、客户端和服务器
run_federated.py       # 联邦训练唯一入口
```

核心接口：

```python
def forward_classification(model, x, padding_mask) -> torch.Tensor:
    # 调用现有分类模型；返回 logits:[B,K]
    # 兼容直接 logits 和 (logits, ...) 两类上游输出。
    ...

def get_trainable_state(model) -> dict[str, torch.Tensor]: ...
def load_trainable_state(model, state: dict[str, torch.Tensor]) -> None: ...

def fedavg(states: list[dict[str, torch.Tensor]], num_examples: list[int]) -> dict[str, torch.Tensor]: ...

class FederatedClient:
    def __init__(self, client_id, model, loaders, cfg, device): ...
    def train_round(self, shared_state, round_idx: int) -> dict: ...
    def evaluate(self, split: str) -> dict: ...

class FederatedServer:
    def __init__(self, initial_state, clients, cfg): ...
    # initial_state 是可聚合参数的 CPU 状态字典；服务器不持有模型实例
    def run_round(self, round_idx: int) -> dict: ...
    def fit(self) -> dict: ...
```

第一版支持 `local_only`、`fedavg`，并预留 `fedprox` 配置项。所有基础联邦算法先训练共享 `normal/fault` 任务，因此分类头固定为 2 类，参数形状在客户端间一致。每轮根据客户端 TRAIN 样本数加权；只用 VAL 选择最佳 checkpoint，TEST 只在最终模型确定后评估。

“任意已有模型”指迁移后能够接受分类输入 `model(x, padding_mask, None, None)` 或可由 `forward_classification()` 以少量显式分支适配的模型。遇到输入协议不同的模型，只在 `model_io.py` 增加一个可见的适配分支，不向模型内部加入联邦代码。

## 5. MOMENT 与现有模型的实验定位

MOMENT-1-base 是正式全量实验的预训练主骨干：

```text
x [B,1024,1] -> transpose -> MOMENT embedding [B,D] -> 2-class semantic head
```

第一轮正式实验直接使用完整 `Setting2` 与 MOMENT-1-base。MOMENT-1-small 仅在安装后用来排查加载、输入维度或设备问题，不能进入结果表、消融表或模型选择。Transformer、CNNLSTM、WDCNN 等已保留模型在同一全量协议下作为从零训练模型对照。

在第三步完成前，不实现共享–私有模块、多原型损失、LoRA、adapter 或全模型微调；这些属于基础联邦基线稳定后的 FedCoSP 方法阶段。

## 6. 正式实验协议

基础联邦代码完成后，正式实验按以下顺序运行：

1. 每客户端 local-only 二分类基线。
2. 同一模型的 FedAvg 二分类基线。
3. MOMENT-1-base 与至少一个从零训练模型的完整对比。
4. 必要时加入 FedProx，区分统计异质性和优化不稳定性。

全部使用完整 Setting2、完整客户端集合和预注册的随机种子。报告每客户端 accuracy、macro-F1、balanced accuracy、fault F1、ROC-AUC、客户端宏平均、最差客户端和跨种子均值/标准差。模型选择指标为验证集客户端宏平均 macro-F1，不使用 test 指标进行早停或调参。

`Setting1` 只在上述基线完成后作为压力测试，不与 Setting2 混合计算一个总分。

## 7. 后续 FedCoSP 方法阶段

基础联邦实验完成后，再按顺序实现：

1. MOMENT 共享语义头与客户端私有 4/5 类诊断头。
2. 小型共享/私有 adapter；服务器只聚合明确列出的共享参数。
3. 基于 `normal/fault` 语义的单原型统计与聚合。
4. 多原型分配、槽位对齐和完整 FedCoSP 损失。

每一项都必须在同一完整 Setting2 实验协议下与前一阶段比较。原型数量、匹配规则、损失公式和 MOMENT 是否部分解冻仍是后续待确定的算法决策，不在基础联邦代码阶段自行假定。

## 8. 目录与配置

```text
FedCoSP/
├── IMPLEMENTATION_PLAN.md
├── BUILD_LOG.md
├── DATASET_AUDIT_ROTATEBEARING.md
├── MOMENT_BACKBONE_DECISION.md
├── MIGRATION_MANIFEST.json          # 第一步生成
├── run.py                           # 迁移的单机入口
├── run_federated.py                 # 第三步新增
├── data_provider/
├── models/
├── layers/
├── utils/
├── exp/
├── federated/
├── configs/fedcosp/
│   ├── rotatebearing_setting2.json       # 正式实验配置
│   └── server_validation_setting1.json   # 服务器一轮一 epoch 验证配置
├── scripts/federated/               # 联邦实验启动脚本（bash，参数写在脚本顶部）
├── tests/
└── outputs/                         # 日志、checkpoint、实验结果；不纳入迁移源
```

启动脚本与 JSON 配置的关系：JSON 是基线配置，bash 脚本把本轮要用的参数以 `--flag $变量` 的形式传给
`run_federated.py`；实际生效的配置会写成 `config_effective.json` 与结果放在一起。参数优先级为
命令行 > 环境变量 `FEDCOSP_DATA_ROOT` > JSON 配置。

联邦配置使用 JSON，至少包含：

```json
{
  "dataset": {"root": "E:/Code/RotateBearing/00Base", "setting": "Setting2"},
  "task": {"shared": "normal_fault"},
  "model": {"name": "MOMENT", "model_id": "AutonLab/MOMENT-1-base", "revision": "<pinned>"},
  "federated": {"algorithm": "fedavg", "rounds": 0, "local_epochs": 0, "participation": 1.0},
  "evaluation": {"selection_metric": "client_macro_f1"},
  "seed": 3407
}
```

其中 `rounds` 和 `local_epochs` 必须由正式实验计划填入具体值，不能把示例中的零当作默认值。

## 9. 构建日志要求

`BUILD_LOG.md` 是实施过程的唯一构建记录。每条记录包含：日期、阶段、变更文件、来源或输入、验证方式、结果、未解决问题和下一步。代码实施人员在每次提交前追加一行或一个小节；只追加，不改写既有事实记录。

服务器验证记录还必须包含：本地与服务器 Git commit、服务器项目目录、数据 setting、全局轮次、本地 epoch、参与客户端数、执行命令、GPU/torch/CUDA 信息、退出码、checkpoint 路径，以及成功或失败的完整结论。失败记录必须保留 traceback；修复提交须引用它所修复的失败记录。

## 10. 当前边界

第一步迁移已完成并有 `MIGRATION_MANIFEST.json` 记录。迁移的分类闭包可用，但原样保留的 `run.py` 仍因未迁移的非分类 `exp_*` 模块不能直接运行；后续联邦入口以新增的 `run_federated.py` 为准，不依赖该入口。

下一步是第二步联邦数据读取。每次后续代码提交都须先走本地—Git—服务器的三步流程；当前不连接服务器、不安装 MOMENT、不下载权重、不更改数据文件。
