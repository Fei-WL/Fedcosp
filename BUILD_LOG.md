# FedCoSP 构建日志

本文件只追加实施事实，不记录尚未执行的工作。每次代码迁移、配置变更、依赖变更、验证或正式实验启动后，实施人员按下表追加记录。

| 日期 | 阶段 | 变更或执行内容 | 来源/输入 | 验证与结果 | 状态 | 下一步 |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-10-10 | 方案 | 重写总体实施方案：以代码迁移、联邦数据读取、通用基础联邦学习三步为主线；明确全量 Setting2 正式实验与代码自检的边界。 | `E:\Code\time-series-lib`、`E:\Code\RotateBearing\00Base` 的既有审查结论 | 仅文档修改；未复制代码、未安装依赖、未修改数据。 | 完成 | 等待方案确认后，由实施人员执行第一步迁移。 |
| 2026-10-10 | 第一步迁移 | 从来源提交 `001f421b` 迁入 94 个文件（`models/` 46、`layers/` 26、`utils/` 12、`data_provider/` 5、`exp/` 3、`run.py`、`requirements.txt`），生成 `MIGRATION_MANIFEST.json`；新建项目内 `.venv` 并补齐 einops / reformer-pytorch / sktime / patool。 | `E:\Code\time-series-lib` 干净提交 `001f421bb716e0f48112fba2505f9359b468703b`（不带入工作区未提交改动） | 94/94 文件与提交对象字节一致；分类入口依赖闭包全部导入成功；5 个分类模型在 `[8,1024,1]` 上输出 `[8,2]`。工程自检，未使用任何数据集、未训练、不产生实验结果。 | 完成（含 1 项未解决问题） | 未解决问题见下方明细；随后进入第二步联邦数据读取。 |
| 2026-10-10 | 环境调整 | 删除项目内 `.venv`，改用本机 base Anaconda `D:\Python\Anaconda\python.exe`（torch 2.3.1+cpu）；把 einops / reformer-pytorch / sktime / patool 装进 base 环境，未改动任何已装版本；在 base 环境重跑导入验收。 | 实施确认：直接用本地 torch，本机不做训练，正式运行在部署机 | 重跑结果与首轮一致：94/94 字节一致、模块导入 89/92、分类入口闭包全部成功、5 个模型 `[8,1024,1]`→`[8,2]`、`import run` 仍失败。自检以 `PYTHONDONTWRITEBYTECODE=1` 运行，项目内无 `__pycache__`。 | 完成 | 更新 `MIGRATION_MANIFEST.json` 的环境段与校验值。 |
| 2026-10-11 | 方案 | 增加固定的本地—Git—服务器验证流程：服务器 A6000、项目 `/home/fwl/Project/fedcosp`、数据 `/home/fwl/Project/dataset/RotateBearing`；每轮使用 Setting1 的 5 客户端，运行 1 个全局轮次和每客户端 1 个本地 epoch。 | 用户提供的服务器与同步约束 | 仅更新方案与日志；未连接服务器、未推送代码、未拉取代码、未运行训练。 | 完成 | 后续代码修改按新三步流程验证。 |
| 2026-10-11 | Git 同步 | 本地 origin 从 HTTPS 改为 SSH；修正本日志中 `MIGRATION_MANIFEST.json` 的校验值为仓库 LF 版本；提交并推送方案更新与日志修正。 | 方案 §3 本地—Git—服务器三步流程 | 本地 SSH 认证与 `git ls-remote` 通过；提交推送后由 A6000 执行 `git pull --ff-only`。 | 完成 | 按方案 §3 步骤 3 在 A6000 上验证第一阶段代码。 |
| 2026-10-11 | 第一阶段验收 | 新增 `tests/verify_phase1_migration.py`：迁移清单 SHA-256/blob 追溯、迁移模块导入与分类入口闭包、`[B,L,C]`+padding_mask→`[B,K]` 协议自检；本地（base Anaconda，CPU）先跑通。 | 方案 §4 第一步迁移完成条件、§3 三步流程 | 本地：94/94 校验通过、导入 89/92（3 个已知缺口）、闭包全通过、5 个模型 `[8,1024,1]`→`[8,2]`，VERDICT: PASS。工程自检，不含数据与训练。 | 完成 | 推送后在 A6000 的 conda torch 环境复跑。 |
| 2026-10-11 | 第一阶段验收 | A6000 复跑同一脚本：`git pull --ff-only` 到 `1d27658` 后以 conda torch 环境执行 `tests/verify_phase1_migration.py --source-repo /home/fwl/Project/time-series-lib`。 | 提交 `1d27658`、服务器 `/home/fwl/Project/fedcosp`、来源仓库 `/home/fwl/Project/time-series-lib` | 退出码 0，VERDICT: PASS：94/94 目标文件与来源提交 blob 一致；分类入口闭包 7 项全通；5 个模型在 cuda:2 上 `[8,1024,1]`→`[8,2]`。第一阶段验收完成。 | 完成 | 进入第二步联邦数据读取；先处理下方记录的服务器根分区写满问题。 |
| 2026-10-11 | 环境告警 | 检查服务器磁盘时发现根分区 `/dev/nvme1n1p2` 已 100% 占用（1.9T 用满、可用 0），`/tmp` 位于该分区，写日志即报 `No space left on device`。 | `df -h`、验证脚本执行时的 tee 报错 | 项目目录与数据在 `/home`（剩 1.3T）不受影响；未清理任何文件，未判断归属。 | 待处理 | 需要用户确认后再清理或迁移 `/tmp`。 |

## 第一步迁移记录（2026-10-10）

### 来源与提取

- 来源提交：`001f421bb716e0f48112fba2505f9359b468703b`（subject `test`，提交时间 2026-09-13T17:34:49+08:00）。迁移时来源工作区处于 dirty 状态，有 4 处已修改（`analyze/build_efficiency_excel.py`、`analyze/profile_efficiency.py`、`scripts/classification/SEU/multiseed/Graphformer.sh`、`scripts/classification/efficiency/run.sh`）和 1 处未跟踪（`analyze/to_vertical_blocks.py`）；这些路径都不在迁移范围内，未带入，来源目录未被修改。
- 提取方式：对每个文件执行 `git cat-file blob <sha>` 写出原始字节，再回算 git blob 哈希与 SHA-256 与提交对象比对。
- 首轮尝试 `git archive` + tar 失败：来源仓库 `core.autocrlf=true`，`git archive` 把 94 个文件中的 90 个从 LF 改写成 CRLF，校验不一致。该方式已弃用，结论记录在 manifest 的 `source.rejected_method`。
- 文件校验值：每个文件的来源相对路径、目标相对路径、来源提交、大小、SHA-256、git blob SHA-1 全部记入 `MIGRATION_MANIFEST.json`（94 条）。该文件的规范形态是仓库里的 LF 版本：48,858 字节，SHA-256 `e3d539a7f3389e5781a817164b18d75d22f2c9a5d89a0607843b6104ce811986`（Linux 检出即 A6000 上的值与此一致）。Windows 工作区因本地 `core.autocrlf=true` 落成 CRLF 版本（50,098 字节，SHA-256 `483577f6f24be971433467f12d567354f0dca7609b10aa3a62f7bcadcf2ff2b1`），两者 JSON 内容逐字段相同；校验以 LF 版本为准。

### 迁移范围

- 实际迁入：`run.py`、`requirements.txt`、`models/`（46）、`layers/`（26）、`utils/`（12）、`data_provider/`（5）、`exp/__init__.py`、`exp/exp_basic.py`、`exp/exp_classification.py`，共 94 个文件；目标相对路径与来源相对路径一一对应。
- 未迁入目录：`checkpoints/`、`results/`、`log/`、`analyze/`、`tutorial/`、`scripts/`、`pic/` 及实验输出、非分类脚本。
- 未迁入的 `exp/` 文件：`exp_long_term_forecasting.py`、`exp_imputation.py`、`exp_short_term_forecasting.py`、`exp_anomaly_detection.py`（非分类任务），以及 `exp_classification_cl.py`、`exp_classification_v2.py`（分类变体，但方案清单只列了 `exp_basic.py` 与 `exp_classification.py`；按本轮确认结论严格不迁）。
- 超出方案清单的唯一一处：`exp/__init__.py`（0 字节包标记文件，随 `exp/` 目录一并带入，不引入行为或依赖）。

### 验证方式与结果（工程自检）

1. **字节一致性**：94/94 文件与来源提交对象完全一致（git blob 哈希 + SHA-256 双重比对）。
2. **模块导入扫描**：92 个模块（94 个文件去除 `run.py` 与 `requirements.txt`）中 89 个导入成功，3 个失败，且都不在分类入口闭包内、也未被任何迁移代码引用：`models.Roformer`（上游文件使用 transformers 包内部相对导入，脱离 transformers 无法独立导入）、`layers.DAGCN`（依赖 `torch_geometric`，requirements.txt 未声明）、`utils.ADFtest`（依赖 `arch`，requirements.txt 未声明）。未追加这些未声明依赖。
3. **分类入口依赖闭包**：`exp.exp_basic`、`exp.exp_classification`、`data_provider.data_factory`、`utils.tools`、`utils.losses`、`models` 以及 `Exp_Classification` 符号全部解析成功。
4. **分类输入形状自检**：用 `run.py` 的真实 argparse 默认值构造模型，在随机张量上做单次前向：`CNNLSTM`、`WDCNN`、`Transformer`、`GraphformerTFCE`、`GraphAttentionConv` 均接受 `[8,1024,1]` + `padding_mask[8,1024]` 并输出 `[8,2]` logits；其中 `GraphformerTFCE`、`GraphAttentionConv` 返回 tuple，第三步的 `forward_classification()` 必须处理这种输出。
5. **上游单机入口**：`import run` 失败，见未解决问题 1。

以上均为工程自检，不含数据集、不含训练、不产生实验结果或比较表。

### 运行环境

- 解释器：本机 base Anaconda `D:\Python\Anaconda\python.exe`（Python 3.12.3，torch 2.3.1+cpu、numpy 1.26.4、pandas 2.2.2、scikit-learn 1.4.2、scipy 1.13.1、matplotlib 3.8.4）。首轮建的项目内 `.venv` 已按实施确认删除：直接用本地 torch，且本机不承担训练，正式运行在部署机上进行。
- 为满足导入验收新增到 base 环境的包：einops 0.8.2、reformer-pytorch 1.4.4、sktime 1.2.0、patool 4.1.0，及传递依赖 axial-positional-embedding 0.3.12、local-attention 1.11.2、product-key-memory 0.3.0、colt5-attention 0.11.2、hyper-connections 0.4.2、scikit-base 1.1.1。安装用约束文件固定 torch==2.3.1 / numpy==1.26.4 / pandas==2.2.2 / scipy==1.13.1 / scikit-learn==1.4.2，未改动任何已装版本（reformer-pytorch 的传递依赖曾试图拉入第二份 124 MB 的 torch，已被约束拦下）。
- 导入验收在 base 环境下重跑，结果与首轮一致（见验证 1–5）；自检以 `PYTHONDONTWRITEBYTECODE=1` 运行，项目目录内不产生 `__pycache__`。
- `requirements.txt` 是上游旧 pin（torch==1.7.1、numpy==1.23.5、sktime==0.16.1 等），在当前 Python 3.12 下未按旧 pin 安装；实际验证版本已记入 manifest 的 `verification.environment`。未改动 `requirements.txt`，以保持迁移文件与来源逐字节一致。

### 未解决问题

1. **`import run` 失败**（本轮唯一未满足项）：`run.py` 顶部除 `exp_classification` 外还 import 了 6 个未迁移模块，报 `ModuleNotFoundError: No module named 'exp.exp_long_term_forecasting'`。因此分类入口模块本身可解析，但 `run.py` 作为整体不可导入、不可直接运行。可选解法：(a) 后续补迁这 6 个 `exp_*.py`（它们只依赖已迁入的 `utils/`、`data_provider/`、`exp_basic`，不引入新依赖）；(b) 在第二/三步为分类任务提供新的入口脚本，`run.py` 仅作来源留档。
2. 3 个模块在声明依赖基线下不可导入（见验证 2），属已知缺口。
3. `.gitignore` 目前只有一行 `checkpoints`，未覆盖 `__pycache__/`、`*.pyc`、`outputs/`；第二/三步产生训练输出后容易被误提交。首轮建的 `.venv` 已删除，不再是问题。

### 下一步

进入第二步：在不改写 `E:\Code\RotateBearing\00Base` 的前提下新增 `data_provider/federated_dataset.py`、`data_provider/federated_data.py`、`data_provider/dataset_audit.py` 与 `configs/fedcosp/rotatebearing_setting2.json`，为 14 个客户端构建 TRAIN/VAL/TEST DataLoader，并同时提供本地 4/5 类标签与 `normal/fault` 共享标签。

## 第一阶段服务器验证记录（2026-10-11）

按方案 §3 的三步流程执行。第一阶段是代码迁移验收，**不涉及数据集、setting、联邦轮次、参与客户端和 checkpoint**；这些字段从第二、三步的验证记录开始填写。

### Git 一致性

- 本地提交：`1d27658ed8abedc03d872508620701183710503c`（`test: 新增第一阶段迁移验收脚本并在本地跑通`），其父提交 `bbe4461`。
- 服务器项目目录：`/home/fwl/Project/fedcosp`。`git pull --ff-only origin master` 前工作区无未提交改动，拉取为快进（`bbe4461..1d27658`），拉取后 `git rev-parse HEAD` = `1d27658ed8abedc03d872508620701183710503c`，与本地一致。

### 服务器环境

- 解释器：`/home/fwl/miniconda3/envs/torch/bin/python`，Python 3.7.12。
- `torch` 1.13.1+cu116，`torch.version.cuda` = 11.6，`torch.cuda.is_available()` = True，共 4 张 NVIDIA RTX A6000（驱动 595.71.05 / CUDA 13.2）。
- 验证时显存空闲：gpu0 3.3 GiB、gpu1 3.3 GiB、gpu2 47.1 GiB、gpu3 47.1 GiB（gpu0/gpu1 被 vLLM 占用，gpu3 有训练进程在跑）；`--device auto` 因此选中 `cuda:2`。
- 该环境已具备 einops 0.6.1、reformer-pytorch 1.4.4、sktime 0.19.2、patool 1.12、scikit-base 0.4.6、numpy 1.21.6、pandas 1.3.5、scipy 1.7.3、scikit-learn 1.0.2；**未安装任何依赖、未改动环境**。

### 执行命令与结果

```text
cd /home/fwl/Project/fedcosp
git pull --ff-only origin master
~/miniconda3/envs/torch/bin/python tests/verify_phase1_migration.py --source-repo /home/fwl/Project/time-series-lib
```

退出码 **0**，`VERDICT: PASS`。

1. **迁移清单可追溯**：94/94 目标文件 SHA-256 一致；来源仓库 `/home/fwl/Project/time-series-lib` 解析到提交 `001f421bb716e0f48112fba2505f9359b468703b`，94/94 blob 与来源提交对象一致。这是在另一台机器、另一份来源克隆上独立复核的结果。
2. **迁移模块导入与分类入口闭包**：92 个迁移模块导入 89 个；3 个失败均为已记录缺口且不在分类闭包内——`layers.DAGCN`（缺 `torch_geometric`）、`models.Roformer`（上游相对导入，服务器上抛 `ValueError` 而非 `ImportError`，成因相同）、`utils.ADFtest`（该环境先缺 `statsmodels`，本机缺 `arch`）。分类入口闭包 `exp.exp_basic`、`exp.exp_classification`、`data_provider.data_factory`、`utils.tools`、`utils.losses`、`models` 与 `Exp_Classification` 符号全部 ok；`import run` 仍因 6 个未迁移的非分类 `exp_*` 模块失败（方案 §10 已规定后续以新增 `run_federated.py` 为准）。
3. **分类输入协议**：`CNNLSTM`、`WDCNN`、`Transformer`、`GraphformerTFCE`、`GraphAttentionConv` 在 `cuda:2` 上以 `[8,1024,1]` + `padding_mask[8,1024]` 前向，全部输出 `[8,2]`；`GraphformerTFCE` 与 `GraphAttentionConv` 返回 tuple，第三步 `forward_classification()` 必须处理。

本次为代码门槛验证，使用随机张量，不含数据集、不含训练、不含 checkpoint，不能进入实验结果、消融表或模型选择。

### 本轮新增未解决问题

1. **服务器根分区写满**：`/dev/nvme1n1p2`（挂载 `/`，1.9T）已 100% 占用、可用 0，`/tmp` 就在该分区上，验证时 `tee` 直接报 `No space left on device`。项目目录与数据都在 `/home`（剩 1.3T），当前不受影响，但后续 pip 安装、临时文件、部分库的缓存会失败。未清理任何文件，也未判断文件归属，等确认后再处理。

## 记录规则

- 迁移记录必须给出来源提交、来源相对路径、目标相对路径和文件校验值。
- 数据读取记录必须说明使用的 setting、客户端数、标签映射版本和只读确认。
- 联邦训练记录必须给出配置文件、完整数据范围、模型、随机种子和 checkpoint 位置。
- 代码自检仅记录为工程检查，不能写入实验结果或比较表。
