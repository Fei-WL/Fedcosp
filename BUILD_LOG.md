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
| 2026-10-11 | 第二步数据读取 | 新增 `data_provider/federated_dataset.py`、`data_provider/federated_data.py`、`data_provider/dataset_audit.py`、`configs/fedcosp/rotatebearing_setting2.json`、`configs/fedcosp/server_validation_setting1.json`、`tests/verify_phase2_data.py`；`.gitignore` 改为忽略字节码与模型权重（`*.pt`/`*.pth`/`*.ckpt`），结果文件保持可同步。 | `DATASET_AUDIT_ROTATEBEARING.md` 的布局与标签映射、`E:\Code\RotateBearing\00Base` 实数据 | 本地只读验收 Setting2 与 Setting1 均 PASS：客户端数、三个 split 样本数、TRAIN normal/fault 与审计文档完全一致；14 个客户端全量遍历，语义标签一致、VAL/TEST 顺序可复现、数据目录 140 个文件零变化。 | 完成 | 推送后在 A6000 用真实数据复跑两个 setting。 |
| 2026-10-11 | run.py 补完 | 保留并把 `run.py` 的分类化改动补完：删除 6 个未迁移的非分类 exp import，任务分发固定为 `Exp = Exp_Classification`；`MIGRATION_MANIFEST.json` 新增 `deviations` 段记录迁移后的有意改动，第一阶段验收脚本对 `deviations` 中的路径改按 `current` 校验。 | 用户对 `run.py` 的改动与“保留并补完”的确认 | `import run` 由失败转为成功；第一阶段验收脚本本地重跑 VERDICT: PASS（清单校验通过、来源提交比对仍用迁移记录、分类入口闭包与形状自检不变）。 | 完成 | 与第二步一并推送并在服务器复跑。 |
| 2026-10-11 | 环境告警 | 实测根分区写满对实验的影响：`/tmp` 无法写入内容（`head -c 4096 > /tmp/x` 报 ENOSPC），但 Python 的 `tempfile` 会自动改用 `/home/fwl`，4 KiB 写入与 `torch.save` 均成功。 | A6000 上的写入探测（shell 重定向、`tempfile.gettempdir()`、`torch.save`） | 数据、代码、checkpoint、HF/torch/CUDA 缓存与 DataLoader 共享内存都在 `/home` 或 `/dev/shm`，正式实验的 Python 路径不受影响；风险只在显式写 `/tmp` 的场景。 | 已定位 | 训练命令统一 `export TMPDIR=/home/fwl/tmp`，日志不写 `/tmp`。 |
| 2026-10-11 | 第三步联邦学习 | 新增 `federated/`（`aggregation.py`、`client.py`、`server.py`、`model_io.py`、`metrics.py`）、`exp/exp_federated.py`、`run_federated.py`、`tests/verify_phase3_federated.py`；两个配置补上 `model` 与 `federated` 超参数。 | 方案 §4 第三步接口、上游 `scripts/classification/CWRU_HP0_1024/base/Graphformer.sh` 的超参数 | 本地 CPU 自检 36/36 通过：接口签名、`fedavg` 手算比对、状态往返恒等、tuple 输出适配、FedProx 项、指标与 sklearn 比对、端到端限批次跑通并写出 4 个产物、同 seed 可复现。 | 完成 | 推送后在 A6000 跑方案 §3 步骤 3 的一轮一 epoch 门槛。 |
| 2026-10-11 | 第三步服务器验证 | A6000 跑方案 §3 步骤 3 的门槛：`run_federated.py --config configs/fedcosp/server_validation_setting1.json`，完整 Setting1、5 客户端、1 个全局轮次、每客户端 1 个本地 epoch、全参与。 | 提交 `f53e956`、服务器 `/home/fwl/Project/fedcosp`、数据 `/home/fwl/Project/dataset/RotateBearing/00Base/Setting1` | 退出码 0，无 traceback，5/5 客户端完成本地训练与聚合（58,907 个训练样本），4 个产物写出；另跑 `tests/verify_phase3_federated.py` 36/36 通过。 | 完成 | 第三步代码门槛通过；下一步接入 MOMENT-1-base 与正式实验协议。 |
| 2026-10-11 | 自检脚本修正 | `tests/verify_phase3_federated.py` 的临时产物目录改为显式建在 `outputs/` 下：A6000 因 `/tmp` 写满，Python 临时目录会退回当前工作目录，原写法会把临时目录建到仓库根目录。 | A6000 上自检输出里的 `fedcosp_phase3_*` 路径 | 本次未留残留（`finally` 已清理，服务器工作区干净）；修正后不再有落进仓库根目录的可能。 | 完成 | 随下一次提交同步。 |
| 2026-10-11 | 代码清理 | 按确认结论删除 Graphformer 家族共 27 个文件（14 个模型 + 13 个图相关 layer），同步 `exp/exp_basic.py` 的 import 与 model_dict；从零训练对照由 GraphformerTFCE 改为 Transformer，方案与 MOMENT 决策文档同步改；`MIGRATION_MANIFEST.json` 新增 `removals` 段，`exp_basic.py` 记入 `deviations`。 | 用户确认：Graphformer 特有内容全部删除，时序基础编码保留 | 本地：第一阶段 67/67 个仍存在的迁移文件字节一致（27 个按 removals 删除）、导入 68/70（2 个已知缺口）、`import run` 成功、5 个保留模型 `[8,1024,1]`→`[8,2]`；第二阶段 PASS；第三阶段 37/37 PASS。 | 完成 | 推送后在 A6000 复跑三轮验收，并接入 MOMENT。 |
| 2026-10-11 | MOMENT 接入 | 新增 `models/moment_wrapper.py`（embedding 模式 + 冻结骨干 + 线性头，协议与已迁移模型一致）；`federated/model_io.py` 增加 `MODEL_MODULE_ALIASES` 与 `moment_model_path`；`.gitignore` 增加 `pretrained/` 与 `*.bin`；正式配置写入权重路径与 revision。 | A6000 上 `~/Project/fedpaad/models/MOMENT-1-base`（866M：config.json / model.safetensors / pytorch_model.bin），HF 缓存 `refs/main` = `5e44b0ea26376a176360f87831124e018f876d96` | 本地只验证了模块可导入（未装 momentfm 时不报错）；真实前向自检待服务器执行。 | 完成 | 见下一条记录。 |
| 2026-10-11 | MOMENT 服务器验证 | 权重复制到项目内 `pretrained/MOMENT-1-base`；qwen35 环境补齐 einops / reformer-pytorch / sktime / patool / scikit-learn / scipy / matplotlib；`tests/verify_moment_backbone.py` 自检 13/13 通过；三轮验收在 qwen35 下复跑全部 PASS；方案 §3 门槛用新对照模型 Transformer 重跑，退出码 0。 | 提交 `ae6fe9a`、服务器 `/home/fwl/Project/fedcosp` | 自检发现并修掉一个真问题：MOMENT 的 `position_embedding.pe` 是冻结浮点 buffer，原聚合规则会把 3.8M 参数每轮送进通信；改为只收 BatchNorm 统计量后，共享状态只剩线性头 1,538 个参数。 | 完成 | 填正式实验的 rounds/local_epochs，跑 MOMENT 与 Transformer 的对照。 |
| 2026-10-11 | 缺陷修复 | 修三个问题：`local_only` 每轮被重新拉回初始共享状态；每轮日志把聚合值当成每个客户端自己的 macro-F1；选择指标为 NaN 时会被选为最佳且之后无法更新。另补每客户端 VAL 指标与 `config_effective.json` 落盘，删掉两处死代码。 | 代码复查 + 固定种子探针 | `local_only` 探针：修复前固定种子下 3 轮的 train_loss 与 VAL 完全相同（0.6536935270 / 0.4392333688），修复后 0.6537→0.5825→0.5318、VAL 0.439→0.588→0.662；第三阶段自检新增 6 项回归共 43/43 通过；三个阶段脚本本地退出码全 0。 | 完成 | 推送后在 A6000 复跑三个阶段验收与 §3 门槛。 |
| 2026-10-11 | 复查修复与重构 | 修两项 P2：`fedavg` 会受非零 `fedprox_mu` 影响（client.py）；最差客户端未与 NaN 过滤保持一致（metrics.py）。重构：所有客户端共享同一份冻结骨干，`FederatedServer` 改为只接收 `initial_state`、不再持有模型实例，装配完成后释放初始模型。 | 复查意见（两项 P2 + MOMENT 显存建议） | 本地：阶段一 PASS、阶段二 PASS、阶段三 47/47 PASS（新增 4 项行为回归：fedavg 更新量与 mu 无关、fedprox 有差异、NaN 同时退出宏平均与最差客户端统计）。 | 完成 | 推送后在 A6000 复验并确认显存收益。 |
| 2026-10-11 | 训练入口 | `run_federated.py` 扩展命令行：补齐模型超参数（`--d-model/--d-ff/--e-layers/--n-heads/--dropout/--embedding-position/--activation/--model-param`）、`--seed/--fedprox-mu/--optimizer/--learning-rate/--weight-decay/--num-workers/--model-path`。新增 `scripts/federated/` 五个 bash 启动脚本，参数写法与上游 Graphformer.sh 一致。 | 用户要求沿用上游 bash 脚本的启动方式 | 本地冒烟：`--d-model 32 --e-layers 1 --seed 123` 等覆盖全部正确落入 `config_effective.json`，单轮训练跑通。 | 完成 | 服务器上做 `bash -n` 语法检查与脚本冒烟。 |
| 2026-10-11 | 早停机制 | 加入联邦早停：`evaluation.patience`（连续多少轮选择指标无提升就停，0=不早停）与 `min_rounds`；`rounds` 从固定值改为**上限预算**。`local_only` 另外按同一指标逐个客户端保留各自最佳轮次（等价于每客户端单独 early stopping）。`run_federated.py` 增加 `--patience/--min-rounds`，四个实验脚本顶部加 `PATIENCE/MIN_ROUNDS` 变量。 | 用户建议：01 实验加 early-stopping，并尽量避免 round 数对结果的影响 | 阶段三自检新增 6 项回归共 53/53 通过：patience=2 在第 3 轮后停、min_rounds 保护、patience=0 跑满预算、local_only 各客户端最佳轮次分别为第 0/1 轮且恢复的状态偏移比值为 2.0。阶段一、阶段二本地回归 PASS。 | 完成 | 推送后在 A6000 复跑阶段三自检。 |
| 2026-10-11 | 实验暂停 | 按用户要求暂停 21:53 启动的两个 local-only 实验：终止 driver 与两个训练进程。日志归档到 `outputs/logs/aborted_20261011_2153/`。 | 用户：实验配置尚未确认 | 终止后 `ps` 无残留，GPU2/GPU3 回到 1 MiB；被终止的运行没有写出任何 checkpoint 或结果文件（空目录已清理）。**该次运行不构成实验记录。** | 完成 | 参数确认后重跑。 |
| 2026-10-11 | 早停判据改进 | `local_only` 的判停从"聚合指标停滞"改为"全部客户端各自停滞"；轮次上限从 20 提到 100，`PATIENCE=10`、`MIN_ROUNDS=5`。 | 用户提问：轮次上限提到 100 后，是否需要设置一个总指标与 early-stop 对应 | `local_only` 桩测试：Client1 第 0 轮见顶、Client2 一直涨到第 1 轮时，按聚合判停会在第 2 轮误停，新判据跑到第 4 轮才停（不丢后者的后期收益）；`fedavg` 判停口径不变。阶段三自检 54/54，本地与 A6000 均通过。 | 完成 | 参数确认后开跑。 |
| 2026-10-11 | 正式实验启动 | 启动两个 local-only 基线（MOMENT-1-base 冻结骨干 + 线性头）：GPU2 = Setting2（14 客户端，TRAIN 35,760），GPU3 = Setting1（5 客户端，TRAIN 58,907）。参数：`ROUNDS=100`、`LOCAL_EPOCHS=1`、`PATIENCE=10`、`MIN_ROUNDS=5`、batch 64、`num_workers=4`、RAdam lr 0.001、seed 3407、participation 1.0。 | 提交 `58019a6`，驱动 `scripts/federated/run_baselines.sh` | 22:49 启动；23:01 状态：Setting2 已到第 6 轮（VAL 宏平均 0.4410 → 0.6925），Setting1 第 3 轮（0.7293 → 0.8604），两卡利用率 96–97%、各占约 1.4 GB。产物目录 `outputs/Setting2_local_only_moment_seed3407`、`outputs/Setting1_local_only_moment_seed3407`，日志 `outputs/logs/01_local_only_Setting{2,1}_gpu{2,3}.log`。 | 进行中 | 等早停触发后回收 TEST 指标与轮次记录。 |
| 2026-10-12 | 正式实验结果 | 两个 local-only 基线跑完：都跑满 100 轮、**早停未触发**，两队列退出码 0（Setting2 耗时 161.8 min，Setting1 257.8 min）。 | 提交 `58019a6`，seed 3407，完整 Setting2 / Setting1 | Setting2：TEST 客户端宏平均 macro-F1 **0.9270**、balanced acc 0.9222、acc 0.9618、fault F1 0.9773、AUC 0.9795，最差 Client10（0.5656）；Setting1：macro-F1 **0.9354**、balanced acc 0.9309、acc 0.9608、fault F1 0.9759、AUC 0.9790，最差 Client3（0.7482）。**轮次预算约束未解除**：最佳轮次分别在 99 / 97，VAL 曲线到第 100 轮仍在缓慢上升。 | 完成 | 决定是否提高轮次上限或改用目标指标报告口径；随后跑 FedAvg 对照。 |
| 2026-10-12 | 结果同步 | 把两个运行的 12 个结果文件（各 `summary.json` / `rounds.json` / `run.log` / `config_effective.json`，加 4 个驱动日志）从 A6000 拉回本地并提交（`51f7f34`），再由服务器 `git pull` 取回。 | 提交 `58019a6` 的运行产物 | 6 个 JSON 的 SHA-256 在“服务器原件 / 本地 / 仓库取回”三处逐一一致；`best.pt` 留在服务器并被 `.gitignore` 排除，未入库；服务器工作区仅剩两个未跟踪目录（`outputs/logs/aborted_20261011_2153/`、`outputs/server_validation_setting1/`）。 | 完成 | 后续运行沿用同一同步路径（代码走 Git，结果文件先 scp 回本地再提交）。 |
| 2026-10-12 | 启动前修复 | `02_fedavg_moment.sh` 的 `SETTING` 与 `OUTPUT_DIR` 原来写死 `setting2`：驱动脚本用 `SETTING=Setting1` 启动时会被静默忽略，跑成 Setting2 的数据、还把结果写进 `setting2_...` 目录。已把 02/03/04 统一为 `CONFIG=${CONFIG:-...}` / `SETTING=${SETTING:-Setting2}` / `OUTPUT_DIR=outputs/${SETTING}_...`。 | 准备启动 §6 第 2 项（FedAvg），驱动脚本按“两卡不同数据集”的方式分配 | 修复前 dry-run 只能看到命令行里的 `SETTING=Setting1`，无法证明脚本会采用它；修复后逐脚本核对 `CONFIG/SETTING/OUTPUT_DIR` 三行均为变量形式，`bash -n` 全通过。 | 完成 | 无 |
| 2026-10-12 | FedAvg 实验启动 | 启动 §6 第 2 项 MOMENT-1-base + FedAvg：GPU2 = Setting2（14 客户端）、GPU3 = Setting1（5 客户端）。参数与 local-only 完全一致（`ROUNDS=100`、`LOCAL_EPOCHS=1`、`PATIENCE=10`、`MIN_ROUNDS=5`、batch 64、`num_workers=4`、RAdam lr 0.001、seed 3407、participation 1.0），仅算法换成 `fedavg`，保证两者可比。 | 提交 `7b22724`，驱动 `scripts/federated/run_baselines.sh`，驱动输出改存 `outputs/logs/driver_fedavg.log`（保留上一轮 local-only 的 `driver.log`） | 08:44 启动；08:51 状态：Setting2 第 2 轮（train_loss 0.6132 → 0.5025），Setting1 第 1 轮（0.4648 → 0.3956），两卡利用率 97% / 100%。注意 Setting1 第 0 轮 `client_macro_f1` 只有 0.4417，明显低于 local-only 同轮的 0.7293——FedAvg 第 0 轮评估的是**平均后的头**，而 local-only 评估的是各客户端自己刚训完的头，起步阶段平均会抹平差异，属预期现象。单轮耗时 ≈2.1 min（Setting2）/ 3.2 min（Setting1）。 | 进行中 | 跑完后回收 TEST 指标，与 local-only 基线对照。 |
| 2026-10-12 | FedAvg Setting2 早停失效（重要） | FedAvg Setting2 在**第 11 轮触发早停**（最佳轮次是第 0 轮），TEST 客户端宏平均 macro-F1 仅 0.4397、balanced-acc 0.5000、AUC 0.4322——"全判 fault"的退化解。不是崩溃（退出码 0），也不是训练失败。 | 提交 `7b22724`，seed 3407，完整 Setting2 | 逐轮诊断：`train_loss` 0.6132 → 0.4221 单调下降，VAL loss 0.584 → 0.426，**AUC 0.4267 → 0.8268 持续上升**，但 `macro-F1` 11 轮恒为 0.4410、`balanced-acc` 恒为 0.5000。原因：排序一直在改善，偏置还没校准到跨过 0.5 判定阈值，预测恒为"全 fault"，阈值化指标一个数都不动，`patience=10` 把这段误判成收敛。个别客户端已 AUC=1.0000 而 macro-F1 仍 0.4680。**该次运行结果作废，不得进入结果表。** | 完成 | 见下一条：判停指标分离机制 + 待定重跑方案。 |
| 2026-10-12 | 判停指标分离 | 新增 `evaluation.stop_metric`（`null` = 与 `selection_metric` 相同）与 `--stop-metric`：判停计数器与 checkpoint 选择计数器彻底分开；`local_only` 的"全体停滞"判据同样跟随 `stop_metric`；`summary.json` 与报告都注明判停指标。**默认行为不变**（仍是 macro-F1 判停）。 | 上一条诊断 | 阶段三自检新增 4 项回归共 58/58（本地与 A6000 均通过）：桩客户端 macro-F1 冻结在 0.4410 而 AUC 持续上升时，macro-F1 判停在第 3 轮后误停、AUC 判停跑满 12 轮；判停指标不改变 checkpoint 选择口径；`local_only` 的停滞判据同样跟随。 | 完成 | 待确认是否切换判停指标并重跑 FedAvg。 |
| 2026-10-12 | 二分类 FedAvg 全部停止并归档 | 按用户要求停止正在跑的 FedAvg（Setting1 停在**第 10 轮**，该轮刚刷新最优 0.5595；Setting2 已于 09:02 因早停结束于第 11 轮、退化解）。两条进程与 driver 均已终止，GPU2/GPU3 回到 1 MiB。痕迹归档到 `outputs/archive/binary_fedavg_20261012/`（两条日志 + driver 日志 + Setting2 的 5 个产物），空目录已删除。 | 用户：先把现在的实验停掉（原因：最终统计口径必须是多分类，二分类只是中间结果） | 终止后 `ps` 无残留；归档目录 8 个文件齐全；重跑时日志与产物目录名不会再与旧记录混在一起。**两条 FedAvg 结果均作废，不得进入结果表。** | 完成 | 待用户确定统一多分类类空间后改造数据层与指标，再重跑。 |
| 2026-10-12 | 多分类口径落地（每客户端私有头） | 按方案 §7“**MOMENT 共享语义头 + 客户端私有 4/5 类诊断头**”的原设计，新增 `task.target`：`shared`（原二分类语义头）/ `local`（每客户端自己的 4/5 类私有诊断头，类别数取自各自 `desc.json`，**不做任何跨数据源类别合并**）。改动：`multiclass_metrics`（accuracy、macro-F1、balanced acc、逐类 F1、OvR 宏平均 AUC、混淆矩阵、最差类）；`aggregate_client_metrics` 兼容两套键（混用口径时二分类支持数留 `None` 而不是算一半）；`FederatedClient` 按口径选 `local_y`/`semantic_y`；装配层按类别数分组构建私有头（CWRU 4 类与 PU/SEU 5 类各一份原型，冻结骨干在组内共享）；异构私有头没有共同初始状态，`fedavg`/`fedprox` 会**明确报错**而不是悄悄退化成 local_only。新增 `--target`。 | 用户：最终统计必须是多分类，二分类只是中间结果；先只管 local-only | 阶段三自检从 58 项扩到 **77 项全通过**（新增：多分类四项指标逐一与 sklearn 对照、混淆矩阵一致、缺类时 AUC 为 nan、逐类支持数合并、混用口径留空；以及私有头端到端：`client_num_class={Client1:4, Client3:5}`、无共同初始状态、两个客户端头形状不同、checkpoint 各自独立、异构头+fedavg 被拒绝）。二分类口径回归也通过。 | 完成 | 用多分类口径重跑 local-only 基线。 |
| 2026-10-12 | 删除二分类实验结果 | 按用户要求删除二分类的实验产物：Git 里的两个 local-only 结果目录与 `outputs/logs/`（12 个文件，commit 内删除），服务器上的 `best.pt`、`outputs/archive/binary_fedavg_20261012/`、`outputs/logs/aborted_20261011_2153/`。**数字仍保留在本日志里**，只是不再保留产物文件。§3 代码门槛的 `outputs/server_validation_setting1/` 保留（是门槛证据，不是实验结果）。 | 用户：二分类的实验结果可以删掉了 | 删除后仓库与服务器都不再含二分类运行产物；`outputs/` 只剩门槛目录。 | 完成 | 无 |
| 2026-10-12 | 多分类 local-only 正式重跑 | 启动两个多分类 local-only 基线：GPU2 = Setting2（14 客户端）、GPU3 = Setting1（5 客户端）。任务口径 `target=local`（每客户端私有 4/5 类头），其余参数与之前一致：`ROUNDS=100`、`LOCAL_EPOCHS=1`、`PATIENCE=10`、`MIN_ROUNDS=5`、batch 64、`num_workers=4`、RAdam lr 0.001、seed 3407。 | 提交 `8dcc8ce`，驱动 `scripts/federated/run_baselines.sh`，驱动日志 `outputs/logs/driver_mc.log` | 09:47 启动；09:55 状态：Setting2 第 3 轮（train_loss 1.4324 → 1.3495，VAL 客户端宏平均 0.2972 → **0.3989** 持续上升）、Setting1 第 1 轮（1.4185 → 1.2029，0.4550 → **0.5096**）。显存各约 1.85 GB（两个类别数分组 → 两份冻结骨干）。单轮 ≈1.8 min（Setting2）/ ≈3.5 min（Setting1）。**没有出现二分类那种“指标冻结”平台**——4/5 类基本均衡，退化解拿不到虚高的分数。 | 进行中 | 跑完后回收 TEST 的多分类指标（逐客户端 macro-F1、逐类 F1、balanced acc、OvR AUC、混淆矩阵）并同步结果。 |
| 2026-10-12 | FedCoSP 方法 C1+C2 实现 | 按 `FEDCOSP_METHOD_SPEC.md` §4 M1/M2 与 §6 接口，新增 `models/fedcosp_modules.py`：**C1 语义投影**（`SemanticProjection`：由 `class_names` 规则化推导 π_i，与 `normal_local_index` 交叉校验，生成 $P_i\in\{0,1\}^{2\times K_i}$ 与其祖列和为 1；`project_labels` / `project_fine_probabilities`）与 **C2 公共语义多原型**（`PrototypeBank`：正常原型 + $M$ 个故障原型、余弦软分配 $a_{c,m}$、服务器按 $ΣS/ΣN$ 更新、空 slot 保留旧值并记录、占用率与两两相似度诊断；`prototype_match_loss`、`residual_budget_loss`、`collect_slot_stats`、`check_stat_shapes`）。数据层补 `FederatedNpyDataset.normal_local_index`，避免"下标 0 即 normal"的隐式假设。 | 用户：先实现方法的 C1/C2（C1 语义投影做规则化处理，C2 与 C1 一起完成） | 新增 `tests/verify_fedcosp.py`：**63 项全通过**。覆盖 spec §9.1（真实 Setting2 上每个客户端的每个 local_y 都能投影、与数据集 `semantic_map` 两条独立路径互证、$P_i$ 列和为 1）、§9.4（上行字典只有 normal/fault-slot 的加权和与权重、4 类与 5 类客户端形状完全相同、不含逐 fine 类键、非法键/缺键/维度错误被拒）、§9.3 的 C1/C2 部分（$\mathcal L_{match}$ 有限非负、正常类完全匹配时为 0、$\mathcal L_{res}$ 与手算一致且样本级不抵消）。阶段一/二/三回归仍全 PASS。**过程中修掉一个真 bug**：服务器更新统计量时把已经是加权和的 $S_i$ 又乘了一遍 $N_i$（重复计数），导致原型被放大 $N_i$ 倍。 | 完成 | 下一步 C3/M3（层级个性化与私有分支）按 spec §7 里程碑 1 推进。 |
| 2026-10-12 | C1/C2 复查修复（5 项） | 按代码复查逐条修：**① 冷启动坍塌**——故障原型改为**非对称初始化**（`orthogonal_seeded`：固定种子生成 $M$ 个单位正交方向，可复现、两两余弦≈0），新增 `bootstrap_from_means`（数据驱动的确定性初始化，类别数少于 slot 数时只填前几个、**不复制同一向量**）、`max_pairwise_cosine` 与 `assert_diverse`（阈值必填、无默认值）；无数据的 slot 保留旧值并记录。**② 无梯度边界**——`collect_slot_stats` 整段 `no_grad` 且返回前再 `detach`；`update_from_stats` 在 `no_grad` 下累加并 `detach` 输入，原型 buffer 永不带 `grad_fn`。**③ 服务器拒绝异常统计量**——`update_from_stats` 对每个客户端独立调用 `check_stat_shapes`：NaN/Inf、负权重（原先会被当成空 slot）、负 `normal_count` 一律拒绝，且拒绝时不污染原型库。**④ 公开摘要与本地摘要分离**——`make_public_summary`（只有维度/slot 数/温度/归一化约定/诊断量）可上行，`make_local_summary`（含 `class_names` 与映射）显式标记为仅客户端、禁止上传。**⑤ 原型归一化**——服务器写入前把加权均值归一化到单位范数（spec 要求），更新前范数记入 `pre_normalization_norms`，零范数 slot 保留旧值并记入 `degenerate_fault_slots`；模块文档写明"原型是方向锚点、$\mathcal L_{match}$ 不含尺度项"这一约定。 | 代码复查（P1×3 + P2×2） | `tests/verify_fedcosp.py` 从 63 项扩到 **101 项全通过**，其中直接对应复查的：冷启动即可用且非对称（max cos≈0）、同一 seed 可复现/不同 seed 方向不同、全同初始化被多样性断言抓到、**旧坍塌可复现**（全同初始化更新后仍 max cos>0.99，正交初始化更新后仍分散）、统计量与原型 buffer 均无 `grad_fn`、NaN/Inf/负权重/负计数共 6 项拒绝且不污染原型库、公开摘要不含 `class_names`、原型为单位范数且记录更新前范数、零范数 slot 保留旧值。阶段一/二/三回归全 PASS。测试里原先"手工把所有 slot 设为同一向量绕过冷启动"的写法已删除。 | 完成 | 无 |
| 2026-10-12 | C1/C2 第二轮复查修复（6 项） | **P1 零权重污染**：`check_stat_shapes` 增加"零权重不得携带非零加权和"校验（正常侧与每个 slot 侧），`update_from_stats` 累加时再按权重掩一次（分子分母同步为零）——此前 `count=0` 的客户端仍能把 sum 加进分子，单个客户端即可把原型拽到约 `[0.707, 0.707]`。**P1 匹配口径**：`prototype_match_loss` 改为显式的 `MATCH_CONVENTION = cosine_direction`（两边先归一化再比方向），因此**尺度无关**（同一方向、模长 1/2/10 损失完全相同，实测 `[1.1055727]×3`），不再像未归一化欧氏距离那样顺带把 $\|q\|$ 拉向 1；同时把 `class_indices`/`class_counts`/coarse 掩码显式搬到 `means.device`，并校验计数有限且非负（原先 `[-1,2]` 给出负损失、NaN 给出 NaN 损失）。**P1 统计遍历模式**：`collect_slot_stats` 的 `module` 改为**必填**参数，遍历前 `eval()`、结束后在 `finally` 里恢复原模式（`no_grad` 不关 dropout、也不冻结 BN running 统计，实测训练模式下 running_mean 会从全 0 变成 `[0.0073, -0.0159, …]`）。**P2 诊断口径**：`effective_fault_slots` 拆成 `initialized_slots`（有方向，正交冷启动即为 $M$）与 `supported_slots(min_weight)`（按累计权重阈值、阈值必填），`diagnostics()` 只在给出阈值时才报 `supported_slots`。**P2 测试断言**：`len(set(K_i)) >= 1` 改为 `>= 2`（原写法恒真）。**P2 类注释**：改为与默认正交初始化一致。 | 第二轮代码复查（P1×3 + P2×3） | `tests/verify_fedcosp.py` 从 101 项扩到 **122 项全通过**：零权重攻击（正常侧与 slot 侧）被拒且原型未被拽走、方向匹配尺度不变且异向时明显不同、零向量被拒、负/NaN 计数被拒、NaN 类均值被拒、CUDA 分支（A6000 上验）、统计遍历期间 `seen_training == [False, False]`、BN running 统计完全不变、模式恢复（train→train、eval→eval）、`module` 非 `nn.Module` 被拒、`initialized_slots=3` 而 `supported_slots(≥1)=0`、给出阈值后 `supported_slots(≥1)=2`。**并加了正对照**：同一探针在训练模式下确实会改 BN 统计，避免"eval 期间 BN 不变"变成永真断言。阶段一/二/三回归全 PASS。 | 完成 | 匹配口径由欧氏改为方向匹配属于**方法定义的显式选择**，spec §4 M2 的公式字面仍是未归一化欧氏距离，需要同步更新规格文字。 |
| 2026-10-12 | C1/C2 第三轮复查修复（3 项） | **P1 规格与实现不一致**：`FEDCOSP_METHOD_SPEC.md` §4 M2 的 $\mathcal L_{match}$ 公式改为两侧归一化后的方向距离 $\|\hat q^s_{i,c}-\hat p_N\|_2^2$ 与 $\|\hat q^s_{i,c}-\widehat{(\sum_m a_{i,c,m}p_F^m)}\|_2^2$，显式写明口径名 `cosine_direction`、尺度无关（同一方向模长 1/2/10 损失相同），并说明未归一化欧氏距离会隐含把 $\|q\|$ 拉向 1、若要让尺度参与必须**另立一项**并消融；§4 M3 里引用 $\mathcal L_{match}$ 的段落也加了同样的口径说明。**P2 权重跨轮语义**：原先"有数据覆盖、无数据保留"使文档说的"累计"与实际不符。现在两种口径都显式记录——`fault_weights` / `normal_weight` 是**跨轮累计**（`add_`），新增 `fault_weights_last_round` / `normal_last_round_weight` 表示**本轮**支持量（每次更新先清零再写入），并新增 `recently_supported_slots(min_weight)` 与 `supported_slots(min_weight)` 两个明确命名的入口，`diagnostics()` 同时给出两套原始数组与计数。**P2 非有限标量**：新增 `_finite_scalar()` 统一校验，`residual_budget`（NaN 会让损失变 NaN、Inf 会让它恒为 0）、`supported_slots`/`recently_supported_slots` 的 `min_weight`、`assert_diverse` 的阈值（限定在 $[-1,1]$，因为 NaN 比较恒为 False 会让坍塌断言静默通过）、`PrototypeBank.temperature` 现在都要求有限并在合理区间内。 | 第三轮代码复查（P1×1 + P2×2） | `tests/verify_fedcosp.py` 从 122 项扩到 **148 项全通过**。新增：三轮权重语义序列（第 1 轮累计=本轮=[2,2,0]；**第 2 轮完全没有故障统计时累计仍为 [2,2,0] 而本轮清零、supported=2 而 recently=0**——正是复查复现的场景；第 3 轮累计 [3,2,0]、本轮 [1,0,0]；正常侧累计 12 / 本轮 5）；非有限超参数 12 项拒绝（residual_budget 的 NaN/±Inf/负值、两种 min_weight 的 NaN/Inf/负值、assert_diverse 的 NaN/Inf/>1/<-1、min_slot_weight=NaN、temperature 的 NaN/Inf/0）。阶段一/二/三回归全 PASS。 | 完成 | 无 |
| 2026-10-12 | C1/C2 第四轮复查修复（1 项 P1） | **范数溢出把原型写成零向量**：原先只校验上传张量**逐元素**有限，但范数用 float32 计算——`[3e38, 3e38]` 元素都在范围内、范数却溢出成 `Inf`，于是 `mean / Inf = 0`，正常与故障原型都被写成 `[0,0]`，还报告更新成功、原型范数为 0。修法：新增 `_finite_norm()`，范数一律在 **float64** 下计算并要求结果有限；`update_from_stats` 的累加也改成 **float64** 累加（多个合法客户端之和在 float32 下同样会溢出），写回时才转回 float32，且写入前要求范数有限且 > 0；`_unit_norm()`（bootstrap 用）、`_direction()`（方向匹配用——极大但有限的类均值原先会被静默归一化成零方向）、`residual_budget_loss()` 的范数全部改走 float64；`check_stat_shapes` 补上范数有限性校验。 | 第四轮代码复查（P1×1） | `tests/verify_fedcosp.py` 从 148 项扩到 **160 项全通过**，新增第 4d 节：构造前提（`[3e38,3e38]` 逐元素有限、float32 范数=Inf）→ 该统计量通过元素级校验 → 更新后**正常与故障原型都是单位方向 `[0.7071, 0.7071, 0, 0]`、范数 1.0，不是零向量**；更新前范数按 float64 记录为 `4.243e+38`（不再是 Inf）；`4×1.5e38`（float32 相加溢出为 Inf）在 float64 累加下仍得到正确单位方向；极大类均值的**方向没有被清零**（同向损失 0.000000、异向 2.000000）；残差范数不再静默变成 NaN。阶段一/二/三回归全 PASS。 | 完成 | 无 |
| 2026-10-12 | FedCoSP 生产链路补齐（四项阻塞） | 按 spec §6 的代码边界新增/改造：**① `federated/state_partition.py`**——按模块名前缀（`shared_projection`/`coarse_head` 共享，`private_adapter`/`fine_head` 私有）显式划分状态，未归类的**可训练**参数直接报错（防止误把私有参数送上服务器），并提供 `state_bytes()` 通信量审计与 `load_shared_state`/`load_private_state` 的越界拒绝。**② `models/moment_fedcosp.py`**——`FedCoSPModel`：`h=B(x) → zs=P_s(h) → yc=h_c(zs)`，`zp=A_i(h,zs)`，`yf=h_i([zs,zp])`；骨干可注入（生产用 `MomentEmbedder`，复用 moment_wrapper 的加载路径），`backbone_adaptation` 只支持 `frozen`（F1），`upper_lora`/`full_finetune` 明确报未实现。**③ `fedcosp_modules.fedcosp_loss`**——六项联合损失（fine/coarse/match/residual/hierarchy/topology），权重必须给全且已填写（TBD/NaN 报错），`topology` 有正权重但无锚点时报错，本批只剩一个类时 match 跳过，`private_embedding` 不进 coarse head。**④ `federated/client_fedcosp.py` / `server_fedcosp.py`**——客户端每轮只收共享状态与原型库、本地跑联合损失、上行固定形状统计量；服务器只聚合共享侧（`fedavg` 按样本数加权）、用统计量更新原型库、checkpoint 保存 `shared_state + prototypes + 逐客户端 private_states`；VAL 选择与早停用 fine 的 `client_macro_f1`，TEST 只评估一次并同时报告 coarse 辅助指标。另有 `configs/fedcosp/rotatebearing_fedcosp_setting2.json`（TBD 全部显式标注，代码会拒绝未填写的配置）与入口 `run_fedcosp.py` / `exp/exp_fedcosp.py`（支持 `--set fedcosp.fault_prototypes=6` 这类点号覆盖）。 | 代码复查：C1/C2 通过审核但四项阻塞导致无法启动正式实验 | `tests/verify_fedcosp.py` 从 160 项扩到 **205 项全通过**，新增第 10–14 节：划分只含规定模块、两侧不重叠、冻结骨干不进入任何一侧、**未归类可训练骨干被拒绝**、下发共享状态后私有状态逐元素不变、两个装载接口互相拒绝越界键；模型同时给出 [B,2]/[B,K_i] logits、**改动私有侧后 coarse logits 逐元素不变**（atol=0）；六项损失有限且总损失等于加权和、单类 batch 的 match 记为 0、梯度只流向对应分支且冻结骨干无梯度、权重 NaN/TBD/缺键与 topology 无锚点全部拒绝；配置 TBD 守卫（fault_prototypes / temperature / loss_weights / shared_dim / upper_lora）；**端到端**两客户端（K=4 与 K=5）跑通 1 轮 FedAvg，checkpoint 同时含共享状态、原型库与两份形状不同的私有 fine head，共享/私有键互不串门。阶段一/二/三回归全 PASS。 | 完成 | 尚未在 A6000 上跑 spec §9.6 的服务器门槛（完整 Setting1、5 客户端、1 轮 1 epoch），需要 GPU 空闲时执行；正式实验仍待确认 TBD 取值。 |

## C1/C2 代码审查（2026-10-12）

审查提交：`5db0a89`。本次仅审查与验证，没有修改 C1/C2 训练代码。

- 验证：`tests/verify_fedcosp.py` 在完整 Setting2 的 14 个客户端上 **111/111 PASS**；第二阶段数据审计 PASS（14 客户端、TRAIN/VAL/TEST 数量正确）；第三阶段回归 **77/77 PASS**。这些结果说明现有断言通过，不覆盖下述新发现的路径。
- **P1，C2 尚无有效冷启动**：`PrototypeBank` 初始全部 Fault slot 为空，`collect_slot_stats` 在 `assign_fault` 处会拒绝未初始化 bank；现有测试通过手工统计量把所有 slot 初始化成同一向量，之后每个 slot 的软分配始终相等。独立复现中 3 个 Fault slot 更新后都是 `[0.5, 0.5]`，两两余弦接近 1。需要非对称且可复现的首轮初始化，并在测试中检查有效 slot 的多样性。
- **P1，统计遍历保留训练计算图**：`collect_slot_stats` 未设无梯度边界，若 `embed_fn` 来自可训练模型，返回的 `normal_sum/fault_slot_sum/fault_slot_count` 带 `grad_fn`；直接交给服务器更新还会使原型 buffer 变成带 `CopyBackwards/CopySlices` 的张量。应在统计遍历使用 eval + 无梯度，上传前 detach，服务器更新也应保证无梯度。
- **P1，服务器未完整校验上行统计量**：`update_from_stats` 没有调用现有的有限性检查，也未拒绝负 Fault-slot count。独立复现中 NaN slot count 被接受并把原型写成 NaN；负数被当作空 slot。服务器应先验证所有字段的形状、有限性和非负 count，再更新任一 buffer。
- **P2，状态摘要与边界冲突**：`SemanticProjection.state()` 返回全部 `class_names` 和由其长度可知的 `K_i`；`make_state_summary()` 将其纳入拟写入摘要的对象。若该对象进入服务器/上行产物，会违反“不上传本地 fine 类名称与类别数”的接口约定。需要区分客户端本地审计信息与服务器可见信息。
- **P2，原型更新与方法规格不一致**：规格要求服务器加权均值后归一化，但 `update_from_stats` 直接写均值。若选择不归一化，应修订规格并明确余弦分配、欧氏匹配损失的尺度处理；否则在更新处完成归一化并加非零范数检查。
- 测试中的 `len(set(counts.values())) >= 1` 恒为真，不能证明不同客户端确实拥有不同类别数；虽然本次全 14 客户端输出中确有 4/5 类，应将断言改为至少两种不同的 $K_i$。

结论：C1 对当前 Setting2 的映射已通过检查；C2 的公式辅助和固定形状统计接口已搭建，但上述 P1 项修复前不能视为可投入完整 FedCoSP 训练。服务器一轮一 epoch 的 Setting1 工程门槛尚未针对 C1/C2 联合训练执行。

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

## 第二步联邦数据读取记录（2026-10-11）

### 新增文件与职责

| 文件 | 职责 |
| --- | --- |
| `data_provider/federated_dataset.py` | `FederatedNpyDataset`（客户端 + split 维度）、本地标签映射与共享语义映射、`federated_collate` |
| `data_provider/federated_data.py` | 配置加载、Setting 目录解析、客户端枚举、`build_client_datasets()` / `build_client_loaders()` |
| `data_provider/dataset_audit.py` | 只读审计入口 `audit_setting(data_root, setting)` 与命令行 |
| `configs/fedcosp/rotatebearing_setting2.json` | 正式实验配置（Setting2、14 客户端、normal/fault） |
| `configs/fedcosp/server_validation_setting1.json` | 方案 §3 步骤 3 的服务器一轮一 epoch 验证配置（Setting1、5 客户端） |
| `tests/verify_phase2_data.py` | 第二阶段验收脚本：接口契约、语义一致性、顺序可复现、样本数比对、只读确认 |

`.gitignore` 同时更新：忽略 `__pycache__/`、`*.py[cod]`、`.venv/`、`checkpoints/` 与模型权重 `*.pt` / `*.pth` / `*.ckpt` / `*.safetensors`；**结果文件（日志、JSON、CSV 等）不忽略，按确认结论保持可同步**。

### 接口与约定

- `FederatedNpyDataset(client_dir, split, local_map, semantic_map)`：`__getitem__` 返回 `x[L, C] float32`、`local_y[1] int64`、`semantic_y[1] int64`。
- `federated_collate(batch)`：返回 `x[B,L,C]`、`local_y[B,1]`、`semantic_y[B,1]`、`padding_mask[B,L]`；窗口定长，`padding_mask` 全为 `True`，对应上游分类协议的 `model(x, padding_mask, None, None)`。
- `build_client_loaders(cfg)`：返回 `{client_id: {"train"/"val"/"test": DataLoader}}`；TRAIN `shuffle=True`，VAL/TEST 固定顺序。
- 标签映射版本 `normal_fault@v1`：本地标签沿用各客户端 `desc.json` 的 `class_names` 顺序（0 号为健康），共享语义由 `task.normal_local_index = 0` 推导；配置里的 `semantic_map` 只做校验，若与推导结果冲突直接报错。
- 输入统一转 `float32`（CWRU/PU 原始 `float64`）、标签统一转 `int64`（原始 `int32`）；`*_ids.npy` 只在数据集上暴露为 `.ids`，不参与索引、不进入 `__getitem__` 返回值。
- 数据目录一律只读打开（输入用 `np.load(..., mmap_mode="r")`），联邦读取不触碰单机 `data_provider()`。

### 本地只读验收（`E:\Code\RotateBearing\00Base`）

配置里的 `dataset.root` 指向服务器路径，本地用 `--root E:/Code/RotateBearing --base-dir 00Base` 覆盖；`FEDCOSP_DATA_ROOT` 环境变量优先级低于命令行、高于配置文件。

- `python data_provider/dataset_audit.py --root E:/Code/RotateBearing --base-dir 00Base --setting Setting2` → PASS，errors=0 / warnings=0。
- `python tests/verify_phase2_data.py --config configs/fedcosp/rotatebearing_setting2.json --root E:/Code/RotateBearing --base-dir 00Base --setting Setting2` → PASS。
- `python data_provider/dataset_audit.py --config configs/fedcosp/server_validation_setting1.json --root E:/Code/RotateBearing --base-dir 00Base` → PASS。

| Setting | 客户端 | TRAIN | VAL | TEST | TRAIN normal | TRAIN fault | 与审计文档 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Setting2 | 14 | 35,760 | 10,063 | 4,881 | 7,402 | 28,358 | 全部一致 |
| Setting1 | 5 | 58,907 | 16,662 | 8,209 | 12,074 | 46,833 | 客户端数与三个 split 一致 |

其他检查：14 个客户端三个 split 全量遍历，`semantic_y == (local_y != 0)` 全部成立；VAL/TEST 连续两次遍历标签序列完全相同；`dataset.label_counts()` 与遍历计数一致；数据目录 140 个文件在验收前后大小与 mtime 零变化。

### 本轮实现中修掉的问题

1. `check_semantic_map` 最初要求配置的 `semantic_map` 与客户端本地标签集合完全相同，导致只有 4 类的 CWRU 客户端在建 loader 时直接报错。已改为只比对客户端实际出现的标签，配置里多出的键（属于 5 类客户端）忽略。

### 未解决问题

1. 服务器根分区写满的问题仍未处理（见上一节）。
2. `dataset.root` 与具体机器绑定：正式配置写服务器路径，本地跑必须显式 `--root` 或设置 `FEDCOSP_DATA_ROOT`。这是有意为之，避免同一份配置在两台机器上都“看起来正确”。

## run.py 分类化记录（2026-10-11）

第一步记录的未解决问题 1（`import run` 因 6 个未迁移的非分类 `exp_*` 模块而失败）在本节解决。处理方式经用户确认：保留改动并补完。

### 改动内容

- 删除 `run.py` 顶部的 6 个 import：`exp_long_term_forecasting`、`exp_imputation`、`exp_short_term_forecasting`、`exp_anomaly_detection`、`exp_classification_cl`、`exp_classification_v2`。
- 任务分发由原来的 5 分支 `if args.task_name == ...` 链改为固定 `Exp = Exp_Classification`（该行由用户在 2026-10-11 先行改出）。
- 其余部分（argparse、`set_seed`、训练/测试调用）未改动；`run.py` 因此成为只驱动分类任务的单机入口。

### 记录方式

`MIGRATION_MANIFEST.json` 的 `files[]` **保持迁移当时的逐字节记录不变**，另增 `deviations[]`：

```text
path      : run.py
migrated  : 15,419 字节，sha256 971f7312…53ee，blob 8250ae14…d48c
current   : 14,471 字节，sha256 fda45981…455e，blob 00708b9b…adae
```

第一阶段验收脚本据此调整：清单里属于 `deviations` 的路径改按 `current` 校验，**来源提交比对仍使用 `files[]` 里的迁移记录**，因此“迁移内容可追溯到来源提交”这一条不受影响。

### 验证

- 本地 `import run` 由 `ModuleNotFoundError` 转为成功。
- `python tests/verify_phase1_migration.py --device cpu` → VERDICT: PASS，其中迁移清单可追溯（94/94，含 1 个已记录偏离）、分类入口闭包、分类输入协议三项均 PASS。
- 6 个非分类 `exp_*` 模块仍未迁移；3 个启动即失败的模块缺口（`models.Roformer`、`layers.DAGCN`、`utils.ADFtest`）不受影响。

## 第二步服务器验证记录（2026-10-11）

按方案 §3 三步流程执行。第二阶段只做数据读取，**不涉及联邦轮次、参与客户端训练和 checkpoint**；因此使用完整 Setting1 与完整 Setting2 的全部样本做只读遍历，而不是“一轮一 epoch”的训练门槛。

### Git 一致性

- 本地提交：`1151e07408dcc949adef5957924127212db9580b`（`feat: 第二阶段联邦数据读取 + run.py 分类化补完`），父提交 `26c9122`。
- 服务器项目目录：`/home/fwl/Project/fedcosp`。拉取前工作区干净，`git pull --ff-only origin master` 为快进（`26c9122..1151e07`），拉取后 `git rev-parse HEAD` = `1151e07408dcc949adef5957924127212db9580b`，与本地一致。

### 环境

- 解释器：`/home/fwl/miniconda3/envs/torch/bin/python`（Python 3.7.12），torch 1.13.1+cu116。
- 本轮验证是纯数据读取，不使用 GPU；验证前后 `nvidia-smi` 记录：gpu0/gpu1 各占用 44.9 GiB（vLLM），gpu2 空闲，gpu3 由占用 40 GiB 变为空闲。
- 未安装任何依赖、未改动环境。

### 执行命令与结果

```text
~/miniconda3/envs/torch/bin/python tests/verify_phase2_data.py --config configs/fedcosp/rotatebearing_setting2.json
~/miniconda3/envs/torch/bin/python tests/verify_phase2_data.py --config configs/fedcosp/server_validation_setting1.json
```

两次均**退出码 0，VERDICT: PASS**。

| 项目 | Setting2 | Setting1 |
| --- | --- | --- |
| 客户端数 | 14 | 5 |
| TRAIN / VAL / TEST 样本 | 35,760 / 10,063 / 4,881 | 58,907 / 16,662 / 8,209 |
| TRAIN normal / fault | 7,402 / 28,358 | 12,074 / 46,833 |
| 与审计文档比对 | 全部一致 | 客户端数与三个 split 一致 |
| 数据目录只读确认 | 140 个文件，变化 0 | 50 个文件，变化 0 |

- 标签映射版本：`normal_fault@v1`（本地标签沿用各客户端 `desc.json` 的 `class_names`，`normal_local_index = 0`）。
- 逐客户端全量遍历 TRAIN/VAL/TEST：`semantic_y == (local_y != 0)` 全部成立，`padding_mask` 形状与取值正确，VAL/TEST 连续两次遍历标签序列完全相同，`dataset.label_counts()` 与遍历计数一致。
- 数据根目录：`/home/fwl/Project/dataset/RotateBearing`，Setting 目录 `00Base/Setting1`、`00Base/Setting2`；全程只读，未修改任何数据文件。

### 同一提交下的第一阶段回归

`~/miniconda3/envs/torch/bin/python tests/verify_phase1_migration.py --source-repo /home/fwl/Project/time-series-lib` → 退出码 0，VERDICT: PASS；`import run` 显示为成功，迁移清单 94/94（含 `run.py` 的 1 处已记录偏离），来源提交比对仍为 94/94。

### 结论

第二阶段的接口与数据约定在真实数据上通过：14 + 5 个客户端都能建出独立的 TRAIN/VAL/TEST DataLoader，标签映射、batch 契约、固定顺序与只读要求全部满足。本轮为代码门槛验证，不使用模型、不训练，不能进入实验结果、消融表或模型选择。

### 未解决问题

1. 服务器根分区 `/dev/nvme1n1p2` 仍 100% 占用（见上）。
2. `dataset.root` 与机器绑定，本地复跑必须用 `--root` 或 `FEDCOSP_DATA_ROOT` 覆盖。

## 服务器临时目录与磁盘影响评估（2026-10-11）

起因：根分区 `/dev/nvme1n1p2`（挂载 `/`）100% 占用，`/tmp` 在其上。实测结论如下，用于判断是否影响正式实验。

### 实测结果

| 探测 | 结果 |
| --- | --- |
| `head -c 4096 /dev/zero > /tmp/x` | **失败**：`No space left on device`（0 字节文件能建，写内容不行） |
| `tempfile.gettempdir()`（TMPDIR 未设置） | **`/home/fwl`** —— Python 会挑第一个能真正写入内容的候选目录，`/tmp` 被跳过 |
| 4 KiB 临时文件写入 + `torch.save` | 均成功（落在 `/home/fwl`） |
| `TMPDIR=/home/fwl/tmp` 显式指定 | 同样成功，行为一致 |

### 正式实验各环节的落盘位置

| 内容 | 位置 | 是否受影响 |
| --- | --- | --- |
| 数据集 | `/home/fwl/Project/dataset/RotateBearing` | 否 |
| 代码与 checkpoint/日志 | `/home/fwl/Project/fedcosp`（`outputs/`） | 否 |
| HuggingFace 权重缓存 | `~/.cache/huggingface`（`HF_HOME` 未设置时的默认值） | 否 |
| torch hub / CUDA 计算缓存 | `~/.cache/torch`、`~/.nv` | 否 |
| DataLoader 多进程共享内存 | `/dev/shm`（63G，已用 1%） | 否 |
| Python `tempfile` | 实测解析到 `/home/fwl` | 否 |

### 结论与操作要求

正式实验的 Python 路径不受影响。真正会踩坑的只有“显式写 `/tmp`”的场景：

1. shell 重定向与 `tee` 不要写 `/tmp`（本轮第一阶段验证就踩过一次），日志写到项目目录下的 `outputs/`。
2. 少数硬编码 `/tmp` 的工具需要单独指定目录，例如 `torch.compile` 的 inductor 缓存（`TORCHINDUCTOR_CACHE_DIR`）；当前方案不使用 `torch.compile`。
3. 统一保险做法：训练命令前 `export TMPDIR=/home/fwl/tmp`（该目录已创建）。

根分区写满本身仍未处理，占用方是其他用户的数据（`/yxstar_data` 546G、`/workspace/ckpt` 427G），需要管理员介入；它与 `/home` 是不同分区，互不影响。

## 第三步联邦学习代码记录（2026-10-11）

### 新增文件与职责

| 文件 | 职责 |
| --- | --- |
| `federated/aggregation.py` | `get_trainable_state` / `load_trainable_state` / `fedavg` / `fedprox_penalty` / `state_distance` |
| `federated/model_io.py` | `MODEL_CONFIG_DEFAULTS`、`build_model_config`、`build_model`、`forward_classification` |
| `federated/metrics.py` | `binary_metrics`（accuracy / macro-F1 / balanced accuracy / fault F1 / ROC-AUC）、`aggregate_client_metrics` |
| `federated/client.py` | `FederatedClient.train_round` / `evaluate` |
| `federated/server.py` | `FederatedServer.run_round` / `fit` / checkpoint 与 history 持久化 |
| `exp/exp_federated.py` | 从配置装配数据、模型、客户端、服务器；`run_federated()` 写产物 |
| `run_federated.py` | 联邦训练唯一入口（命令行覆盖配置字段） |
| `tests/verify_phase3_federated.py` | 第三阶段验收：接口、聚合、前向、FedProx、指标、参与率抽样、端到端、可复现 |

`federated/__init__.py` 是 0 字节包标记，与 `models/`、`layers/`、`utils/`、`data_provider/`、`exp/` 保持一致。

### 关键设计决定

1. **聚合对象**：`requires_grad` 为真的参数 + 浮点 buffer（BatchNorm 的 `running_mean` / `running_var`）；整数 buffer（`num_batches_tracked`）是计数器，不参与平均。冻结的骨干若 `requires_grad=False` 就不进入通信内容，为后面 MOMENT 只聚合共享头留好了口子。
2. **模型 configs 默认值集中在一处**：`MODEL_CONFIG_DEFAULTS` 覆盖 `models/*.py` 里出现的全部 50 个 `configs.<attr>`，取值来源是 `run.py` 的 argparse 默认值加各分类脚本的实际参数（`d_model 128 / d_ff 512 / e_layers 3 / top_k 3 / graph_k 64 / dropout 0.1 / embedding_position multiscale_tf`）。`seq_len`、通道数、类别数由数据决定，配置不能覆盖。配置里出现默认值表以外的参数会在日志里显式提示，避免拼错后静默生效。
3. **`use_cl` 置 false**：上游 GraphformerTFCE 配方带对比学习项，本轮联邦基线只训共享 `normal/fault` 二分类，因此关掉 `use_cl`，模型只返回 logits。这是相对上游配方的有意偏离，写在配置的 `_params_note` 里。
4. **选择与评估**：每轮在 VAL 上算客户端宏平均 macro-F1（`client_macro_f1`），只有它决定最佳 checkpoint；TEST 在 `fit()` 最后用最佳状态评估一次，不参与任何选择。
5. **三种算法**：`local_only` 不聚合（各客户端从同一初始状态出发后各自训练）；`fedavg` 按 TRAIN 样本数加权；`fedprox` 复用 fedavg 聚合，近端项 `mu/2 * ||w - w_global||^2` 加在本地损失里。参与率小于 1 时按 `seed + round` 做可复现抽样。
6. **自检开关**：`federated.local_max_batches` 只用于限制每轮每客户端的批次数（代码门槛），正式实验为 0；`run_federated.py --model` 支持在同一协议下换模型做对照。
7. **产物**：`summary.json`、`rounds.json`、`run.log`、`best.pt`。`*.pt` 已被 `.gitignore` 排除，其余结果文件按确认结论可同步。

### 本地自检（`tests/verify_phase3_federated.py`，CPU）

36/36 通过，退出码 0：

- 10 项接口签名与方案 §4 完全一致（`forward_classification(model, x, padding_mask)`、`fedavg(states, num_examples)`、`FederatedClient(client_id, model, loaders, cfg, device)` 等）；
- `fedavg` 手算比对 `[0,2]/[4,0]` 权重 1:3 → `[3.0, 0.5]`；样本数为 0 时报错；
- 状态提取-写回是恒等变换（L2 距离 0）；
- `CNNLSTM`（直接返回 logits）与 `GraphformerTFCE`（返回 tuple）都得到 `[4, 2]`；
- FedProx 起点 0、偏离后为正、`mu=0` 返回 `None`；
- 指标与 sklearn 直接计算一致；客户端宏平均与最差客户端正确；单类 split 的 AUC 记为 `nan` 而不是报错；
- 端到端（2 客户端、1 轮、1 epoch、限 2 个 batch）：4 个产物齐全、checkpoint 含 `global_state`、聚合确实改变参数（L2 33.88）、TEST 只评一次且覆盖全部客户端；
- 同 seed 跑两次，聚合结果完全相同。

## 第三步服务器验证记录（2026-10-11）

方案 §3 步骤 3 的门槛：完整 Setting1、5 个客户端、1 个全局轮次、每客户端 1 个本地 epoch、全参与。

### Git 一致性

- 本地提交：`f53e956afda2c8192a882d22c74d51f153b57db4`（`feat: 第三步通用联邦学习代码`），父提交 `33a9174`。
- 服务器项目目录：`/home/fwl/Project/fedcosp`。`git pull --ff-only origin master` 为快进（`33a9174..f53e956`），拉取后 `git rev-parse HEAD` = `f53e956afda2c8192a882d22c74d51f153b57db4`，与本地一致，工作区干净。

### 验证配置与环境

| 项 | 值 |
| --- | --- |
| 配置文件 | `configs/fedcosp/server_validation_setting1.json` |
| 数据 | `/home/fwl/Project/dataset/RotateBearing/00Base/Setting1`（5 客户端） |
| Setting / 轮次 / 本地 epoch | Setting1 / 1 / 1 |
| 参与客户端 | 5/5（participation = 1.0） |
| 模型 | GraphformerTFCE（d_model 128、d_ff 512、e_layers 3、graph_k 64、use_cl false） |
| 优化器 / 学习率 | RAdam / 0.001，batch 32 |
| 解释器 | `/home/fwl/miniconda3/envs/torch/bin/python`（Python 3.7.12） |
| torch / CUDA | 1.13.1+cu116 / 11.6 |
| 设备 | `cuda:2`（auto 选中：gpu0/gpu1 被 vLLM 占用） |
| seed | 3407 |

### 执行命令与结果

```text
cd /home/fwl/Project/fedcosp
export TMPDIR=/home/fwl/tmp
~/miniconda3/envs/torch/bin/python run_federated.py --config configs/fedcosp/server_validation_setting1.json
```

- **退出码 0，无 traceback**，5/5 客户端完成本地训练与聚合，共 58,907 个训练样本，总耗时 410.30s。
- 产物全部写出：`outputs/server_validation_setting1/` 下的 `summary.json`、`rounds.json`、`run.log`、`best.pt`（`best.pt` 被 `.gitignore` 排除）。这些产物留在服务器上，未回传本地仓库。
- 另跑 `tests/verify_phase3_federated.py --device auto` → 36/36 通过，退出码 0。

本轮 VAL/TEST 指标（**门槛数据，不是实验结果**）：第 0 轮 VAL 客户端宏平均 macro-F1 = 0.4541；TEST 客户端宏平均 accuracy 0.7890、macro-F1 0.4444、balanced accuracy 0.5016、fault F1 0.8819、ROC-AUC 0.8209，最差客户端 Client2（macro-F1 0.4286）。

这组数字只说明“一轮一 epoch 的代码门槛跑通了”：训练损失降到 0.2147，而 normal/fault 比例为 1:3.8，模型在单个 epoch 内退化成“全判 fault”，因此 balanced accuracy ≈ 0.50、macro-F1 ≈ fault-F1 的一半。**按方案 §2.3 与 §3，该结果不得进入实验结果、消融表或模型选择。**

### 结论

第三步的通用联邦代码在真实数据与 GPU 上通过门槛：FedAvg 广播、本地训练、按样本数加权聚合、VAL 选优、TEST 末次评估、checkpoint 与日志落盘全部按预期执行。下一步是在同一协议下接入 MOMENT-1-base 并填写正式实验的轮数与 epoch。

## Graphformer 家族删除记录（2026-10-11）

处理方式经用户确认：Graphformer 特有内容全部删除，时序基础编码保留。

### 删除清单（27 个文件）

| 目录 | 文件 |
| --- | --- |
| `models/`（14） | Graphformer、Graphformer2、GraphformerCE、GraphformerTFCE、GraphformerTFCE_v2、GraphformerV2、GraphformerV3、GraphformerV3_CLV1、GraphformerV4、GraphformerV5、Graphformer_CL、GraphV3_CLV1_Patch、PatchGraph、GraphAttentionConv |
| `layers/`（13） | GraphAttention、GraphAttentionCE、GraphAttentionConv、GraphAttentionTFCE、GraphAttentionTFCE_v2、GraphAttentionV2、GraphAttentionV3、GraphAttentionV3_CLV1、GraphAttentionV4、GraphAttentionV5、SimpleGraphAttention、DAGCN、PeriodHeadAttention |

删除前先做过依赖核对：这 13 个 layer 只被上述模型引用（`DAGCN`、`PeriodHeadAttention` 连模型都不引用），删掉不影响任何保留文件。

### 保留内容

- 时序基础编码层全部保留：`Embed`、`Transformer_EncDec`、`SelfAttention_Family`、`Autoformer_EncDec`、`Conv_Blocks`、`Crossformer_EncDec`、`ETSformer_EncDec`、`FourierCorrelation`、`MultiWaveletCorrelation`、`Pyraformer_EncDec`、`StandardNorm`、`AutoCorrelation`。
- 非图分类模型保留：`Transformer`、`CNNLSTM`、`WDCNN`、`CLFormer`、`Liconvformer`、`Convformer_NSE`，以及 TSLib 系列（`PatchTST`、`iTransformer`、`TimesNet`、`Autoformer` 等）。
- `federated/model_io.py` 的 `MODEL_CONFIG_DEFAULTS` 同步清掉图机制相关键（`graph_k`、`use_gnn`、`use_dynamic`、`fixed_k`、`pool_k`、`sample_k`、`gcn_*`、`use_cl`、`cl_lambda`、`bal_lambda`），并已确认保留的模型都不再读取这些属性。

### 可追溯性处理

`MIGRATION_MANIFEST.json` 的 `files[]` 仍是迁移当时的 94 条逐字节记录，另加两段：

- `removals[]`：记录 27 个被删文件及其迁移时的 SHA-256 与大小，附原因与后续动作；
- `deviations[]`：新增 `exp/exp_basic.py`（删除对应 import 与 model_dict 条目，3,258 → 2,381 字节），`run.py` 的既有偏离保持不变。

`tests/verify_phase1_migration.py` 相应更新：`removals` 里的路径改为校验“确实不存在”，存在的 67 个文件仍逐个校验 SHA-256 与 git blob，来源提交比对仍使用迁移记录（94/94）。

### 对照模型变更

从零训练对照由 `GraphformerTFCE` 改为 `Transformer`，涉及三处：方案 §1 与 §4 迁移清单、方案 §5 的对照模型列表、`MOMENT_BACKBONE_DECISION.md` 的决策句与基线清单；服务器验证配置 `server_validation_setting1.json` 的 `model` 段改为 `Transformer`（d_model 128 / d_ff 512 / e_layers 3 / dropout 0.1 / embedding_position all）。

### 本地验收

| 阶段 | 结果 |
| --- | --- |
| 第一阶段 | VERDICT: PASS——67/67 个仍存在的迁移文件字节一致，27 个按 `removals` 确认已删除，导入 68/70（2 个已知缺口），分类入口闭包全通，`import run` 成功，5 个保留模型 `[8,1024,1]`→`[8,2]` |
| 第二阶段 | VERDICT: PASS（Setting2 全量只读遍历，数据未改动） |
| 第三阶段 | 37/37 通过——tuple 输出适配改用桩模型验证，不再依赖已删除的 GraphformerTFCE |

## MOMENT 骨干接入记录（2026-10-11）

### 权重与位置

| 项 | 值 |
| --- | --- |
| 项目内权重目录 | `/home/fwl/Project/fedcosp/pretrained/MOMENT-1-base`（config.json、model.safetensors、README.md） |
| 来源 | A6000 上既有的 `~/Project/fedpaad/models/MOMENT-1-base`（同一份下载，服务器本地 `cp`，未走网络） |
| `model.safetensors` SHA-256 | `1a436826ffe618273ec62b9656dc4cab8edc470364f104e90542a4ebc14fb825` |
| 钉住的 revision | `5e44b0ea26376a176360f87831124e018f876d96`（HF 缓存 `refs/main`） |
| 未复制 | `pytorch_model.bin`（与 safetensors 等价的 454M 冗余文件） |
| Git 同步 | `pretrained/`、`*.safetensors`、`*.bin` 都在 `.gitignore` 里，权重不进仓库；仓库里只有代码与配置 |

### 运行环境变更

MOMENT 需要 `momentfm`，而项目原来的 conda `torch` 环境是 Python 3.7.12 / torch 1.13.1，装不了。经确认改用 A6000 上已有的 conda env **`qwen35`** 作为项目运行环境：Python 3.10.20、torch 2.3.1+cu121、transformers 4.33.3、momentfm 0.1.4。为跑通全部验收脚本，在该环境补装（约束文件钉住 torch/numpy/pandas，未改动已装版本）：

```text
einops 0.8.2、reformer-pytorch 1.4.4、sktime 1.2.0、patool 4.0.1、
scikit-learn 1.7.2、scipy 1.15.3、matplotlib 3.10.9（及其依赖）
```

后续服务器上所有命令统一用 `~/miniconda3/envs/qwen35/bin/python`。

### 接入方式

`models/moment_wrapper.py` 以 `MOMENTPipeline.from_pretrained(path, model_kwargs={"task_name": "embedding", "seq_len": 1024})` 加载本地权重，冻结全部骨干参数，接一个 `nn.Linear(768, num_class)`；`forward(x_enc, x_mark_enc, x_dec, x_mark_dec)` 先把 `[B, L, C]` 转成 `[B, C, L]`，返回 `logits: [B, K]`，与已迁移模型协议一致，因此 `federated/model_io.forward_classification` 不需要任何特判。`momentfm` 只在 `__init__` 里导入，没装该包的环境仍可 import 本模块。

### 自检发现并修掉的问题

`tests/verify_moment_backbone.py` 第一次运行报出 **共享状态里混进了骨干的 `patch_embedding.position_embedding.pe`**：它是冻结的浮点 buffer，而 `get_trainable_state` 原来的规则是“所有浮点 buffer 都聚合”，于是每轮会白白通信约 384 万个参数，与 `MOMENT_BACKBONE_DECISION.md` 的“服务器只聚合共享头”相矛盾。

已改为只聚合 `running_mean` / `running_var` 这两类 BatchNorm 统计量。修正后：MOMENT 的共享状态只剩 `head.weight` / `head.bias` 共 1,538 个参数；`CNNLSTM`（4 个 BN 统计量）与 `WDCNN`（6 个）仍照常聚合，行为不变。

### 服务器验收结果（qwen35 环境，提交 `ae6fe9a`）

| 项 | 结果 |
| --- | --- |
| `tests/verify_moment_backbone.py` | 13/13 通过，退出码 0：骨干 113 个张量 / 109.6M 参数全部冻结；只有线性头可训练；`[4,1024,1]`→`[4,2]`；共享状态只含 `head.*`；一轮最小联邦（2 客户端、限 2 个 batch）跑通，checkpoint 只含 `head.bias` / `head.weight` |
| `tests/verify_phase1_migration.py --source-repo …` | VERDICT: PASS，退出码 0（删除 27 个文件后重新核对） |
| `tests/verify_phase3_federated.py --device auto` | 37/37 通过，退出码 0 |
| 方案 §3 门槛（`server_validation_setting1.json`） | 退出码 0，5/5 客户端，58,907 个训练样本，306.10s，4 个产物写出 |

§3 门槛这一轮的模型由 GraphformerTFCE 换成 Transformer，因此上面这条**取代**了此前那次 GraphformerTFCE 的门槛记录；两次都只是代码门槛。本轮 VAL 客户端宏平均 macro-F1 = 0.5737，TEST 客户端宏平均 macro-F1 = 0.5746、balanced accuracy = 0.5725、fault F1 = 0.8578、AUC = 0.6094，最差客户端 Client4（0.3365）。这些数字同样**不得进入实验结果、消融表或模型选择**（单轮单 epoch，且 Setting1 的 5 个客户端跨数据源差异极大，Client3/4/5 基本没学到 normal 类）。

## 缺陷修复记录（2026-10-11）

### 问题 1：`local_only` 每轮都被拉回初始状态（严重）

`FederatedServer.run_round` 无条件把 `self.global_state` 传给 `train_round`，而 `train_round` 开头就
`load_trainable_state` 把共享状态写回模型。对 `fedavg` 这是对的，对 `local_only` 就等于**每轮都从初始
权重重新开始**：方案 §6 的第 1 条基线（每客户端 local-only）在 `rounds > 1` 时实际只训练了一轮。

证据（把每轮种子固定，排除抽样差异）：

```text
修复前  round 0  train_loss=0.6536935270  val=0.4392333688
        round 1  train_loss=0.6536935270  val=0.4392333688
        round 2  train_loss=0.6536935270  val=0.4392333688   ← 三轮完全相同
修复后  round 0  train_loss=0.6536935270  val=0.4392333688
        round 1  train_loss=0.5825439592  val=0.5879578036
        round 2  train_loss=0.5318399618  val=0.6623051899   ← 正常累积
```

修法：`train_round(shared_state, round_idx)` 约定 ``shared_state=None`` 表示“保持当前权重继续训练”；
`run_round` 只对 `fedavg` / `fedprox` 下发全局状态，`local_only` 仅依赖 `__init__` 里那一次初始广播。
FedProx 的近端项也只在有共享状态时计算。

### 问题 2：每轮日志把聚合值当成各客户端自己的 macro-F1（报告错误）

`server.py` 的每轮日志写的是 `summary["client_macro_f1"]`（跨客户端宏平均），却按客户端逐个打印，
于是 5 个客户端显示同一个数字。§3 门槛日志里 “Client1=0.5737 … Client5=0.5737” 就是这么来的——
那是宏平均，不是各客户端的值。已改为打印 `per_client[client_id]["macro_f1"]`。

### 问题 3：NaN 选择指标会被选为“最佳”，并且之后永远无法更新

`_is_better` 先判断 `reference is None`，再判断 NaN，导致第一轮拿到 NaN 时直接入选；其后的轮次
`value > nan` 恒为假，最佳 checkpoint 就永远停在 NaN 上。已把 NaN 判断提到最前面。

### 顺带修掉的两处

- **每客户端 VAL 指标没有落盘**：`run_round` 把 `evaluate_clients("val")` 的逐客户端结果丢掉了，
  记录里只有聚合值。现在 `rounds.json` 每轮带 `val_per_client`，`summary.json` 带
  `val_per_client_at_best`（方案 §6 要求报告每客户端指标）。
- **缺少生效配置**：新增 `config_effective.json`，写出含命令行覆盖的最终配置，便于复现；
  `summary.json` 里不再重复整份配置。同时删掉两处死代码（`metrics.mean_metric`、
  `federated_data.describe_clients`）。

### 回归检查

`tests/verify_phase3_federated.py` 新增 6 项回归（共 43 项）：

- `fedavg` 每轮都重置为共享状态（收到 None 的轮次 = [False, False]）；
- `local_only` 之后不再重置（[True, True]），且两轮之间参数偏移继续累积（>1.5 倍）；
- NaN 不会入选、不会覆盖已有最佳，正常值可以入选。

本地三个阶段脚本全部退出码 0：阶段一 PASS、阶段二 PASS、阶段三 43/43 PASS。

### 服务器复验（提交 `98ebc6a`，qwen35 环境）

| 项 | 结果 |
| --- | --- |
| `tests/verify_phase1_migration.py` | VERDICT: PASS，退出码 0 |
| `tests/verify_phase3_federated.py` | 43/43 通过，退出码 0 |
| `tests/verify_moment_backbone.py` | 13/13 通过，退出码 0 |
| 方案 §3 门槛（Transformer，完整 Setting1） | 退出码 0，5/5 客户端，58,907 样本，305.95s，5 个产物写出 |

门槛日志第一次正确显示各客户端自己的值：`Client1=0.8163, Client2=0.8051, Client3=0.4397, Client4=0.3274, Client5=0.4403`（修复前这五个位置都是同一个聚合值 0.5737），与 TEST 的强弱分布一致。这轮 VAL 宏平均 0.5658、TEST 宏平均 0.5658、balanced accuracy 0.5637、fault F1 0.8585、AUC 0.6097，仍然是**单轮单 epoch 的门槛数据，不得作为实验结果**。

## 复查修复与显存重构记录（2026-10-11）

### P2-1：FedAvg 会受非零 `fedprox_mu` 影响

`federated/client.py` 原来只要 `shared_state` 不为空、`prox_mu > 0` 就加近端项，于是配置里留着 `fedprox_mu` 而 `algorithm` 写成 `fedavg` 时，FedAvg 会被悄悄变成 FedProx。已改为只在 `algorithm == "fedprox"` 时计算近端项；另外 `FederatedServer.__init__` 在算法不是 fedprox 却配了非零 `fedprox_mu` 时会在日志里明确提示该值不生效。

行为回归（`tests/verify_phase3_federated.py`，从相同初始权重出发、跑 2 个 step 比较参数更新量）：

```text
fedavg  mu=0 vs mu=5   更新量 L2 距离 0.000e+00   ← 不再受影响
fedprox mu=5           更新量 L2 距离 0.2857      ← 近端项确实生效
```

附带一个写测试时发现的实现事实：FedProx 的近端项在**第一步恒为 0**（此时本地权重就等于下发的全局状态，惩罚值与梯度都是 0），只有本地权重偏离之后才产生梯度。因此单 batch 的 FedProx 测试看不到任何差异，回归测试至少需要 2 个 step。

### P2-2：最差客户端未与 NaN 过滤保持一致

`federated/metrics.py` 里宏平均与标准差会过滤掉 NaN 客户端，但最差客户端用的是 `min(per_client.items(), key=...get(key, inf))`，NaN 和缺失键会以不可预期的方式参与比较（NaN 比较恒为假）。已改为先构造统一的“有效值”列表，宏平均、标准差、最差客户端三者都只用这批客户端。回归测试：加入一个 macro-F1 = NaN 的客户端后，宏平均仍为 0.7000，最差客户端仍是 Client2。

### 重构：共享冻结骨干 + 服务器不再持有模型

复查意见指出正式 Setting2 用 MOMENT 时会有 14（客户端）+ 1（server 的 `global_model`）= 15 份冻结骨干常驻显存，约 6.6 GB。已按建议重构：

1. `exp/exp_federated.build_experiment` 先构造原型模型，取出 `initial_state`；
2. 把**整体冻结**的子模块（MOMENT 的 `backbone`）预先塞进 `copy.deepcopy` 的 memo，客户端复制时直接复用同一个对象，只有 head 各自一份；共享前先 `module.eval()`；
3. 客户端建好后 `del prototype, shared_modules`，初始模型不再保留；
4. `FederatedServer.__init__(initial_state, clients, cfg)` —— 服务器只拿状态字典，训练、聚合、checkpoint 本来就只用状态字典。方案 §4 的接口签名同步更新。

安全性前提（已写进 `MOMENT_BACKBONE_DECISION.md`）：骨干保持冻结、保持 `eval()`、客户端串行运行。只共享“整体冻结”的子模块——子模块内只要还有可训练参数就仍按客户端各复制一份。后续若解冻骨干，必须恢复每客户端独立状态。

`tests/verify_moment_backbone.py` 增加复查要求的三项检查：

| 检查 | 期望 |
| --- | --- |
| 所有客户端 backbone 的对象/存储唯一 | 同一个对象，参数 `data_ptr` 相同 |
| head 彼此独立 | 对象不同、权重 `data_ptr` 不同 |
| 联邦状态只含 head | 每个客户端恰好 2 个张量（`head.weight` / `head.bias`） |

### 本地验证

阶段一 PASS、阶段二 PASS、阶段三 47/47 PASS（退出码全 0）。

### 服务器复验（提交 `5ebc3fe`，qwen35 环境）

| 项 | 结果 |
| --- | --- |
| `tests/verify_phase1_migration.py` | VERDICT: PASS，退出码 0 |
| `tests/verify_phase3_federated.py` | 47/47 通过，退出码 0 |
| `tests/verify_moment_backbone.py`（14 个 Setting2 客户端） | 21/21 通过，退出码 0 |
| 方案 §3 门槛（Transformer，完整 Setting1） | 退出码 0，5/5 客户端，5 个产物写出（含 `config_effective.json`） |

### 显存实测

用全部 14 个 Setting2 客户端装配 MOMENT 实验（只装配、不训练）：

```text
显存：已分配 0.43 GiB，预留 0.48 GiB（14 个客户端共享同一份骨干）
```

0.43 GiB 正好等于一份 MOMENT-1-base 的权重（109,635,456 参数 × 4 字节 ≈ 438 MB）。重构前是
14 份客户端副本 + 1 份 server `global_model` ≈ 15 × 0.41 GiB ≈ 6.2 GiB，现在只剩 1 份。

### 本轮 §3 门槛数据（仍是门槛，不作为实验结果）

VAL 宏平均 macro-F1 0.5781；TEST 客户端宏平均 macro-F1 0.5781、balanced accuracy 0.5766、
fault F1 0.8605、AUC 0.6112，最差客户端 Client4（0.3411）。

## 联邦训练入口与启动脚本（2026-10-11）

### 两种等价用法

```bash
# 1) 直接用 JSON 配置 + 命令行覆盖
python -u run_federated.py --config configs/fedcosp/rotatebearing_setting2.json \
    --algorithm fedavg --rounds 20 --local-epochs 1 --model MOMENT \
    --model-path ~/Project/fedcosp/pretrained/MOMENT-1-base

# 2) 用 bash 脚本（参数写在脚本顶部，和上游 Graphformer.sh 一样）
bash scripts/federated/02_fedavg_moment.sh 2
```

参数优先级：命令行 > 环境变量 `FEDCOSP_DATA_ROOT` > JSON 配置。实际生效的整份配置会写成
`config_effective.json` 与结果放在同一目录，事后可直接复现。

### 新增脚本（`scripts/federated/`，按方案 §6 的顺序编号）

| 脚本 | 用途 | 关键参数 |
| --- | --- | --- |
| `00_server_validation.sh` | 方案 §3 步骤 3 的一轮一 epoch 代码门槛 | Setting1、5 客户端、rounds 1、epochs 1、Transformer |
| `01_local_only.sh` | §6 第 1 项：每客户端 local-only 基线 | Setting2、MOMENT、rounds 20、epochs 1、不聚合 |
| `02_fedavg_moment.sh` | §6 第 2 项：MOMENT-1-base + FedAvg | Setting2、14 客户端、rounds 20、epochs 1 |
| `03_fedavg_transformer.sh` | §6 第 3 项：Transformer 从零训练对照 | Setting2、d_model 128 / d_ff 512 / e_layers 3、batch 32 |
| `04_fedprox_moment.sh` | §6 第 4 项：FedProx | 与 02 同参，只改算法与 `MU` |

约定：

- 第一个位置参数是 GPU 编号（`export CUDA_VISIBLE_DEVICES=$1`），与上游脚本一致；其后所有参数原样透传给
  `run_federated.py`，例如 `bash scripts/federated/03_fedavg_transformer.sh 2 --rounds 2 --clients Client1,Client2`；
- 脚本自动 `cd` 到仓库根目录，可在任意路径下调用；
- `PYTHON` 默认取 `~/miniconda3/envs/qwen35/bin/python`（A6000 上的项目环境），可用环境变量覆盖；
- 自动 `export TMPDIR=${TMPDIR:-$HOME/tmp}` 并建目录，避开 A6000 写满的 `/tmp`；
- `ROUNDS` / `LOCAL_EPOCHS` 目前是建议值（20 / 1），正式实验计划确认后改脚本顶部的变量即可。

方案 §8 的目录树已补上 `scripts/federated/`。

### 脚本验证（A6000，提交 `ea2e5cf`）

- `bash -n` 语法检查：5 个脚本全部通过；
- 冒烟 1：`bash scripts/federated/00_server_validation.sh 2 --clients Client1,Client2 --local-max-batches 2` → 退出码 0，5 个产物写出；
- 冒烟 2（确认脚本变量真的传到了训练里）：`… --clients Client1 --local-max-batches 1 --d-model 64 --n-heads 4 --learning-rate 0.002 --seed 999` → 运行日志显示 `seed: 999`、`模型参数覆盖: {'d_model': 64, 'n_heads': 4}`、`model_name: Transformer`，与脚本顶部变量一致。

顺带修掉一处文档残留：`server_validation_setting1.json` 的 `_scope` 还写着"验证用从零训练的 GraphformerTFCE"，已改为 Transformer。

## 联邦早停机制（2026-10-11）

### 背景

原来 `federated.rounds` 是固定轮数，结果直接依赖这个人为选的数字。联邦学习中与之对应的标准做法是
**按验证指标停**，而不是跑满预算：

| 机制 | 说明 | 我们的用法 |
| --- | --- | --- |
| 全局早停 | 每轮聚合后在客户端验证集上评估全局模型，连续 `patience` 轮无提升就停 | 主机制，`evaluation.patience` |
| 每客户端早停 | 每个客户端保留自己最好的那一轮 | `local_only`（它本来就是"每客户端一个模型"） |
| 验证队列 | 只让部分客户端上报验证指标，降低评估开销 | 暂不需要（14 个客户端评估很便宜） |
| 按目标指标报告 | 报告"到最佳轮次用了多少轮"，让结论不依赖预算 | `rounds_run` / `best.round` / `client_best_rounds` |

### 实现

- `evaluation.patience`（默认 0 = 不早停）、`evaluation.min_rounds`（默认 1，至少跑几轮再看）；
- 早停判据用与 checkpoint 选择完全相同的 `selection_metric`（默认 `client_macro_f1`），所以
  "选哪一轮"和"什么时候停"不会互相矛盾；
- `federated.rounds` 现在是**上限预算**：`summary.json` 里同时给出 `rounds`（预算）、`rounds_run`、
  `stopped_early`、`best.round`，以及 `local_only` 的 `client_best_rounds`；
- `local_only` 的 checkpoint 不再是"整体最佳那一轮的所有客户端状态"，而是**每个客户端各自最佳轮次**
  的状态。这一点很重要：客户端 A 可能第 3 轮最好、客户端 B 第 15 轮最好，取同一个全局轮次会
  系统性地压低先到峰值的客户端；
- 运行日志会明确打印早停原因，例如：
  `[early-stop] 第 12 轮后停止：client_macro_f1 连续 5 轮没有提升（最佳 0.7123 @ 第 7 轮，已跑 13/20 轮）`。

### 新增回归测试（`tests/verify_phase3_federated.py`，共 53 项）

| 检查 | 结果 |
| --- | --- |
| `patience=2` 且指标在第 1 轮后走平 | 第 3 轮后停，`rounds_run=4`，`stopped_early=True`，`best.round=1` |
| `min_rounds=2` 保护 | 至少跑满 2 轮才允许停 |
| `patience=0` | 跑满预算且不标记早停 |
| `local_only` 两客户端最佳轮次不同（第 0 / 第 1 轮） | 各自保留自己的最佳轮次；恢复后状态偏移比值为 2.0（桩客户端每轮给参数加 0.01），证明恢复的确实是各自那一轮 |

### 需要确认的参数

四个实验脚本顶部现在有 `ROUNDS`（上限）、`LOCAL_EPOCHS`、`PATIENCE=5`、`MIN_ROUNDS=2`。
`ROUNDS` 只在"一直有提升"时才会被跑满，所以真正的行为由 `PATIENCE` 决定。

### 判停口径（2026-10-11 补）

判停和选 checkpoint 用的是**同一个预先声明的指标**：`evaluation.selection_metric = client_macro_f1`，
即所有客户端各自 VAL `macro_f1` 的**等权平均**（每客户端一票，不按样本数加权）。选它而不是 accuracy
的原因：共享任务 normal:fault = 1:3.8，accuracy 会把"全判 fault"的退化解算成约 0.79，而 macro-F1 对
两类对称，退化解只有约 0.5。

判停怎么用这个指标，取决于"模型归谁"：

| 算法 | 判停判据 | 理由 |
| --- | --- | --- |
| `fedavg` / `fedprox` | 聚合指标（客户端宏平均）连续 `patience` 轮无提升 | 只有一个共享模型，聚合指标就是它的验证曲线 |
| `local_only` | **所有**客户端各自的 VAL `macro_f1` 都连续 `patience` 轮无提升 | 每个客户端一个模型、各自保留最佳轮次；用聚合平均判停会被"有的涨有的跌"误伤——平均已经走平，但仍在涨的客户端会被提前掐掉 |

回归测试覆盖了这个差异：Client1 第 0 轮见顶后走平、Client2 一直涨到第 1 轮的场景下，按聚合判停会在
第 2 轮就停，按"全体停滞"判停则等到第 4 轮，后者的后期收益不会被丢掉。

## 正式实验结果：local-only 基线（2026-10-12）

### 运行信息

| 项 | GPU2 | GPU3 |
| --- | --- | --- |
| 设置 | Setting2（14 客户端） | Setting1（5 客户端） |
| 模型 | MOMENT-1-base，冻结骨干 + 线性头（1,538 个可训练参数） | 同左 |
| 参数 | ROUNDS=100、LOCAL_EPOCHS=1、PATIENCE=10、MIN_ROUNDS=5、batch 64、num_workers 4、RAdam、lr 0.001、seed 3407、participation 1.0 | 同左 |
| 实跑轮次 / 早停 | 100 / 100，**未触发**（最佳第 99 轮） | 100 / 100，**未触发**（最佳第 97 轮） |
| 耗时 | 161.8 min | 257.8 min |
| 产物 | `outputs/Setting2_local_only_moment_seed3407/`（summary.json、rounds.json、run.log、best.pt、config_effective.json） | `outputs/Setting1_local_only_moment_seed3407/`（同样 5 个文件） |

### TEST 结果（各客户端用各自最佳轮次的状态，只在训练结束后评估一次）

| 设置 | 客户端宏平均 macro-F1 | balanced acc | accuracy | fault F1 | AUC | 最差客户端 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Setting2 | **0.9270** | 0.9222 | 0.9618 | 0.9773 | 0.9795 | Client10（0.5656） |
| Setting1 | **0.9354** | 0.9309 | 0.9608 | 0.9759 | 0.9790 | Client3（0.7482） |

Setting2 逐客户端（macro-F1）：Client1 1.0000、Client2 1.0000、Client3 1.0000、Client4 0.9838、Client5 0.9922、
Client6 1.0000、Client7 1.0000、Client8 1.0000、Client9 0.6450、Client10 0.5656、Client11 0.9652、
Client12 0.9805、Client13 0.9671、Client14 0.8779。

Setting1 逐客户端（macro-F1）：Client1 0.9875、Client2 1.0000、Client3 0.7482、Client4 0.9806、Client5 0.9609。

### 三个值得记下来的观察

1. **早停没有触发，轮次预算的约束没有解除。** 两条都跑满 100 轮，最佳轮次分别在 99 / 97，VAL 曲线到
   第 100 轮仍在缓慢上升（Setting2 末段每轮 +0.001 量级）。原因是曲线几乎每 10 轮内都会刷新一次最大值，
   `patience=10` 永远等不到连续 10 轮无提升。所以这一轮结果**仍然依赖 `ROUNDS=100` 这个预算**，
   不能声称"轮数不影响结论"。后续要么把上限提到曲线真正走平（代价是时间），要么改用目标指标口径报告
   （例如"达到最佳值 99% 需要多少轮"）。
2. **各客户端的最佳轮次极其分散**，正好印证了 `local_only` 每客户端保留最佳轮次的设计：Setting2 从
   Client1@r7 一直到 Client13@r99，Setting1 从 Client1@r1 到 Client3@r97。如果只取一个"全局最佳轮次"
   的快照，先收敛的客户端会被后收敛的拖累。
3. **瓶颈集中在 PU 客户端**：Setting2 的 Client9（PU N09，0.6450）与 Client10（PU N15，0.5656）、
   Setting1 的 Client3（PU-all，0.7482）明显低于 CWRU（≈1.00）与 SEU（0.88–0.99）。这与
   `DATASET_AUDIT_ROTATEBEARING.md` 提示的跨数据源异质性一致，也是后续做联邦聚合时最该盯住的客户端。

### 口径说明

本轮是**单种子（3407）的正式结果**，可以进入结果表；但它只是 §6 的第 1 项（local-only 基线）。
`Setting1` 按方案只作压力测试，不与 `Setting2` 合并算总分。跨种子的均值/标准差尚未做（§5 要求多
种子），后续补。

## FedCoSP 方法重新定锚（2026-10-12）

### 依据与结论

- 重新核对 `E:\BaiduSyncdisk\cloud\博士组会PPT\2026-09-29-费伟伦\2026-09-29-费伟伦-备注版.pptx` 第 6--9 页及备注后，确认 FedCoSP 的既定主线是：**Semantic Projection → Common-Semantic Multi-Prototype Learning → Hierarchical Personalization**。
- 方法只在 `Normal/Fault` 父语义上协作，最终主任务仍是每个客户端的本地 4/5 类细粒度诊断；不能把此前冻结 MOMENT 的二分类 local-only/FedAvg 结果作为最终任务结果。
- MOMENT 采用冻结基座上的共享 PEFT 微调；共享 PEFT/coarse head/公共原型可上行聚合，private residual adapter 与本地 fine head 永远留在客户端。
- 新增设计文档：`FEDCOSP_METHOD_SPEC.md`。本次只完成方法规格和实现边界的修订，**未修改训练代码、配置或既有实验产物**。

### 后续实现门槛

实现必须先显式划分 shared/private state，再实现 multi-head loss、类级原型统计聚合和本地拓扑保护。服务器一轮一 epoch 的 Setting1 全量数据运行仍只用作本轮代码门槛，正式结果必须来自完整 Setting2 训练。

### MOMENT backbone 对照修订（2026-10-12）

- 新增对照意见明确区分了**诊断语义粒度**和**网络参数粒度**。前者是 FedCoSP 的 M1--M3 核心，后者是实现与容量选择；不将动态 layer-wise sharing 纳入当前方法贡献。
- 将原规格中“第一版固定冻结 MOMENT”的表述改为受控假设：F1 为冻结 MOMENT + 完整 FedCoSP，F2 为冻结低层 + 高层共享 LoRA/adapter + 完整 FedCoSP（主候选），F3 为全参数/固定高层微调的上限检查。
- 私有残差分支改为接收共享投影前特征和共享语义特征，即 $z_i^p=A_i(h,z_i^s)$，避免 coarse 投影压缩后本地细粒度信息无法恢复。
- 本次只修订方法规格与本日志；未修改训练代码、配置或实验产物。

### FedCoSP 查新与贡献边界（2026-10-12）

- 系统核查了 FedIFL、FedAlign、FedPCL、FedProto、FedTGP、FedCRL/FedCoSR、FedCPG、FedCPD、旋转机械 PFL、FedBDFT、FedMGP、FedDPA 和 Fed-GCD。新增报告 NOVELTY_REVIEW_FEDCOSP.md。
- 结论：FedIFL 是最接近的故障诊断工作，但它显式构造 global fine-label union、用生成器和 invariant/specific disentanglement 进行源到目标诊断；FedCoSP 只能以不构造 fine-label union、仅共享父语义、无类别对应多原型软组成和 local fine-preservation 的组合立足。
- 当前结论为 PROCEED WITH CAUTION：没有发现完全同构的工作，不应否定 idea；但若实现退化为 shared-private PFL 加普通 class-prototype loss，则 novelty claim 不成立。
- 本次只新增查新文档和日志，未修改训练代码、配置或实验产物。

### 方法规格与查新结果对齐（2026-10-12）

- 修订 `FEDCOSP_METHOD_SPEC.md`：将本地 fine 类原型上行改为固定大小的 Normal/Fault-slot 加权和与权重；类别分组和软分配只在客户端发生，服务器不接收逐 fine 类向量或标识。该通信协议仍不提供形式化隐私保证。
- 把 prototype matching 明确为客户端可微损失，把公共原型分散/空 slot 监测放在服务器统计更新侧；不再把对固定原型库无效的分散项写进客户端总损失。
- 明确共享投影前特征进入私有分支、样本级残差预算、TRAIN 内的本地类间关系锚点，以及只对本批实际出现的类别计算原型/拓扑项。
- 将本地线性头（F0a）与 FedRep 风格联邦共享投影（F0b）分开；F3 固定为全参数微调上限检查，F2 专指 MOMENT 内部高层 LoRA/adapter。新增相同 F2 容量下的无语义机制对照。
- 同步更正 `NOVELTY_REVIEW_FEDCOSP.md` 中的上传统计量描述。未改训练代码、配置或实验产物；所有实现与效果仍待后续验证。

### Markdown 公式格式统一（2026-10-12）

- 已核查项目内 6 份 `.md`：行内公式统一为 `$...$`，独立公式统一为单独成行的 `$$` 包裹；本轮实际转换位于方法规格与本日志。
- 检查结果：无旧式 LaTeX 定界符、未闭合公式或未闭合代码围栏；代码块内容未改动。此次是文档格式调整，未运行模型实验。

## 多分类 local-only 基线结果（2026-10-12）

每客户端用**自己的** 4/5 类标签空间训一个私有诊断头（`task.target=local`），MOMENT 骨干冻结。
两条都跑满 100 轮、早停未触发。产物：`outputs/Setting{1,2}_local_only_multiclass_moment_seed3407/`
（`best.pt` 留在服务器、不入库）。

| 设置 | 客户端 | 实跑/上限 | 最佳轮次 | TEST 客户端宏平均 macro-F1 | balanced acc | accuracy | OvR AUC | 最差客户端 | 全局最差类 | 耗时 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| Setting2 | 14 | 100/100 | 99 | **0.7302** | 0.7325 | 0.7506 | 0.9257 | Client10（0.5064） | InnerRace@Client7（0.1587） | 162.8 min |
| Setting1 | 5 | 100/100 | 97 | **0.7788** | 0.7798 | 0.7870 | 0.9472 | Client3（0.6083） | FAT_OR@Client3（0.4777） | 258.3 min |

Setting2 逐客户端 macro-F1：Client1 0.7924、Client2 0.8200、Client3 0.8016、Client4 0.8265、
Client5 0.7060、Client6 0.7944、Client7 0.6913、Client8 0.8436、Client9 0.5181（PU）、
Client10 0.5064（PU）、Client11 0.8497（SEU-B）、Client12 0.8763（SEU-B）、
Client13 0.6688（SEU-G）、Client14 0.5282（SEU-G）。

Setting1 逐客户端 macro-F1：Client1 0.9299（CWRU-DE）、Client2 0.8342（CWRU-FE）、
Client3 0.6083（PU）、Client4 0.8691（SEU-B）、Client5 0.6523（SEU-G）。

### 观察

1. **两条都受轮次预算约束，没跑到收敛**：14 个客户端的最佳轮次全在 r94–r99，Setting1 全在
   r92–r98，VAL 曲线到第 100 轮仍在上升（Setting1 末段 0.806 → 0.807）。要提高轮次上限
   （或改用 `local_epochs>1`）才能谈"收敛结果"。
2. **难度集中在类而不是客户端**：CWRU 的 `InnerRace` 在 5 个客户端上只有 0.159–0.442（同一
   数据集的 `Normal` 几乎都是 1.000）；SEU gear 的 `Miss` 是 0.178/0.480；PU 五个类全在
   0.30–0.73。这与 C2 的动机一致——单一故障中心会把"同类不同损伤程度"压在一起。
3. **排序能力远好于阈值化分类**：全局 OvR AUC 0.926（Setting2）/ 0.947（Setting1）对
   宏平均 macro-F1 0.730 / 0.779，瓶颈在决策边界与类间重叠，不是表征没有信息。也说明用
   `stop_metric=client_macro_roc_auc` 判停会得到更稳的早停信号。
4. **Setting1 反而更高**：5 客户端、每客户端数据更多（58,907 vs 35,760），且同源条件已被合并，
   协同难度低于 14 客户端的细粒度异构划分。两者口径不同，不合并比较。

## FedCoSP 门槛与真实 MOMENT 验证（2026-10-26）

### 真实权重下的方法链路验证（组件级）

本地没有安装 `momentfm`，所以方法自检一直用注入的假骨干；本次在 A6000 上用**真实
`MOMENT-1-base` 权重**把每个组件单独过了一遍：

| 检查 | 结果 |
| --- | --- |
| `MomentEmbedder` 构造 | 成功，`embedding_dim=768`，全部参数冻结 |
| 真实骨干的 buffer | **只有 1 个**：`patch_embedding.position_embedding.pe`（`1×5000×768`）——正是必须排除的冻结浮点 buffer |
| 状态划分 | shared 4 键 / **197,384 字节**，Client1（K=4）与 Client9（K=5）完全相同 |
| 私有侧 | 112,400 vs 112,788 字节（差在 fine head 的 4 vs 5 输出），确认随 $K_i$ 变且不进共享状态 |
| 前向 | coarse `[B,2]`、fine `[B,4]` / `[B,5]` |
| 真实数据联合损失 | 1.7310（fine 1.3919 / coarse 0.6709 / hierarchy 0.0366 / match 0.0 / residual 0.0） |
| 反传 | 梯度只在 `fine_head` 与 `shared_projection`，骨干无梯度 |
| 上行统计量 | 4 个键、形状与 $K_i$ 无关、无 `grad_fn` |
| 跨 $K_i$ 聚合 | 两个客户端的共享状态可 `fedavg` |

### 服务器门槛（spec §9.6，**门槛数据，不是实验结果**）

配置 `configs/fedcosp/fedcosp_gate_setting1.json`（完整 Setting1、5 客户端、`rounds=1`、
`local_epochs=1`，超参为明确标注的占位值）：

- 退出码 0，耗时 **295.9 s**，`outputs/fedcosp_gate_setting1/` 五个产物齐全；
- 共享参数 49,346 个（`shared_projection` 64×768+64 与 `coarse_head` 2×64+2）、私有参数 28,100 个；
- 第 0 轮：训练样本 58,907、`train_loss` 1.5041、VAL fine 客户端宏平均 0.5071
  （各客户端 0.5621 / 0.5726 / 0.3112 / 0.7420 / 0.3476）；
- checkpoint 结构正确：顶层含 `shared_state`（4 键）、`private_states`（5 个客户端，
  fine head 形状 `(4,96)` ×2 与 `(5,96)` ×3）、`prototypes`（正常 `64`、故障 `3×64`）、`partition`；
- 旁证：`--set` 现在支持任意深度的点号路径（如 `fedcosp.loss_weights.match=0.2`）。

**观察：第 0 轮原型库最大两两余弦 = 0.9996（接近坍塌）。** 原因是 `shared_projection` 尚未训练，
各 fine 类的 `z_s` 均值几乎同向，$\tau_p=0.5$ 下软分配近似均匀，于是每个 slot 得到几乎相同的加权
均值。这不是代码错误，但说明 **M2 的"多原型"在训练早期会退化成单中心**，需在正式实验中逐轮监控
`max_pairwise_cosine`（轮次日志已打印），并通过 $\tau_p$ 选择或 warm-up 让 slot 分开；否则
"单 fault prototype" 的消融会与 M>1 无法区分。

## FedCoSP 超参数方案（2026-10-26，待确认）

新增 `FEDCOSP_HYPERPARAMETER_PLAN.md` 与 `configs/fedcosp/rotatebearing_fedcosp_setting2_proposed.json`
（提案态，正式配置里的 TBD 暂不改动）。要点：

- 建议值：$D_s{=}128$、$D_p{=}128$、$M{=}4$、$\tau_p{=}0.1$、$\lambda$ = {fine 1.0, coarse 0.5,
  match 0.1, residual 0.05, hierarchy 0.1, topology 0}、$\rho{=}1.0$ 起步后按 $\|z_p\|$ 的 P90 校准、
  rounds/local_epochs = 100/1、`stop_metric=client_macro_roc_auc`、patience 15/min_rounds 20、
  种子冻结 {3407, 2025, 7777}。
- **坍塌机理探针（推翻了一个直觉）**：模拟"未训练共享投影"下三类均值两两余弦 0.997–0.999 时，
  $\tau_p=0.5$ 得到三 slot 各 ~1/3（更新后两两余弦 1.000000）；$\tau_p=0.1$ 全压到一个 slot；
  $\tau_p=0.02$ 让另两个 slot 变空。**降低 $\tau_p$ 不能制造多样性**，而且固定正交锚点时的
  $\\mathcal L_{match}$ 也拉不开（三类都判给同一最近锚点）。结论：**原型库是表征的统计量，
  多原型只有在 $L_{fine}+L_{coarse}$ 已把故障类型分开之后才有意义**，由此提出两条预先声明的规则
  （`prototype_warmup_rounds=10`、`prototype_update_guard`），并新增 `slot_share` /
  `assignment_entropy` 诊断作为消融可比性的前提。
- 消融设计：损失权重的"关闭点"就是 spec §7.1 的消融行（$\lambda_p{=}0$ 即去 M2、$\lambda_h{=}0$
  即去层级、$\lambda_r{=}0$ 即去残差），所以**搜索与消融是同一批实验**。
- 预算：筛选 50 轮 × ~22 配置 + 确认 100 轮 × 3 seed + 消融，约 **85 GPU 小时**（4 卡约 22 h）。

## S 阶段筛选启动（2026-10-26）

正式配置定稿（`configs/fedcosp/rotatebearing_fedcosp_setting2.json` 全部 TBD 已填），
`scripts/fedcosp/00_sweep_setting2.sh` 按批启动，每批 4 个 run 各占一张 A6000，
全量 Setting2、50 轮、`patience=0`（等预算）、seed 3407。**S 阶段产物不是结果**，只用于按 VAL 选参。

| 批次 | 内容 | 目的 |
| --- | --- | --- |
| 1 | base、f0b_none（全部权重 0）、no_match（$\lambda_p{=}0$）、no_residual（$\lambda_r{=}0$） | 建立参考点 + 三个"关掉一项"的消融信号 |
| 2 | $M{=}2$、$M{=}6$、$\tau_p{=}0.05$、$\tau_p{=}0.2$ | M2 的原型数与温度 |
| 3 | $\lambda_c{=}1.0$、$\lambda_p{=}0.5$、$\lambda_h{=}0.5$、$\lambda_r{=}0.2$ | 权重上调方向 |
| 4 | $D_s{=}256$、no_hierarchy、no_topology、warmup=0 | 维度 + M3 的两个子项 + warm-up 规则本身 |

2026-10-26 14:44 启动第 1 批（4 个进程、4 张卡各 1.46 GB）。

## S 阶段筛选结果（2026-10-27）

16 个 run 全部完成（4 批自动接续，01:34 结束，合计 42.9 GPU·小时；单 run 约 2.7 h）。
完整整理见 `SWEEP_RESULTS_20261026.md`。**这些不是论文结果**（50 轮截断、单 seed）。

主表（VAL fine client_macro_f1 排序，TEST 为参考）：

| run | best_VAL | TEST_F1 | 备注 |
| --- | ---: | ---: | --- |
| `f0b_none` | **0.8428** | **0.8350** | 全部 $\lambda{=}0$，最高 |
| `res02` | 0.8349 | 0.8284 | |
| `shared256` | 0.8345 | 0.8329 | |
| `no_match` | 0.8345 | 0.8285 | 去 M2 |
| `base` | 0.8344 | 0.8262 | 完整方法 |
| … | … | … | 13 个 run 在 0.8296–0.8340 |
| `no_residual` | 0.8235 | 0.8220 | 去残差预算，最低 |

四项结论：

1. **相对 F0a 增益巨大但混淆于容量**：`f0b_none` 0.8350 vs F0a 0.7302（+0.105），但 F0b 相对 F0a
   同时多了共享投影与**私有 adapter 的容量**，因此必须补 **F0a′ 对照**（私有 adapter + 私有头、
   无共享投影、不聚合）才能把"共享"的贡献分离出来。
2. **方法各损失项在 fine 上没有正贡献**：`base` 比 `f0b_none` 低 0.0088；逐项关掉都不低于 base
   （$\lambda_p$、$\lambda_h$、$\lambda_{topo}$ 均在噪声内），只有去掉 $\lambda_r$ 明显变差
   （0.8220，且 AUC 掉 0.003）→ **残差预算是唯一显示出作用的规则项**。
3. **M2 架构性失效**：`z^s` 中各 fine 类均值两两余弦 **0.9956**（$z^p$ 为 0.8816、$[z^s,z^p]$ 为
   0.9232），而 slot 统计量只从 $z^s$ 计算 → 更新必然坍塌 → 坍塌守卫在 39 次中拒绝 36 次，
   $M{=}4$ 与 $M{=}1$ 无差别。**"共享空间能区分不同故障语义"这个前提在设计上不成立**，
   spec §4 M2 需要重新设计（三条候选见结果文档 §3）。
4. **coarse 辅助任务确实学到**：`base` 的 coarse macro-F1 0.7974 / AUC 0.8957，
   而 $\lambda_c{=}0$ 的 `f0b_none` 是 0.5037 / 0.6299（coarse head 从未训练）。父语义监督
   让共享分支按设计工作，代价是 fine −0.009——这是真实的共享–私有权衡。

另：所有 run 的第 49 轮仍是最好轮次（50 轮上限），全部仍在上升，C 阶段必须用 100 轮。
逐客户端看，方法项主要在 PU（Client10 +0.077、Client9 +0.022）与 SEU-G（Client13 +0.036）
上受益，在 Client7（−0.039）、Client4（−0.017）上受损。

## C 阶段确认启动（2026-10-27）

`scripts/fedcosp/01_confirm_setting2.sh` 于 09:47 启动三个 100 轮 run（架构完全相同，只差聚合与辅助损失）：

| run | 聚合 | 辅助损失 | 回答的问题 |
| --- | --- | --- | --- |
| `f0a_prime` | `local_only` | 全 0 | 同架构不聚合 = 容量参照 |
| `f0b_fed` | `fedavg` | 全 0 | 只共享投影（FedRep 风格） |
| `base_fed` | `fedavg` | 完整 FedCoSP | 方法模块效应 |

与已有的 F0a（单线性头、本地训练、100 轮，TEST 0.7302）构成四段归因链：
F0a →(容量)→ f0a_prime →(共享)→ f0b_fed →(方法模块)→ base_fed。
`f0a_prime`/`f0b_fed` 设 `topology_anchor=none` 以跳过无意义的 3 epoch warm-up（λ_topo=0 时锚点不进损失）。
预计 100 轮 × 14 客户端约 5 h，14:30 前后结束。

## S 阶段结果与 C 阶段代码诊断复核（2026-10-27）

本节复核 `SWEEP_RESULTS_20261026.md`、16 个 `outputs/sweep/*/summary.json`、服务器上的逐轮 `rounds.json`，并只读检查 C 阶段正在运行的三个确认任务。审查时仓库为 `763e3db`，未修改训练代码或运行中的任务。以下结论覆盖并更正上文“S 阶段筛选结果”的部分旧解释。

| Setting2、seed 3407、50 轮 | best VAL fine F1 | 探索性 TEST fine F1 | 相对 base TEST |
| --- | ---: | ---: | ---: |
| `f0b_none`（同架构、辅助权重全关） | 0.8428 | 0.8350 | +0.0088 |
| `base`（当前完整方法） | 0.8344 | 0.8262 | 0 |
| `no_match` | 0.8345 | 0.8285 | +0.0022 |
| `no_topology` | 0.8328 | 0.8298 | +0.0036 |
| `no_residual` | 0.8235 | 0.8220 | −0.0042 |

- **P1，C 阶段 `f0a_prime` 的 checkpoint 恢复错误**：`federated/server_fedcosp.py` 的 `local_only` 路径每客户端自行训练共享投影，但 `best["shared"]` 仍取从未更新的 `global_shared`；`_restore_best()` 又将这份初始状态广播给所有客户端。最小桩复现：客户端共享参数训练后的偏移范数 **2.0**，最佳快照和恢复后均为 **0.0**。该 run 的训练期 VAL 曲线可用于观察，最终 TEST 和 checkpoint **不得用于 F0a → F0a′ → F0b 的容量/共享归因**。修复须保存、恢复每客户端自己的共享与私有状态，并对选中轮次做参数级回归；与原始 F0a 比较时还需交代 local-only 的逐客户端选优口径。`f0b_fed` 和 `base_fed` 使用聚合路径，不受此特定错误影响。
- **当前 M2 原型读出未建立稳定多模态结构**：`base` warm-up 后 40 次候选更新中，按 `outputs/sweep/base/run.log` 逐轮重数有 **39 次**被 `collapse_guard` 拒绝；唯一接受的第 11 轮更新使最大原型余弦到 **0.9989**，随后几乎不再变化。原报告“36/39 次”有误。`rounds.json` 显示 match loss 在第 20/30/49 轮分别约 0.236/0.230/0.207，说明该项确有计算与反传机会，失效点主要是候选原型几何和守卫的反馈循环；$M=2/4/6$ 与温度筛选均未带来明确 fine 增益，本轮没有 $M=1$ 实跑对照。
- **共享表征并非只有 coarse 信息**：`models/moment_fedcosp.py` 的 fine head 直接消费 $z^s$，私有 adapter 也消费它；最小反传探针中仅 fine CE 就使共享投影梯度范数约 **0.097**。用 `base/best.pt` 的 TRAIN 表征拟合标准化线性探针并在 VAL 上评估，Client7/9/10/13 仅用 $z^s$ 的 fine macro-F1 为 **0.9407 / 0.6836 / 0.7164 / 0.8126**。这不是论文基线，但足以否定“$z^s$ 没有 fine 信息”；当前以**未中心化类均值余弦方向**做 slot 软分配，无法有效读出这些差异。
- **coarse 对照口径需更正**：`f0b_none` 的独立 coarse head 完全未训练，0.5037 不能证明 `base` 的父语义协作有增益。由同一 TEST fine 混淆矩阵把故障类合并得到 binary macro-F1：`f0b_none` **0.9616**，`base` **0.9582**；`base` 的独立共享 coarse head 为 **0.7974**。PU Client9/10 的共享 coarse F1 均为 **0.4423**，fine 决策投影则为 **0.7721 / 0.7371**；SEU gear Client13 分别为 **0.4837 / 0.9799**。这说明当前共享 head 的跨源诊断与本地 fine 决策有明显差距；仍需在 VAL 上区分校准、域偏移和表示路径问题。
- **逐客户端收益方向写反**：本轮 `f0b_none − base` 在 PU Client9/10 分别为 **+0.0221 / +0.0769**，SEU gear Client13 为 **+0.0358**；完整方法在 CWRU Client7 为 **+0.0392**。VAL 第 49 轮的 PU 差值方向一致。先前“方法项主要让 PU/SEU gear 受益”的句子已在筛选报告更正。
- **方法规格与当前实现的边界**：spec §4 M2 写本地 fine 类原型为共享原型软组合加私有残差；当前模型将 $[z^s,z^p]$ **拼接**输入 fine head，损失分别对 $q^s$ 做方向匹配、对 $z^p$ 做范数预算，没有显式约束“fine 类原型 = 共享组合 + 私有残差”。论文不得把该等式写成已由当前代码严格实现的约束；先测试保留固定形状共享 slot 上行协议的改法（如客户端内中心化 Fault 类均值、共享侧本地 fine 判别约束）。
- **筛选流程与证据限制**：16 个 S run 均在第 49 轮达到最佳，单 seed、50 轮；S 阶段查看过所有 TEST，后续超参只能由 VAL 选，S 的 TEST 数字仅用于本次机理诊断。当前只实现冻结 MOMENT 的 F1，内部 LoRA/高层微调 F2 尚未测试，因此不能据此否定 FedCoSP 整体。C 阶段 100 轮 `f0b_fed`/`base_fed` 尚未完成。`scripts/fedcosp/00_sweep_setting2.sh` 的批次汇总曾因访问不存在的 `best.metric` 报 `KeyError`，训练产物仍完整；脚本汇总字段应改用实际保存的 `best.val_client_macro_f1`。

后续门槛：先修复并重跑 `f0a_prime`，保留 `f0b_fed`/`base_fed` 的等预算确认；在 TRAIN/VAL 上测试 Fault 类均值中心化与 slot 占用，再决定 M2 的具体修订。主结论需多种子与正确 checkpoint 支撑。

## 对 2026-10-27 复核的回应与修复（2026-10-27）

复核全文见上一节。逐条回应：

| 复核条目 | 我的判断 | 处理 |
| --- | --- | --- |
| **P1** `local_only` 的 checkpoint 恢复错误 | **成立，已确认**。`FedCoSPServer` 在 `local_only` 下 `global_shared` 从不更新，`best["shared"]` 恒为 `None`，`_restore_best()` 因此只恢复私有侧——最终模型是"私有状态来自最佳轮、共享状态来自最后一轮"的混合体 | **已修复**（见下），`f0a_prime` 已停止并将在修复后重跑 |
| 守卫次数应为 39/40（原写 36/39） | 成立，我按 `run.log` 逐轮重数的正则漏计 | 已在 `SWEEP_RESULTS_20261026.md` 更正 |
| **"$z^s$ 只看得到 coarse 信息"的结论错误** | **成立，我的推断错了**。线性探针（仅 $z^s$）在 Client7 达 0.9407，说明共享空间含 fine 信息；问题出在**未中心化类均值的余弦读出**丢失了幅度信息，不是空间不可分 | 已更正结论表述；下一步按复核建议试"客户端内中心化的 Fault 类均值" |
| coarse 对照口径 | 成立。用 fine 混淆矩阵合并得到的 binary macro-F1（`base` 0.9582 / `f0b` 0.9616）才是可比口径，独立 coarse head（0.7974、PU 上 0.4423）说明跨源协作尚未成立 | 已更正 §2.4 |
| 逐客户端收益方向写反 | 成立，是我读表方向错了：`f0b − base` 为正表示 **F0b 更好**，方法在 PU/SEU-G 上受损 | 已更正 §2.5 |
| spec §4 M2 的"fine 原型 = 共享组合 + 私有残差"并未被代码实现 | 成立。代码用 $[z^s,z^p]$ 拼接，损失分别做方向匹配与范数预算 | 论文表述须同步；spec 待改 |
| 基础路径 F0a 是否受 P1 影响 | **不受影响（我独立核对）**。`federated/server.py` 对 `local_only` 有 `client_best` 逐客户端最佳轮次记录与恢复（L67/L136/L142），F0a 的 0.7302 仍有效 | 归因链的起点不变 |

### 修复内容（`federated/server_fedcosp.py`）

1. 新增 `self.client_best`：`local_only` 每轮按**逐客户端**的 `selection_metric` 记录 `{round, metric, shared, private}`，与基础路径同口径（这样 F0a 与 F0a′ 的最佳轮次选择方式一致，才可比）。
2. `_restore_best()`：`local_only` 分支改为**逐客户端**恢复共享 + 私有状态；没有最佳记录时**直接报错**，不再静默退回最后一轮。
3. `save_checkpoint()`：`local_only` 保存 `shared_states`（逐客户端）与 `client_best_rounds`，`shared_state` 置 `None`（不存在唯一共享状态）。
4. `fit()`：`local_only` 的最终日志改为报告各客户端最佳轮次的分布，不再谎称"用第 N 轮"。

### 新增回归测试（`tests/verify_fedcosp.py`，217 → 221 项）

- `local_only`：更差的轮次不会覆盖最佳快照；
- `local_only`：恢复的是**逐客户端最佳那一轮**的共享状态（旧实现在此断言必失败）；
- `local_only`：checkpoint 保存逐客户端 `shared_states`、`shared_state` 为空；
- `local_only`：没有最佳记录时恢复必须抛 `RuntimeError`。

阶段一/二/三回归全 PASS。

### 下一步（按复核建议的顺序）

1. **重跑 `f0a_prime`**（修复后，100 轮），与 `f0b_fed`/`base_fed` 同预算比较；三者的最佳轮次口径现已一致。
2. **只读诊断**：在现有 `base/best.pt` 上计算"客户端内中心化的 Fault 类均值"方向与 slot 占用，看多原型能否读出稳定结构——这一步不改代码、不占 GPU 训练时间。
3. 若第 2 步成立，再实现"中心化 slot 统计 + 共享侧 fine 判别约束"的 M2 修订版，保持固定形状上行契约不变。

## 记录规则- 迁移记录必须给出来源提交、来源相对路径、目标相对路径和文件校验值。
- 数据读取记录必须说明使用的 setting、客户端数、标签映射版本和只读确认。
- 联邦训练记录必须给出配置文件、完整数据范围、模型、随机种子和 checkpoint 位置。
- 代码自检仅记录为工程检查，不能写入实验结果或比较表。

## P0.5 实数据两级中心化诊断（2026-11-23，A6000）

**目的**：零训练验证 `docs/FEDCOSP_V2_PLAN_20261123.md` §4.2 的"两级中心化"读出修正在真实数据上是否成立。
背景是 v1 的 M2 坍塌（`z^s` fine 类均值两两余弦 0.9956、坍塌守卫 39/40 拒绝更新）。

**做法**：新增 `scripts/analysis/diagnose_two_stage_readout.py`（只做前向，不改任何训练代码、不改配置），
在 A6000 上对 `outputs/confirm/base_fed/best.pt`（第 99 轮）做一次 TRAIN 遍历求类均值，比较
raw / stage1（减正常类均值）/ stage2（再减通用故障轴）三种读出，并用**与 v1 完全相同的统计更新规则**
（`M=4`）模拟原型库。GPU 只用 cuda:0（当时空闲），全程约 3 分钟/次。

**产物**（`outputs/p0_5_two_stage/`，JSON+log 已拉回本地并入库）：
- `base_fed_r10/`：`M=4`、10 轮（主结果），JSON SHA-256 `329665f4da437482…`（服务器与本地一致）；
- `f0b_fed_r5/`：无 coarse 监督的对照，JSON SHA-256 `08fd7c08b3fefc39…`（一致）；
- 3 轮版本在主目录。

**结果**：
1. **外部校验**：raw 全部 fine 类均值两两余弦 **0.9955**，与历史记录 0.9956 一致 → 装载正确。
2. **逐客户端几何（14 客户端平均 max）**：raw 0.9955 → stage1 **0.9883**（几乎无改善）→
   stage2 **0.2901**；有效秩从 raw 的 1.3–2.3 升到 stage2 的 1.76–2.95（上限 $K-1$ = 2/3）。
3. **同一统计规则下的字典（M=4，10 轮）**：raw 退化为 **2 个有效 slot**、一个占 63%（有效秩 1.80）；
   stage1 仍 2 个；**stage2 四个 slot 全部存活、占用 [0.42, 0.23, 0.19, 0.16]、有效秩 2.95**。
   → v1 "M=4 与 M=1 无差别"在真实数据上有直接几何解释。
4. **对照 f0b_fed（无 coarse 监督）**：stage1 已足够（字典 max_cos −0.0188、有效秩 2.00），
   说明 coarse 目标在放大通用故障轴，两级读数是配套设计。

**结论**：
- §4.2 的读出修正在真实数据上成立 → 可以进入 v2 接线与 P0/P1；**"只做客户端内中心化"不够**，必须两级。
- **修正一条先前建议**：合成探针（故障方向等角）得出"服务器侧主动分离无空间"，但实数据字典残余
  max_cos ≈ 0.54（真实故障方向非等角），所以 `learned` 变体必须在 P2 实测，不能砍掉。

**边界**：只测几何与字典行为，不含训练/F1 结论；checkpoint 是 v1 的冻结 MOMENT 骨干。

**同步记录**：代码走 Git（master `3227e25` → 后续提交）；结果文件按既定流程先 scp 回本地再提交；
A6000 上 `outputs/confirm/` 的未跟踪副本在 pull 前移到 `/home/fwl/pull_backup/`，`best.pt`/`rounds.json`
已按 SHA-256 校验后放回（`850a0a5d…`）。

## v2 管线 + 均衡派生数据 + 首轮全套对照（2026-11-23，A6000）

**数据**：按"先理想情况"构造 `01Balanced/Setting2`（symmetric 口径：类内均衡 + 客户端间总量均衡）。
每客户端 TRAIN 1100 / VAL 300 / TEST 140；TRAIN 总量 15,400。产物含 `balance_report.txt` 与
`balance_manifest.json`（逐客户端逐类计数、caps、seed、SHA-256）。源 `00Base` 未改动。
脚本 `scripts/data/build_balanced_setting.py`，服务器上约 146 MB。

**代码**：`v2/` 接成可跑流程（`model.py` / `pipeline.py` / `configs/v2/balanced_setting2.json` /
`scripts/v2/run_suite_balanced.sh`）。三模式共用同一条选模规则（全体客户端共用 VAL best round，
修掉 v1 local_only 逐客户端各选各轮次的不可比）。CLI 增加 `--no-pem` / `--detach-fine` /
`--no-bn-share` / `--learning-rate`。4 个 run 全套约 11.5 分钟（单卡 A6000）。

**首轮结果**（均衡数据，seed 3407，100 轮上限；完整表见 `outputs/v2/suite_table.md`）：

| run | TEST fine | worst | 备注 |
|---|---:|---:|---|
| local_only | **0.9599** | 0.8683 | 不聚合 |
| shared_only | 0.6679 | 0.0667 | 聚合主干+投影 |
| coarse_only（full --no-pem） | 0.5449 | 0.0667 | +coarse 损失 |
| full | 0.6159 | 0.0667 | +原型项 |
| shared_lr2e4 | 0.6258 | 0.0667 | 降 lr 无效 |
| full_detach | 0.5087 | 0.1592 | fine 梯度不回流共享，无效 |
| coarse_fedbn | 0.9083 | 0.5374 | BN 统计不聚合 |
| shared_fedbn | **0.9169** | 0.5169 | BN 统计不聚合 |
| full_fedbn | 0.8826 | 0.4560 | BN 统计不聚合 |

**关键发现**：
1. **BN running 统计量被 FedAvg 聚合是共享模式崩掉的主因**：shared 0.6679 → 0.9169（+0.249），
   worst client 0.0667 → 0.5169。逐客户端看，崩的是 5 类的 PU/SEU（0.07–0.53），4 类的 CWRU 基本没事——
   8 个 CWRU 客户端的 BN 统计把 5 类来源的输入归一化搞坏了。
2. FedBN 之后共享的代价只剩 −0.043（0.9599 vs 0.9169）；coarse 损失接近中性（−0.009）。
3. **原型项仍是负的**：full_fedbn 0.8826（−0.026 vs coarse_fedbn）。但 bank 诊断健康
   （max_cos 由 +0.41 降到 −0.36、eff_rank≈2.06、slot_share 0.35）——说明 PEM 完成了几何目标，
   代价是 fine 精度，下一步应调 λ 而不是加模块。
4. `--detach-fine` 与降 lr 都无效，已排除。

**下一步**：以 FedBN 为默认，扫 PEM 权重（align/sep/balance）与 $M$；SEU 仍是最弱组（0.46–0.7）；
之后补种子与不均衡迁移。**边界**：单种子、TEST 每类只 28–35 条，数字会抖。

## v2 第二轮：评测口径改为 TRAIN 均衡 + VAL/TEST 自然（2026-11-23，A6000）

**动机**：全均衡口径下 TEST 只有 1,960（每客户端 140、每类 28–35），单种子噪声大；
且 28–35 条/类是"被 CWRU Client1 的正常类只有 38 条测试窗"卡住的上限。改用
`01BalancedTrain`：**TRAIN 仍类内+客户端均衡**（15,400，每客户端 1,100），**VAL/TEST 用全量自然分布**
（10,063 / 4,881）。理由：评测用 macro-F1，按类等权，自然测试集的不平衡不偏向多数类，只增大样本、
降方差。数据由 `scripts/data/build_balanced_setting.py --splits train` 生成（204 MB），源未改动。

**FedBN 定位**：把 BN running 统计量留在客户端（Li et al., ICLR 2021）**是已有工作，不是贡献**。
在本项目里它是协议前提 + 基线行（`FedBN only`），并需 on/off 消融；方法描述必须写成
"共享权重 + 本地归一化的主干"。首轮证据：不做 FedBN 时 shared_only 0.6679、worst client 0.0667
（= 5 类下"全判一类"的 macro-F1，说明少数来源彻底退化），做 FedBN 后 0.9169。

**结果**（seed 3407，FedBN 默认，配置 `configs/v2/balancedtrain_setting2.json`）：

| run | best round | TEST fine | worst client | TEST coarse |
|---|---:|---:|---:|---:|
| local_only | 56 | **0.9657** | 0.8665 | 0.4203 |
| shared_only | 64 | 0.9050 | 0.4434 | 0.4075 |
| coarse_only（full --no-pem） | 99 | 0.9104 | 0.5426 | 0.8294 |
| full | 83 | 0.9004 | 0.5500 | 0.8371 |

两个评测口径下排序一致（local > coarse ≥ shared > full），数字移动 0.006–0.018：
共享代价约 −0.061；coarse 近似中性（+0.005）；原型项 −0.010（噪声内）。
`coarse_only` 的 best round = 99（撞 100 轮上限）→ 基线未收敛，第二轮迭代给到 200 轮。
剩余弱点集中在 SEU：Client13/14（SEU gear）在 full 下 0.55/0.56；Client11 被 coarse+PEM 提到 0.849。
8 个 CWRU 客户端在共享模式下仍接近 1.0（同源 + 占 8/14，主导聚合）。

**正在跑（后台）**：`scripts/v2/run_sweep_pem.sh` → coarse 200 轮、原型权重减半、$M=3$ 三个 run。

**产物**：`outputs/v2/suite_table_trainba.md`、`outputs/v2/suite_trainba_metrics.json`。

## v2 第五轮：模型异构 + 只共享原型，首次正向（2026-11-23，A6000，100 轮）

**背景**：在同构主干 + 全类标注的设定里，共享主干已到 0.9500（200 轮）/0.9050（100 轮），
原型模块（coarse/align/lowlam/M=3/独立原型头/FedProx）在该设定里全部为负；最差客户端从 0.80
掉到 0.50–0.62。判断是"该设定里原型没有任务"，于是转到原型唯一不可替代的设定：**客户端模型异构、
参数无法平均，只能传原型**。

**新能力**：`--mode proto_only`（不聚合任何权重、只共享原型库）、`--hetero`（每客户端不同骨干：
width 16/24/32 × kernel 16/32/48，输出统一 128）、`--group-prototypes`（按标签共享组分库）、
`--random-prototypes` / `--local-prototypes`（两个关键对照）。同时修复代码审查 6 项
（空槽恢复、多槽重复合、覆盖项梯度、原型库维度、best.pt 落盘、config_effective 完整），
见 `tests/test_v2_fixes.py`。

**结果（100 轮，seed 3407，TRAIN 均衡 + VAL/TEST 自然，FedBN）**：

| run | 共享方式 | TEST fine | worst |
|---|---|---:|---:|
| hetero_local | 不共享 | 0.8722 | 0.4614 |
| **hetero_proto** | **只共享原型（全局库）** | **0.9229** | 0.4695 |
| hetero_proto_group | 只共享原型（按标签组分库） | 0.8922 | 0.3603 |
| hom_proto | 同构骨干、只共享原型 | 0.9599 | 0.8526 |

同构基线（100 轮）：local_only 0.9657 / shared_only 0.9050 / coarse 0.9104 / full 0.9004。

**判读**：
1. 模型异构下原型带来 **+0.051**（0.8722→0.9229），增益集中在少数来源：Client9 0.786→0.904、
   Client10 0.790→0.917、Client11 0.663→0.916、Client14 0.814→0.942；CWRU 8 个客户端本就
   0.94–1.00，几乎不变。
2. 按标签组分库反而更差（0.8922）：每组仅 2 个客户端（CWRU 除外）统计太弱，且有 K_f=4 组
   反复 `emptied=[1]`（K_f−1=3 的可辨识性上限）。跨来源原型共享本身是有效的，分组不必要。
3. 同构骨干下原型几乎无用（hom_proto 0.9599 vs local 0.9657）：参数能传时原型只是锦上添花。
4. 机制诊断健康：全局库 filled=4、max_cos≈-0.05~-0.18、eff_rank≈3.35–3.40、slot_share≈0.30。

**正在跑（对照组，8 个 run）**：`hetero_proto_random`（原型冻结在初始正交锚点）、
`hetero_proto_local`（每客户端各自一套原型、不共享）、以及 seed 2025/7777 的重复。
目的：排除"增益只是任意固定锚的正则"与"增益与共享无关"两种解释。

**产物**：`outputs/v2/protoonly_table.md`、`outputs/v2/protoonly_metrics.json`；
代码提交 `409c156` → `3672e77`。

