# 最终数据集协议（2026-11-26）：Setting1 / Setting2

> 已按统一协议重建：**10 kHz、窗口 1024、stride 0.5、时间序 60/20/20、TRAIN 注入 SNR10、TRAIN 拟合 scaler**。
> CWRU 的 OuterRace 类已按中位数削减；SEU 原数据每条记录 204.8 s（不裁会到 1.2 万窗/客户端），按 `--sub_ratio 0.2` 裁到与其它源可比。
> 旧 `00Base/Setting1`、`Setting2` 已被本次结果替换。

## Setting1：14 客户端，4 套 taxonomy

| 客户端 | 数据集 | 工况 | K | TRAIN | VAL | TEST | TRAIN 每类 |
|---|---|---|---:|---:|---:|---:|---|
| Client1 | CWRU DE | HP0 | 4 | 1,641 | 534 | 534 | 237 / 468 / 468 / 468 |
| Client2 | CWRU DE | HP1 | 4 | 1,878 | 612 | 612 | 470 / 469 / 469 / 470 |
| Client3 | CWRU DE | HP2 | 4 | 1,881 | 612 | 612 | 471 / 470 / 469 / 471 |
| Client4 | CWRU DE | HP3 | 4 | 1,885 | 615 | 615 | 472 / 470 / 471 / 472 |
| Client5 | SEU 轴承 | 20_0 | 5 | 2,395 | 795 | 795 | 479 × 5 |
| Client6 | SEU 轴承 | 30_2 | 5 | 2,395 | 795 | 795 | 479 × 5 |
| Client7 | SDUST 轴承 | 1000 rpm | 10 | 4,790 | 1,590 | 1,590 | 479 × 10 |
| Client8 | SDUST 轴承 | 1500 rpm | 10 | 4,790 | 1,590 | 1,590 | 479 × 10 |
| Client9 | SDUST 轴承 | 2000 rpm | 10 | 4,790 | 1,590 | 1,590 | 479 × 10 |
| Client10 | HUST | 60 Hz | 9 | 1,071 | 351 | 351 | 119 × 9 |
| Client11 | HUST | 65 Hz | 9 | 1,071 | 351 | 351 | 119 × 9 |
| Client12 | HUST | 70 Hz | 9 | 1,071 | 351 | 351 | 119 × 9 |
| Client13 | HUST | 75 Hz | 9 | 1,071 | 351 | 351 | 119 × 9 |
| Client14 | HUST | 80 Hz | 9 | 1,071 | 351 | 351 | 119 × 9 |
| **合计** | — | — | 4/5/10/9 | **31,800** | **10,488** | **10,488** | — |

类名：
- CWRU：Normal / Ball / InnerRace / OuterRace
- SEU：Health / Ball / Inner / Outer / Comb
- SDUST：Normal / Inner0.2 / Inner0.4 / Inner0.6 / Outer0.2 / Outer0.4 / Outer0.6 / Ball0.2 / Ball0.4 / Ball0.6
- HUST：Normal / MediumInner / MediumOuter / MediumBall / MediumCombo / SevereInner / SevereOuter / SevereBall / SevereCombo

来源权重（来源等权、组内客户端等权时）：CWRU 每客户端 6.25%、SEU 12.5%、SDUST 8.33%、HUST 5%。

## Setting2：HUST 9 类 5 客户端

| 客户端 | 工况 | K | TRAIN | VAL | TEST | 每类 |
|---|---|---:|---:|---:|---:|---|
| Client1–5 | 60/65/70/75/80 Hz | 9 | 1,071 | 351 | 351 | 119 |
| **合计** | — | 9 | **5,355** | **1,755** | **1,755** | — |

## 处理说明

1. **CWRU 类别削减**：按"本 split 各类计数的中位数"削减过大的 OuterRace（如 HP0 从 823 → 468；VAL/TEST 同步削减）。Normal 在 HP0 仍为 237（本来就是最少类，未扩张）。
2. **SEU**：原始 CSV 每条记录 1M 点 @5120 Hz（204.8 s），重采样 10 kHz 后不裁会得到 1.2 万训练窗/客户端；按 `--sub_ratio 0.2` 裁到 2,395（479/类），与 SDUST 每类 479 对齐。
3. **SDUST**：10 类各 1 条记录（载荷 20N、通道 0），全量保留，每类 479。
4. **HUST**：9 类各 1 条记录，每类 119（记录仅 10.24 s，窗口数天然少）。
5. **不做类均衡重采样**；CWRU HP0 的 Normal 偏少属于自然不均衡，训练时用类频加权、评测报 balanced accuracy。

## 产物路径

- `E:\Code\RotateBearing\00Base\Setting1`（14 客户端，333 MB）
- `E:\Code\RotateBearing\00Base\Setting2`（5 客户端，56 MB）
- 各源处理脚本：`CWRU/process.py`（含 `--cap_class median`）、`SEU/process.py`、`SDUST/process.py`、`HUST/process.py`（含 `--nclass 5/9`）
- `utils.py` 的 `split_data` 默认已改为 60/20/20
