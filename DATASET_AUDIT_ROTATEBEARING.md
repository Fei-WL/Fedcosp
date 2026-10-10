# RotateBearing Dataset Audit

Audit date: 2026-10-10. Source data was read only; no file under `E:\Code\RotateBearing\00Base` was modified.

## Result

The data is ready for the first FedCoSP data-loader and federated-baseline implementation.

- Every checked client has aligned `inputs`, `labels`, and `ids` lengths for TRAIN, VAL, and TEST.
- Every input tensor has shape `[N, 1024, 1]` and contains only finite values.
- Every client is single-channel, resampled to 10 kHz, and uses a 50% window stride.
- Labels are complete within each client. Label `0` always denotes the healthy state; every other label denotes a fault.
- Inputs are `float32` for SEU and `float64` for CWRU/PU. The FedCoSP loader must cast inputs to `float32` and labels to `int64`.

The initial experiment source is `E:\Code\RotateBearing\00Base\Setting2`; `Setting1` is retained as a five-client cross-source stress test.

## Client layout

| Setting | Clients | Definition | TRAIN / VAL / TEST samples |
| --- | ---: | --- | ---: |
| Setting1 | 5 | CWRU-DE-all, CWRU-FE-all, PU-all, SEU-bearing-all, SEU-gear-all | 58,907 / 16,662 / 8,209 |
| Setting2 | 14 | CWRU-DE HP0–HP3, CWRU-FE HP0–HP3, PU N09/N15, SEU bearing 20_0/30_2, SEU gear 20_0/30_2 | 35,760 / 10,063 / 4,881 |

`Setting2` is the default because each operating condition acts as an independent client. It contains controlled heterogeneity within CWRU, PU, and SEU as well as cross-dataset heterogeneity. `Setting1` merges conditions within a source and is useful when testing stronger distribution shifts across the five source/sensor groups.

## Approved label mapping

| Source | Local labels | Shared semantic label |
| --- | --- | --- |
| CWRU | `Normal` | `normal = 0` |
| CWRU | `Ball`, `InnerRace`, `OuterRace` | `fault = 1` |
| PU | `Healthy` | `normal = 0` |
| PU | `ART_IR`, `ART_OR`, `FAT_IR`, `FAT_OR` | `fault = 1` |
| SEU bearing | `Health` | `normal = 0` |
| SEU bearing | `Ball`, `Inner`, `Outer`, `Comb` | `fault = 1` |
| SEU gear | `Health` | `normal = 0` |
| SEU gear | `Chipped`, `Miss`, `Root`, `Surface` | `fault = 1` |

The shared semantic task is therefore a consistent two-class task across all 14 clients. Each client continues to retain its original 4-class or 5-class label for private diagnosis. No claim is made that `Ball`, `ART_IR`, or SEU bearing/gear faults are equivalent fine-grained classes across sources.

The Setting2 shared task has 7,402 normal and 28,358 fault TRAIN windows; the fault rate is 79.3%. Model selection must use client-macro macro-F1 rather than accuracy. Report balanced accuracy, fault F1, support, and ROC-AUC in addition to accuracy.

## Split provenance

The saved ID identifies a raw source record rather than a unique window. Its occurrence in all three splits is expected. CWRU, PU, and SEU preprocessing scripts all perform this sequence for each raw signal:

```text
raw signal → chronological 70% / 20% / 10% split → independent windowing within each segment
```

Because windowing happens after the time split, the 50%-overlapping windows do not cross TRAIN/VAL or VAL/TEST boundaries. This is a temporal generalization protocol over future segments of the same source record. It is not a record-held-out protocol.

The manifest must set `split_mode` to `chronological_within_source_before_windowing`; the audit must allow source-ID overlap only for that declared mode. The stored IDs lack window offsets, and PU IDs were produced by a hash at preprocessing time, so the arrays alone cannot independently reconstruct every raw offset. The preprocessing scripts and the frozen output files are the current provenance evidence.

## Preprocessing that must be preserved initially

Each source fits `StandardScaler` on `TRAIN_inputs.squeeze(-1)` and then applies it to VAL and TEST. In practice, this computes one training statistic per position in the 1024-point window, not one scalar for the entire channel. The first FedCoSP runs keep this policy to remain comparable with the existing processed data.

The `SNR10` suffix also carries source-specific behavior:

- CWRU and PU scripts apply stochastic approximately 10 dB AWGN augmentation to the raw training segment only.
- SEU scripts inject 10 dB AWGN into the test segment only.

This does not leak test data into training, but it is part of the cross-client domain shift. The initial protocol preserves it. A uniform-noise experiment requires rebuilding a new data root from raw recordings; the existing arrays must not be overwritten.

## Remaining audit warnings

1. The generated arrays are valid, but the preprocessing scripts do not store a random seed for the CWRU/PU training-noise realization. Treat the current files as the fixed benchmark artifact and record their hashes before final experiments.
2. Source IDs are provenance IDs, not unique sample IDs. They must never be used as the DataLoader index, a per-window deduplication key, or a prototype slot key.
3. Setting2 is intentionally class-imbalanced after the normal/fault collapse. Do not compensate by resampling validation or test data.
