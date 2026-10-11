# MOMENT Backbone Decision

## Decision

Use MOMENT as FedCoSP's primary pretrained backbone, starting in embedding mode. Use Transformer as the from-scratch control, not as the main shared encoder. (The Graphformer family — models and graph mechanisms — was removed on 2026-10-11; see `MIGRATION_MANIFEST.json` `removals`.)

The RotateBearing data is directly compatible: every client provides fixed `[batch, 1024, 1]` windows. MOMENT receives these as `[batch, 1, 1024]`. The official API supports a one-channel classification setup and an embedding task. See the [MOMENT repository](https://github.com/moment-timeseries-foundation-model/moment) and the [MOMENT-base model card](https://huggingface.co/AutonLab/MOMENT-1-base).

## Model size and training route

| Role | Model | Backbone training | Purpose |
| --- | --- | --- | --- |
| 工程自检 | `AutonLab/MOMENT-1-small` | frozen | 仅检查安装、模型加载、输入维度和设备；不产生实验结果。 |
| 正式实验 | `AutonLab/MOMENT-1-base` | frozen initially | 在完整 Setting2 上评估预训练表征对 normal/fault 联邦任务的迁移能力。 |
| Later ablation | MOMENT-base + shared LoRA/adapter | only explicitly named adapter parameters | Measure whether federated adaptation improves the frozen representation. |
| Deferred | `MOMENT-1-large` | not in the first study | Avoid a 0.3B-parameter model before the base model demonstrates transfer value. |

The Time-series Pile card reports approximately 37.9M parameters for small, 0.1B for base, and 0.3B for large. It lists public forecasting archives, UCR/UEA, and TSB-UAD among its sources, but does not name CWRU, PU, or SEU. This is not proof that the benchmark data was absent from pretraining. Every run must record the exact model revision and disclose the external pretraining source.

## Intended shared–private design

```mermaid
flowchart LR
    X["Client window<br/>[B, 1024, 1]"] --> PA["Private input adapter"]
    PA --> M["Frozen MOMENT embedding"]
    M --> SA["Shared adapter"]
    SA --> SH["Shared semantic head<br/>normal / fault"]
    M --> PVA["Private representation adapter"]
    PVA --> PH["Private diagnosis head<br/>4 or 5 local classes"]
    SA --> SP["Shared semantic prototypes"]
```

The server aggregates only the `shared_adapter`, `semantic_head`, and any separately enabled LoRA weights. It never receives the local diagnosis head, private adapter, optimizer states, raw features, or raw labels. The first shared–private version keeps MOMENT frozen; unfreezing its last layers must be an explicit ablation because it changes the communication budget and can erase useful pretrained features under non-IID updates.

The shared task uses the approved `normal/fault` map. The private head uses the original client-local 4/5 diagnostic classes. This gives common prototypes a stable semantic target without falsely equating fine-grained failures across CWRU, PU, and SEU.

## Baselines required before FedCoSP

1. Local MOMENT-base frozen embedding plus a linear normal/fault head.
2. MOMENT-base frozen embedding plus FedAvg of the shared normal/fault head.
3. Transformer trained from scratch under the same full-data normal/fault FedAvg protocol.
4. Other migrated classification-compatible models under the same protocol when needed for comparison.

All baselines use the full Setting2 client set and the configured formal training budget. MOMENT-small is reserved for engineering checks only. Only after the formal baselines establish the pretrained transfer effect should the project add a shared adapter, private local head, and prototype objective. The comparison separates gains from pretraining, federation, personalization, and prototypes.

## Implementation boundary

`E:\Code\fedpaad\fedpaad\models\moment_baseline.py` is a useful local reference: it loads `MOMENTPipeline` in embedding mode, converts `[B,L,C]` to `[B,C,L]`, keeps the backbone frozen, and attaches a linear head. FedCoSP implements the equivalent wrapper itself in `models/moment_wrapper.py` and does not import the larger FedPAAD package at runtime.

The active Windows environment currently has neither `momentfm` nor cached MOMENT weights. Installation and model download are deferred until the data loader and baseline skeleton are implemented. Pin the package version and model revision at that time, then download once to a project-controlled cache for reproducible offline runs.

## Recorded state (2026-10-11)

| Item | Value |
| --- | --- |
| Wrapper | `models/moment_wrapper.py`, registered as `MOMENT` through `federated/model_io.py` `MODEL_MODULE_ALIASES` |
| Weights | `/home/fwl/Project/fedcosp/pretrained/MOMENT-1-base` on the A6000, copied from the earlier `fedpaad/models/` download; `pretrained/`, `*.safetensors` and `*.bin` are excluded by `.gitignore`, so no weight file enters the repository |
| Pinned revision | `5e44b0ea26376a176360f87831124e018f876d96` (`refs/main` of the HuggingFace cache for `AutonLab/MOMENT-1-base`) |
| Package | `momentfm` 0.1.4, installed only in the A6000 conda env `qwen35` (Python 3.10.20, torch 2.3.1+cu121, transformers 4.33.3); the project's older `torch` env is Python 3.7.12 and cannot host `momentfm` |
| Aggregation | The backbone stays frozen (`requires_grad=False`), so only the linear head enters the federated state |
| Weight sharing | All clients share **one** frozen backbone instance (the whole child module is frozen, so `copy.deepcopy` is seeded with it and reuses the object); each client keeps its own `head`. The server holds no model instance, only the state dict. This keeps GPU memory at one backbone + N heads instead of N+1 backbones. Sharing is only safe while the backbone stays frozen, in `eval()` mode, and clients run sequentially; unfreezing it would require per-client state again |
