"""v2 主体模型：只承担"本地诊断载体"的小型 1D CNN。

为什么换成小模型（见 docs/FEDCOSP_V2_PLAN_20261123.md §3）：

1. **容量归因已经清楚**。C 阶段四段归因链里，F0a（冻结 MOMENT + 单线性头，0.7302）→
   F0a′（同架构本地训练，0.8992）的 +0.169 全部来自下游 adapter/fine head 的容量，
   而不是 MOMENT 这个 110M 冻结骨干本身；共享（0.8992→0.8830）和方法项（→0.8714）
   反而是负贡献。继续在 MOMENT 上做机制实验，每轮成本高、变量多、归因难。
2. **机制研究需要可重复快迭代**。Setting2 全量 100 轮在 MOMENT 上约 5 GPU·小时；
   30k 参数的小 CNN 在 CPU 上就能跑完整实验，用于先回答"共享是否为正"。
3. **模型本身不是贡献点**。论文若声称模型创新，就必须与 F2/F3 容量对照；
   我们已经决定不把骨干当贡献，因此骨干越朴素越容易把效果归因给机制。

输入输出契约与 v1 完全一致：``x [B, L, C] -> h [B, D]``。窗口在 Setting2 上是
``[B, 1024, 1]``，因此这里默认按 1D 振动信号设计（首层大核 + 步长，等价 WDCNN 的宽带
感受野），不引入任何时序 transformer 组件。
"""
 
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """conv(k=3) -> BN -> ReLU -> maxpool(2)，与 WDCNN/常见 IFD 基线一致。"""

    def __init__(self, in_channels, out_channels, kernel_size=3, pool=True):
        super(ConvBlock, self).__init__()
        layers = [
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size,
                      padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class SmallCNN1D(nn.Module):
    """WDCNN 风格的小骨干：大核卷积下采样 + 两个 3x3 卷积块 + GAP + 线性投影。

    参数量（width=24, out_dim=128）约 3 万，作为"机制载体"而不是性能上限。
    默认 first_kernel=32 / stride=8 与 WDCNN 的首层一致，对 1024 点窗口给出 128 个
    时间位置；后续两层卷积 + 池化把它压到 32 个位置，再做全局平均池化。
    """

    def __init__(self, in_channels=1, width=24, out_dim=128, dropout=0.0,
                 first_kernel=32, first_stride=8):
        super(SmallCNN1D, self).__init__()
        width = int(width)
        if width <= 0 or out_dim <= 0:
            raise ValueError("width / out_dim 必须为正，收到 %r / %r" % (width, out_dim))
        self.in_channels = int(in_channels)
        self.out_dim = int(out_dim)
        self.features = nn.Sequential(
            nn.Conv1d(self.in_channels, width, kernel_size=int(first_kernel),
                      stride=int(first_stride), padding=int(first_kernel) // 2, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True),
            ConvBlock(width, width * 2, kernel_size=3),
            ConvBlock(width * 2, width * 4, kernel_size=3),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.project = nn.Sequential(
            nn.Dropout(p=float(dropout)),
            nn.Linear(width * 4, self.out_dim),
        )

    def forward(self, x_enc, x_mark_enc=None):
        """``x_enc``: ``[B, L, C]``；``x_mark_enc`` 是 padding mask，定长窗口下不使用。"""
        if x_enc.dim() != 3:
            raise ValueError("输入应为 [B, L, C]，实际 %s" % (tuple(x_enc.shape),))
        x = x_enc.transpose(1, 2).contiguous()          # [B, C, L]
        return self.project(self.features(x))






class ResNetBasicBlock(nn.Module):
    """Pre-activation-free ResNet basic block for 1D signals."""

    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResNetBasicBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.relu(out + identity)
        return out


class ResNet1D(nn.Module):
    """Compact ResNet-18-style 1D encoder.

    Contract: ``[B, L, C] -> [B, out_dim]``.  BatchNorm is used so the
    existing FedBN / group-BN / convert_norm paths continue to work.
    """

    def __init__(self, in_channels=1, width=24, out_dim=128, dropout=0.0,
                 blocks=(2, 2, 2, 2), zero_init_residual=True):
        super(ResNet1D, self).__init__()
        width = int(width)
        if width <= 0 or out_dim <= 0:
            raise ValueError("width / out_dim must be positive")
        self.in_channels = int(in_channels)
        self.out_dim = int(out_dim)
        self.backbone_kwargs = {
            "width": width, "out_dim": self.out_dim, "dropout": float(dropout),
            "blocks": tuple(int(b) for b in blocks),
            "zero_init_residual": bool(zero_init_residual),
        }
        self.stem = nn.Sequential(
            nn.Conv1d(self.in_channels, width, kernel_size=7, stride=2,
                      padding=3, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        channels = [width, width * 2, width * 4, width * 8]
        layers = []
        in_ch = width
        for stage, (out_ch, n_blocks) in enumerate(zip(channels, blocks)):
            stride = 1 if stage == 0 else 2
            for block_idx in range(int(n_blocks)):
                downsample = None
                block_stride = stride if block_idx == 0 else 1
                if block_stride != 1 or in_ch != out_ch:
                    downsample = nn.Sequential(
                        nn.Conv1d(in_ch, out_ch, kernel_size=1,
                                  stride=block_stride, bias=False),
                        nn.BatchNorm1d(out_ch),
                    )
                layers.append(ResNetBasicBlock(in_ch, out_ch, block_stride,
                                               downsample))
                in_ch = out_ch
        self.layers = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.project = nn.Sequential(
            nn.Dropout(p=float(dropout)),
            nn.Linear(channels[-1], self.out_dim),
        )
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, ResNetBasicBlock):
                    nn.init.zeros_(m.bn2.weight)

    def forward(self, x_enc, x_mark_enc=None):
        if x_enc.dim() != 3:
            raise ValueError("input must be [B, L, C], got %s" % (tuple(x_enc.shape),))
        x = x_enc.transpose(1, 2).contiguous()
        x = self.stem(x)
        x = self.layers(x)
        x = self.pool(x).flatten(1)
        return self.project(x)


class Transformer1D(nn.Module):
    """Small patch-based 1D Transformer encoder.

    The signal is tokenized with a strided Conv1d patch embedder and a
    standard pre-LN TransformerEncoder is used.  For 1D vibration signals we
    use mean pooling over patch tokens instead of a CLS token: the signal is
    approximately stationary/phase-insensitive, and CLS + absolute position
    embeddings tend to overfit small client datasets.

    Only fixed-length, unpadded inputs are supported (the data protocol uses
    fixed 1024-point windows).

    Contract: ``[B, L, C] -> [B, out_dim]``.

    ``width`` is accepted for compatibility with the common backbone factory
    but is intentionally unused; capacity is controlled by ``d_model``.
    """

    def __init__(self, in_channels=1, width=24, out_dim=128, dropout=0.0,
                 d_model=128, nhead=4, num_layers=2, dim_feedforward=256,
                 patch_size=16, patch_stride=8, max_patches=512, pooling="mean"):
        super(Transformer1D, self).__init__()
        if str(pooling).lower() != "mean":
            raise ValueError("Transformer1D only supports pooling='mean', got %r"
                             % (pooling,))
        d_model = int(d_model)
        nhead = int(nhead)
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.in_channels = int(in_channels)
        self.out_dim = int(out_dim)
        self.backbone_kwargs = {
            "d_model": d_model, "nhead": nhead, "num_layers": int(num_layers),
            "dim_feedforward": int(dim_feedforward), "patch_size": int(patch_size),
            "patch_stride": int(patch_stride), "max_patches": int(max_patches),
            "pooling": "mean", "out_dim": self.out_dim, "dropout": float(dropout),
        }
        self.patch_size = int(patch_size)
        self.patch_stride = int(patch_stride)
        self.max_patches = int(max_patches)
        self.patch_embed = nn.Conv1d(self.in_channels, d_model,
                                     kernel_size=self.patch_size,
                                     stride=self.patch_stride)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.max_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=int(dim_feedforward),
            dropout=float(dropout), activation="gelu", batch_first=True,
            norm_first=True)
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=int(num_layers), enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.project = nn.Sequential(
            nn.Dropout(p=float(dropout)),
            nn.Linear(d_model, self.out_dim),
        )

    def forward(self, x_enc, x_mark_enc=None):
        if x_enc.dim() != 3:
            raise ValueError("input must be [B, L, C], got %s" % (tuple(x_enc.shape),))
        x = x_enc.transpose(1, 2).contiguous()
        x = self.patch_embed(x)                       # [B, d_model, N]
        x = x.transpose(1, 2).contiguous()             # [B, N, d_model]
        n = x.shape[1]
        if n > self.pos_embed.shape[1]:
            raise ValueError("sequence too long: %d patches > max_patches=%d"
                             % (n, self.max_patches))
        x = x + self.pos_embed[:, :n]
        x = self.encoder(x)
        x = self.norm(x.mean(dim=1))
        return self.project(x)


def _gn_groups(channels):
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


def convert_norm(module, mode="gn"):
    """把模块内所有 BatchNorm1d 替换为 GroupNorm（mode='gn'）或 LayerNorm 等价（mode='ln'）。

    - gn: 每组 8 通道（不能整除时自动降为 4/2/1）；
    - ln: 等价于 GroupNorm(1, C)（逐样本按通道归一化，不依赖 batch 类别组成）。
    仅替换 BatchNorm1d；用于 prototype/backbone 分支，避免 FedBN 的私有统计漂移。
    """
    mode = str(mode).lower()
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm1d):
            c = child.num_features
            if mode == "ln":
                new = nn.GroupNorm(1, c, affine=child.affine)
            else:
                new = nn.GroupNorm(_gn_groups(c), c, affine=child.affine)
            if child.affine:
                # 复制 BN 的 affine 参数（BN 初始 gamma=1, beta=0；GroupNorm 同）
                with torch.no_grad():
                    new.weight.copy_(child.weight)
                    new.bias.copy_(child.bias)
            setattr(module, name, new)
        else:
            convert_norm(child, mode)
    return module


BACKBONES = {
    "smallcnn": SmallCNN1D,
    "resnet1d": ResNet1D,
    "transformer1d": Transformer1D,
    # convenience aliases
    "resnet": ResNet1D,
    "transformer": Transformer1D,
}


def build_backbone(name, **kwargs):
    """按名字构造骨干；未注册的名字直接报错，不静默回退（避免配置写错还跑出数字）。"""
    key = str(name).strip().lower()
    if key not in BACKBONES:
        raise ValueError("未知骨干 %r，可选：%s" % (name, sorted(BACKBONES)))
    return BACKBONES[key](**kwargs)


def count_parameters(module):
    return int(sum(parameter.numel() for parameter in module.parameters()))


if __name__ == "__main__":
    # 冒烟：确认形状与参数量，不涉及数据与训练
    for width in (16, 24, 32):
        model = SmallCNN1D(in_channels=1, width=width, out_dim=128)
        x = torch.zeros(2, 1024, 1)
        out = model(x)
        print("width=%2d  params=%6d  out=%s" % (width, count_parameters(model), tuple(out.shape)))
    for name, cls in [("resnet1d", ResNet1D), ("transformer1d", Transformer1D)]:
        model = cls(in_channels=1, out_dim=128)
        out = model(torch.zeros(2, 1024, 1))
        print("%-13s params=%8d out=%s" % (name, count_parameters(model), tuple(out.shape)))
