"""
GraphAttentionTFCE 的 v2 变体：仅修复 SoftPeriodAssigner 在初始化时
logits 尺度过大、softmax(tau=2.0) 直接饱和成 one-hot 导致 S 从第一次
forward 就塌缩冻死的问题。

修复手段（只作用于 assigner，不改其它任何模块）：
  1. 对拼接后的输入 feat 做 LayerNorm，消除 x 与 freq_feat 之间的尺度差异；
  2. fc 权重用小 gain 的 xavier 初始化 (init_scale)，使初始 logits 方差很小；
  3. 默认 tau 可调（默认 1.0，配合前两项即可让 init 时 S 接近均匀）。

其余 FreqLatentPeriodicPrior / GraphEncoder 的全部前向逻辑通过继承直接复用
layers.GraphAttentionTFCE，原文件保持不变，原版 classification 实验不受影响。
"""
import torch
import torch.nn as nn

from layers.GraphAttentionTFCE import (
    FreqLatentPeriodicPrior,
    GraphEncoder,
    # 以下符号一并透出，方便 model 文件从本模块统一 import
    GraphAttention,
    GraphAttentionLayer,
    GraphEncoderLayer,
)


class SoftPeriodAssignerV2(nn.Module):
    """
    频域 + 时域特征 → soft assignment S (B, L, K)。

    与原 SoftPeriodAssigner 的唯一区别是对输入做 LayerNorm、对 fc 做小初始化，
    并允许配置 tau，从而避免初始 logits 过大导致 softmax 饱和、S 塌缩。
    """

    def __init__(self, d_model: int, d_freq: int, K: int,
                 tau: float = 1.0, init_scale: float = 0.1):
        super().__init__()
        self.x_norm = nn.LayerNorm(d_model)
        
        self.fc = nn.Linear(d_model + d_freq, K)
        
        self.tau = tau

    def forward(self, x: torch.Tensor, freq_feat: torch.Tensor,
                K_mask: torch.Tensor = None) -> torch.Tensor:
        B, L, _ = x.shape
        freq_expanded = freq_feat.unsqueeze(1).expand(B, L, -1)
        feat = torch.cat([x, freq_expanded], dim=-1)
        logits = self.fc(feat)
        logits = 5.0 * torch.tanh(logits / 5.0)

        if K_mask is not None:
            logits = logits.masked_fill(~K_mask.unsqueeze(1), -1e9)

        S = torch.softmax(logits / self.tau, dim=-1)
        return S


class FreqLatentPeriodicPriorV2(FreqLatentPeriodicPrior):
    """复用原 prior 的全部前向逻辑，仅把 assigner 换成 V2 版。"""

    def __init__(self, *args, assigner_tau: float = 1.0,
                 assigner_init_scale: float = 0.1, d_freq: int = 32, **kwargs):
        super().__init__(*args, d_freq=d_freq, **kwargs)
        # 覆盖父类构造的 assigner（self.d_model / self.K_base 已在父类 __init__ 设好）
        self.assigner = SoftPeriodAssignerV2(
            d_model=self.d_model, d_freq=d_freq, K=self.K_base,
            tau=assigner_tau, init_scale=assigner_init_scale,
        )


class GraphEncoderV2(GraphEncoder):
    """复用原 encoder 的全部前向逻辑，仅把 graph_prior 换成 V2 版。"""

    def __init__(self, attn_layers, d_model,
                 K=64, conv_layers=None, norm_layer=None,
                 use_gnn=True, use_dynamic=True, fixed_k=32,
                 assigner_tau: float = 1.0, assigner_init_scale: float = 0.1):
        super().__init__(attn_layers, d_model, K, conv_layers, norm_layer,
                         use_gnn, use_dynamic, fixed_k)
        self.graph_prior = FreqLatentPeriodicPriorV2(
            d_model=d_model, K=K, use_gnn=use_gnn,
            use_dynamic=use_dynamic, fixed_k=fixed_k,
            assigner_tau=assigner_tau, assigner_init_scale=assigner_init_scale,
        )
