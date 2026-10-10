import torch
import numpy as np

import torch.nn as nn
import torch.nn.functional as F

from math import sqrt
from typing import List, Tuple, Optional
from utils.masking import TriangularCausalMask
from layers.Transformer_EncDec import Encoder, EncoderLayer
import pdb

class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.conv = nn.Conv1d(in_dim, out_dim, kernel_size=1)

    def forward(self, X, A):  # X:(B,M,d), A:(B,M,M)
        B, M, _ = X.shape
        I = torch.eye(M, device=A.device, dtype=A.dtype)

        A_pos = A.clamp(min=0)          # 去掉负边
        A_ = A_pos + I.unsqueeze(0)     # 加自环

        deg = A_.sum(-1).clamp_min(1e-8)
        deg_inv_sqrt = deg.rsqrt()
        A_hat = deg_inv_sqrt.unsqueeze(-1) * A_ * deg_inv_sqrt.unsqueeze(-2)  # D^-0.5 * A_ * D^-0.5

        H = torch.bmm(A_hat, X)
        H = F.relu(self.conv(H.permute(0, 2, 1)).permute(0, 2, 1))
        return H

class FreqFeatureExtractor(nn.Module):
    """
    从时间序列 x 中提取一个全局的频域特征向量。
    x: (B, L, d_model)
    输出: freq_feat: (B, d_freq)
    """
    def __init__(self, d_model: int, d_freq: int):
        super().__init__()
        # Conv1d: 输入通道 d_model, 输出通道 d_freq, kernel_size=1
        # 不依赖频率维度长度 F, 所以 L 变化也没问题
        self.conv = nn.Conv1d(in_channels=d_model,
                              out_channels=d_freq,
                              kernel_size=1)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, L, d_model)
        """
        # 1. FFT over time dimension
        # Xf: (B, F, d_model) 复杂值
        Xf = torch.fft.rfft(x, dim=1)
        # 2. 幅度谱 |X(f)|
        mag = Xf.abs()               # (B, F, d_model)
        # 3. Conv1d 期望 shape: (B, C_in, F)
        mag = mag.permute(0, 2, 1)   # (B, d_model, F)
        h = self.act(self.conv(mag)) # (B, d_freq, F)
        # 4. 对频率维做平均池化 → 全局频域embedding
        freq_feat = h.mean(dim=-1)   # (B, d_freq)
        return freq_feat

class SoftPeriodAssigner(nn.Module):
    """
    频域 + 时域特征 → soft assignment S
    S: (B, L, K)  表示每个 token 属于 K 个 latent 周期节点的概率分布
    """
    def __init__(self, d_model: int, d_freq: int, K: int):
        super().__init__()
        self.conv = nn.Conv1d(d_model + d_freq, K, kernel_size=1)

    def forward(self, x: torch.Tensor, freq_feat: torch.Tensor) -> torch.Tensor:
        """
        x: (B, L, d_model)
        freq_feat: (B, d_freq)
        """
        B, L, _ = x.shape
        # 1. 将频域特征复制到每个时间步
        freq_expanded = freq_feat.unsqueeze(1).expand(B, L, -1)  # (B,L,d_freq)
        # 2. 拼接时域+频域特征
        feat = torch.cat([x, freq_expanded], dim=-1)             # (B,L,d_model+d_freq)
        # 3. 线性映射到 K 维 logits
        # logits = self.fc(feat)                                   # (B,L,K)
        logits = self.conv(feat.permute(0, 2, 1)).permute(0, 2, 1)
        # 4. softmax 得到 soft assignment
        S = torch.softmax(logits, dim=-1)                            # (B,L,K)
        return S

class LatentPeriodicGNN(nn.Module):
    """
    K 个周期节点通过 GNN 建立周期关系
    输入的 Z 才是真正的周期节点（来自 S^T x）
    """
    def __init__(self, d_latent: int, K: int, gcn_layers=2):
        super().__init__()
        self.K = K
        self.gcn_layers = nn.ModuleList(
            [GCNLayer(d_latent, d_latent * 4),
             GCNLayer(d_latent * 4, d_latent)]
        )

    def forward(self, Z):
        """
        Z: (B, K, d_latent) —— 每个样本的周期节点
        输出:
          A_latent: (B, K, K)
          Z_final:  (B, K, d_latent)
        """
        B, K, d = Z.shape

        # --- Step 1: 初始相似度图 A0（余弦相似度）
        Z_norm = F.normalize(Z, p=2, dim=-1)              # (B,K,d)
        A0 = torch.matmul(Z_norm, Z_norm.transpose(1,2))  # (B,K,K)

        # --- Step 2: GCN 传播
        H = Z
        for gcn in self.gcn_layers:
            H = gcn(H, A0)  # (B,K,d)

        Z_final = H

        # --- Step 3: 用更新后的节点产生最终图
        logits = torch.matmul(Z_final, Z_final.transpose(1,2)) / sqrt(d)
        A_lat = torch.softmax(logits, dim=-1)                 # (B,K,K)
        A_lat = 0.5 * (A_lat + A_lat.transpose(1,2))      # 对称化

        return A_lat, Z_final

class FreqLatentPeriodicPrior(nn.Module):
    """
    频域驱动的 latent 周期图先验：
      x -> FreqFeatureExtractor -> freq_feat
      x + freq_feat -> SoftPeriodAssigner -> S (B,L,K)
      latent_nodes -> LatentPeriodicGraph -> A_latent (K,K)
      A_tok = S A_latent S^T -> (B,L,L)
    """
    def __init__(self,
                 d_model: int,
                 K: int = 256,
                 d_freq: int = 32,
                 d_latent: int = 64,
                 gamma: float = 0.3):
        super().__init__()
        self.d_model = d_model
        self.K = K
        self.gamma = gamma

        self.freq_extractor = FreqFeatureExtractor(d_model=d_model,
                                                   d_freq=d_freq)
        self.assigner = SoftPeriodAssigner(d_model=d_model,
                                           d_freq=d_freq, K=K)
        self.gnn = LatentPeriodicGNN(d_latent=d_model, K=K, gcn_layers=2)

    def forward(self, x: torch.Tensor):
        """
        x: (B, L, d_model)  —— 一般就是 self-attention 的输入 token 表征
        返回:
          graph_bias: (B, L, L) —— 可以加到 attention scores 上
          S: (B, L, K)          —— token→周期节点的软分配（可用于分析/可视化）
          A_lat: (K, K)         —— 周期节点图（时间不变，batch共享）
        """
        B, L, _ = x.shape

        # 1) 频域特征：全局频谱 embedding
        freq_feat = self.freq_extractor(x)          # (B, d_freq)

        # 2) soft assignment: token → K 个周期节点
        S = self.assigner(x, freq_feat)             # (B, L, K)

        # 3) 生成周期节点：Z = S^T x
        Z = torch.einsum("blk, bld -> bkd", S, x) # (B,K,d_latent)

        # 4) 在 K 个周期节点上跑 GNN
        A_lat, _ = self.gnn(Z)                  # (B,K,K)

        # 5) token 图：A_tok = S A_lat S^T
        SA = torch.matmul(S, A_lat)                   # (B,L,K)
        A_tok = torch.matmul(SA, S.transpose(1,2))    # (B,L,L)

        # 6) 归一化成 bias（让模型更稳定）
        A_norm = A_tok - A_tok.mean(dim=(-1,-2), keepdim=True)
        A_norm = A_norm / (A_norm.std(dim=(-1,-2), keepdim=True) + 1e-6)
        graph_bias = self.gamma * A_norm              # (B,L,L)

        return graph_bias, S, A_lat

class GraphAttentionLayer(nn.Module):
    def __init__(self, mask_flag=True, 
                 factor=5, scale=None, 
                 attention_dropout=0.1, 
                 output_attention=False):
        super().__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask, graph_fusion=None, tau=None, delta=None):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / sqrt(E)

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)

        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(B, L, device=queries.device)

            scores.masked_fill_(attn_mask.mask, -np.inf)

        scores = scores * scale
            
        G = graph_fusion.unsqueeze(1)
        scores = scores + G
        
        A = self.dropout(torch.softmax(scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)

        if self.output_attention:
            return V.contiguous(), A
        else:
            return V.contiguous(), None

class GraphAttention(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None, d_values=None):
        super().__init__()
        self.inner_attention = attention
        self.n_heads = n_heads
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)
        self.query_projection = nn.Conv1d(d_model, d_keys * n_heads, kernel_size=1)
        self.key_projection = nn.Conv1d(d_model, d_keys * n_heads, kernel_size=1)
        self.value_projection = nn.Conv1d(d_model, d_keys * n_heads, kernel_size=1)
        self.out_projection = nn.Conv1d(d_values * n_heads, d_model, kernel_size=1)

    def forward(self, queries, keys, values, graph_fusion, attn_mask, tau=None, delta=None):
        B, _, L = queries.shape
        _, _, S = keys.shape
        H = self.n_heads
        
        queries = self.query_projection(queries).permute(0, 2, 1).view(B, L, H, -1)
        keys = self.key_projection(keys).permute(0, 2, 1).view(B, S, H, -1)
        values = self.value_projection(values).permute(0, 2, 1).view(B, S, H, -1)
        
        out, attn = self.inner_attention(
            queries,
            keys,
            values,
            attn_mask,
            graph_fusion
        )
        
        out = out.view(B, L, -1).permute(0, 2, 1)

        return self.out_projection(out), attn

class GraphEncoderLayer(EncoderLayer):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super().__init__(attention, d_model, d_ff, dropout, activation)
        d_ff = d_ff or 4 * d_model
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
    
    def forward(self, x, attn_mask=None, graph_fusion=None, tau=None, delta=None):
        x = x.permute(0, 2, 1)
        new_x, attn = self.attention(
            x, x, x, graph_fusion,
            attn_mask=attn_mask,
            tau=tau, delta=delta
        )
        x = x + self.dropout(new_x)
        
        y = x = self.norm1(x.permute(0, 2, 1)).permute(0, 2, 1)
        y = self.dropout(self.activation(self.conv1(y)))
        y = self.dropout(self.conv2(y).permute(0, 2, 1))
        x = x.permute(0, 2, 1)

        return self.norm2(x + y), attn

class GraphEncoder(Encoder):
    def __init__(self, attn_layers, d_model, 
                 K=256,
                 conv_layers=None, 
                 norm_layer=None, 
                 use_gnn=True):
        super().__init__(attn_layers, conv_layers, norm_layer)
        self.graph_prior = FreqLatentPeriodicPrior(d_model=d_model, 
                                                   K=K)
    
    def forward(self, x, attn_mask=None, tau=None, delta=None):
        attns = []
        graph_bias, S, A_lat = self.graph_prior(x)
        for attn_layer in self.attn_layers:
            x, attn = attn_layer(x, attn_mask=attn_mask, 
                                 graph_fusion=graph_bias,
                                 tau=tau, delta=delta)
            attns.append(attn)
        
        if self.norm is not None:
            x = self.norm(x)
            
        return x, attns, S, A_lat
