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
    def __init__(self, in_dim, out_dim, dropout=0.1):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X, A):  # X:(B,M,d), A:(B,M,M)
        B, M, _ = X.shape
        I = torch.eye(M, device=A.device, dtype=A.dtype)

        A_pos = A.clamp(min=0)          # 去掉负边
        A_ = A_pos + I.unsqueeze(0)     # 加自环

        deg = A_.sum(-1).clamp_min(1e-8)
        deg_inv_sqrt = deg.rsqrt()
        A_hat = deg_inv_sqrt.unsqueeze(-1) * A_ * deg_inv_sqrt.unsqueeze(-2)  # D^-0.5 * A_ * D^-0.5

        H = torch.bmm(A_hat, X)
        H = F.relu(self.lin(H))
        return self.dropout(H)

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
        self.fc = nn.Linear(d_model + d_freq, K)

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
        logits = self.fc(feat)                                   # (B,L,K)
        # 4. softmax 得到 soft assignment
        S = F.softmax(logits, dim=-1)                            # (B,L,K)
        return S

class LatentPeriodicGraph(nn.Module):
    """
    学习 K 个隐周期节点及其之间的图结构 (K×K)
    """
    def __init__(self, d_latent: int, K: int):
        super().__init__()
        self.K = K
        self.d_latent = d_latent
        # 隐节点向量
        self.latent_nodes = nn.Parameter(torch.randn(K, d_latent) * 0.02)
        # 可选的投影层
        self.proj = nn.Linear(d_latent, d_latent)

    def forward(self) -> torch.Tensor:
        """
        输出 A_latent: (K, K)，可视作周期节点之间的 adjacency
        """
        Z = self.proj(self.latent_nodes)        # (K, d)
        d = Z.size(-1)
        # self-attention 风格的相似度
        logits = (Z @ Z.t()) / sqrt(d)     # (K, K)
        A_lat = F.softmax(logits, dim=-1)       # 每行归一化
        # 对称化（可选）
        A_lat = 0.5 * (A_lat + A_lat.t())
        return A_lat

class LatentPeriodicGNN(nn.Module):
    """
    K 个周期节点通过 GNN 建立周期关系
    输入的 Z 才是真正的周期节点（来自 S^T x）
    """
    def __init__(self, d_latent: int, K: int, gcn_layers=2, dropout=0.1):
        super().__init__()
        self.K = K
        self.gcn_layers = nn.ModuleList(
            [GCNLayer(d_latent, d_latent, dropout) for _ in range(gcn_layers)]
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
        A_lat = F.softmax(logits, dim=-1)                 # (B,K,K)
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
                 K: int = 8,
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
                                           d_freq=d_freq,
                                           K=K)
        self.latent_graph = LatentPeriodicGraph(d_latent=d_latent,
                                                K=K)
        # self.gnn = LatentPeriodicGNN(d_latent=d_latent, K=K, gcn_layers=2)
        
        # 线性将 token embedding 映射到 latent 维
        self.to_latent = nn.Linear(d_model, d_latent)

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

        # # 3) 生成周期节点：Z = S^T x
        # x_lat = self.to_latent(x)                     # (B,L,d_latent)
        # Z = torch.einsum("blk, bld -> bkd", S, x_lat) # (B,K,d_latent)

        # # 4) 在 K 个周期节点上跑 GNN
        # A_lat, Z_final = self.gnn(Z)                  # (B,K,K)
        
        # 3-4) latent graph: K×K
        A_lat = self.latent_graph()                 # (K, K)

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
        
        self.graph_gate = nn.Parameter(torch.tensor(0.0))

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
        scores = scores + self.graph_gate * G
        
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
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)

        # 可选:控制“用 keys / values 作为图构建的输入”
        self.use_values_for_graph = True

    def forward(self, queries, keys, values, graph_fusion, attn_mask, tau=None, delta=None):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)
        
        out, attn = self.inner_attention(
            queries,
            keys,
            values,
            attn_mask,
            graph_fusion
        )
        
        out = out.view(B, L, -1)

        return self.out_projection(out), attn

class GraphEncoderLayer(EncoderLayer):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super().__init__(attention, d_model, d_ff, dropout, activation)
    
    def forward(self, x, attn_mask=None, graph_fusion=None, tau=None, delta=None):
        new_x, attn = self.attention(
            x, x, x, graph_fusion,
            attn_mask=attn_mask,
            tau=tau, delta=delta
        )
        x = x + self.dropout(new_x)
        
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.fc1(y)))
        y = self.dropout(self.fc2(y))

        return self.norm2(x + y), attn

class GraphEncoder(Encoder):
    def __init__(self, attn_layers, d_model, conv_layers=None, norm_layer=None):
        super().__init__(attn_layers, conv_layers, norm_layer)
        self.graph_prior = FreqLatentPeriodicPrior(d_model=d_model)
    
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
            
        return x, attns
