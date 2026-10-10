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
        self.lin = nn.Linear(in_dim, out_dim)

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
        return H

class FreqFeatureExtractor(nn.Module):
    def __init__(self, d_model: int, d_freq: int, n_fft: int = 64, hop_length: int = 16):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.F = n_fft // 2 + 1
        
        self.conv = nn.Conv1d(in_channels=d_model, out_channels=d_freq, kernel_size=1)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor):
        B, L, D = x.shape
        
        # 折叠高维特征矩阵以适应 STFT 计算要求
        x_flat = x.transpose(1, 2).reshape(B * D, L)
        
        window = torch.hann_window(self.n_fft, device=x.device)
        stft_out = torch.stft(x_flat, n_fft=self.n_fft, hop_length=self.hop_length, 
                              window=window, return_complex=True, center=True)
        
        # 还原为四维时频张量: (B, D, F, T)
        mag = torch.abs(stft_out).view(B, D, self.F, -1)
        
        # --- 精确复刻能量归一化分布公式 P(f) ---
        # 1. 沿时间维度 T 求积分 (等价于公式中的 \sum_{i=1}^d)
        marginal_mag = mag.sum(dim=-1)  # 形状变为 (B, D, F)
        
        # 2. 沿特征维度 D 累加，得到频段物理总能量
        energy = marginal_mag.sum(dim=1)  # 形状变为 (B, F)
        
        # 3. 计算归一化分布 P(f)，添加极小值抵御除零异常
        P = energy / (energy.sum(dim=-1, keepdim=True) + 1e-8)
        
        # 4. 计算标准化的香农频谱熵 H_tilde
        max_entropy = torch.log(torch.tensor(self.F, dtype=x.dtype, device=x.device))
        H = -torch.sum(P * torch.log(P + 1e-8), dim=-1)
        H_tilde = H / max_entropy
        
        # 提取用于图节点软分配的全局频率引导特征
        h = self.act(self.conv(marginal_mag))
        freq_feat = h.mean(dim=-1)

        return freq_feat, H_tilde

class SoftPeriodAssigner(nn.Module):
    """
    频域 + 时域特征 → soft assignment S
    S: (B, L, K)  表示每个 token 属于 K 个 latent 周期节点的概率分布
    """
    def __init__(self, d_model: int, d_freq: int, K: int, tau=2.0):
        super().__init__()
        self.fc = nn.Linear(d_model + d_freq, K)
        self.tau = tau
        
    def forward(self, x: torch.Tensor, freq_feat: torch.Tensor, K_mask: torch.Tensor = None) -> torch.Tensor:
            B, L, _ = x.shape
            freq_expanded = freq_feat.unsqueeze(1).expand(B, L, -1)  
            feat = torch.cat([x, freq_expanded], dim=-1)             
            logits = self.fc(feat)                                   
            
            # 若存在动态 K 掩码，将无效节点的置信度降为极小值
            if K_mask is not None:
                # K_mask 的形状为 (B, K)，升维以匹配 logits (B, L, K)
                logits = logits.masked_fill(~K_mask.unsqueeze(1), -1e9)

            S = torch.softmax(logits / self.tau, dim=-1)                            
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
            [GCNLayer(d_latent, d_latent) for _ in range(gcn_layers)]
        )

    def forward(self, Z, K_mask=None):
        """
        Z: (B, K, d_latent) —— 每个样本的周期节点
        输出:
          A_latent: (B, K, K)
          Z_final:  (B, K, d_latent)
        """
        B, K, d = Z.shape

        # 引入安全除法，防止纯零向量导致的除零错误
        Z_norm = Z / (Z.norm(p=2, dim=-1, keepdim=True) + 1e-8)              
        A0 = torch.matmul(Z_norm, Z_norm.transpose(1,2))  

        if K_mask is not None:
            # 生成 (B, K, K) 的二维邻接矩阵掩码
            mask_2d = K_mask.unsqueeze(-1) & K_mask.unsqueeze(-2)
            A0 = A0.masked_fill(~mask_2d, 0.0)

        H = Z
        for gcn in self.gcn_layers:
            H = gcn(H, A0)  

        logits = torch.matmul(H, H.transpose(1,2)) / sqrt(d)
        
        if K_mask is not None:
            logits = logits.masked_fill(~mask_2d, -1e9)
            
        A_lat = torch.softmax(logits, dim=-1)                 
        
        # 将被截断的行和列的注意力权重彻底清零
        if K_mask is not None:
            A_lat = A_lat.masked_fill(~mask_2d, 0.0)
            
        A_lat = 0.5 * (A_lat + A_lat.transpose(1,2))      

        return A_lat, H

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
                 K: int = 64,
                 K_min: int = 8,
                 d_freq: int = 32,
                 d_latent: int = 128,
                 gamma: float = 0.3,
                 use_gnn: bool = True,
                 use_dynamic: bool=True,
                 fixed_k: int = 32):
        super().__init__()
        self.d_model = d_model
        self.K_base = K
        self.K_min = K_min
        self.gamma = gamma
        self.use_gnn = use_gnn
        self.use_dynamic = use_dynamic
        self.fixed_k = None if use_dynamic else fixed_k
        
        # 声明可学习的衰减系数 alpha，赋予初始先验值 2.0
        self.alpha = nn.Parameter(torch.tensor(2.0))
        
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

        # 1. 提取全局频域特征与标准化频谱熵
        freq_feat, H_tilde = self.freq_extractor(x)
        # 2. 动态计算 K_dynamic
        if self.use_dynamic:
            K_decay = torch.exp(-self.alpha * H_tilde)
            K_dynamic = torch.floor(self.K_base * K_decay).long()
            K_dynamic = torch.clamp(K_dynamic, min=self.K_min, max=self.K_base)

            # 生成布尔掩码 K_mask (B, K_base)
            idx = torch.arange(self.K_base, device=x.device).unsqueeze(0).expand(B, self.K_base)
            K_mask = idx < K_dynamic.unsqueeze(-1)
        else:
            # 生成布尔掩码 K_mask (B, K_base)
            K_fixed = (self.fixed_k * torch.ones(B)).to(x.device)
            idx = torch.arange(self.K_base, device=x.device).unsqueeze(0).expand(B, self.K_base)
            K_mask = idx < K_fixed.unsqueeze(-1)

        # 3. 执行受限的 Soft Assignment
        S = self.assigner(x, freq_feat, K_mask)             # (B, L, K)

        # 4. 生成周期节点：Z = S^T x
        Z = torch.einsum("blk, bld -> bkd", S, x) # (B,K,d_latent)

        # 5. 在 K 个周期节点上跑 GNN
        A_lat, _ = self.gnn(Z, K_mask)                  # (B,K,K)

        # 6. token 图：A_tok = S A_lat S^T
        SA = torch.matmul(S, A_lat)                   # (B,L,K)
        A_tok = torch.matmul(SA, S.transpose(1,2))    # (B,L,L)

        # 7. 归一化成 bias（让模型更稳定）
        A_norm = A_tok - A_tok.mean(dim=(-1,-2), keepdim=True)
        A_norm = A_norm / (A_norm.std(dim=(-1,-2), keepdim=True) + 1e-6)
        graph_bias = self.gamma * A_norm              # (B,L,L)

        return graph_bias, S, A_lat

class GraphAttentionLayer(nn.Module):
    def __init__(self, mask_flag=True, 
                 factor=5, scale=None, 
                 attention_dropout=0.1, 
                 output_attention=False, use_gnn=True):
        super().__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.use_gnn = use_gnn
        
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
        
        if self.use_gnn:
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
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)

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
    def __init__(self, attn_layers, d_model, 
                 K=64,
                 conv_layers=None, 
                 norm_layer=None, 
                 use_gnn=True,
                 use_dynamic=True,
                 fixed_k=32):
        super().__init__(attn_layers, conv_layers, norm_layer)
        self.graph_prior = FreqLatentPeriodicPrior(d_model=d_model, 
                                                   K=K, use_gnn=use_gnn,
                                                   use_dynamic=use_dynamic,
                                                   fixed_k=fixed_k)
    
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
