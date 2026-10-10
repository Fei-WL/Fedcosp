import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
from typing import List, Tuple, Optional
from utils.masking import TriangularCausalMask
from layers.Transformer_EncDec import Encoder, EncoderLayer
import pdb

def hamming_window(L, device, dtype):
    n = torch.arange(L, device=device, dtype=dtype)
    return 0.54 - 0.46 * torch.cos(2*torch.pi*n/(L-1))

@torch.no_grad()
def fft_topk_periods(
        x: torch.Tensor,          # (B, L, C)  实数
        K: int,
        use_power: bool = True,
        window: bool = True,
        channel_reduce: str = "mean",  # 'mean' | 'sum' 
        eps: float = 1e-8,
    ):
    B, L, C = x.shape
    device, dtype = x.device, x.dtype

    x0 = x - x.mean(dim=1, keepdim=True)
    if window:
        w = hamming_window(L, device, dtype).view(1, L, 1)
        x0 = x0 * w

    X = torch.fft.rfft(x0, dim=1)                 # (B, Lf, C) 复数
    Lf = X.shape[1]
    X1 = X[:, 1:, :]                              # 去直流 -> (B, Lf-1, C)
    mag = torch.abs(X1)
    if use_power:
        mag = mag.pow(2)

    if channel_reduce == "mean":
        spec = mag.mean(dim=2)                    # (B, Lf-1)
    else:
        spec = mag.sum(dim=2)                     # (B, Lf-1)

    spec = spec / (spec.norm(p=2, dim=1, keepdim=True) + eps)

    # get top
    top_scores, top_bins_local = torch.topk(spec, k=K, dim=1)   # (B, K)
    top_bins = top_bins_local + 1                                # 补回去DC后的偏移
    top_periods = (L / top_bins.float())                         # (B, K)
    # residual energy and scores
    # spec_residual = spec.clone()
    # spec_residual.scatter_(1, top_bins_local, 0.0)  # 局部去峰
    # residual_scores_sum = spec_residual.sum(dim=1) + 1e-8

    # all_bins = torch.arange(1, Lf, device=device, dtype=dtype)
    # all_periods = L / all_bins # (Lf-1,)
    
    # # 计算剩余周期的能量加权平均值
    # # 分子: sum(residual_energy_i * period_i)
    # weighted_periods_sum = (spec_residual * all_periods).sum(dim=1) # (B,)
    # residual_period = weighted_periods_sum / residual_scores_sum # (B,)
    
    # # 对应的"虚拟"bin
    # residual_bins = torch.round(L / (residual_period + eps))    # (B,)
    # residual_bins = residual_bins.to(torch.long)#.clamp(min=1, max=Lf - 1).to(torch.long)

    res = {
        'top_bins': top_bins,
        'top_periods': top_periods,
        'top_scores': top_scores,
        # 'residual_bins': residual_bins,
        # 'residual_period': residual_period,
        # 'residual_score': residual_scores_sum
    }

    return res, (Lf - 1)

def chunk_by_window(x: torch.Tensor, W: int, stride: int) -> torch.Tensor:
    """ x:(B,L,C) -> (B,M,W,C) """
    _, L, _ = x.shape
    xT = x.transpose(1, 2)                                  # (B, C, L)
    pad_T = max(0, (((L - W)//stride + 1) * stride + W - L))
    if pad_T > 0:
        xT = F.pad(xT, (0, pad_T))
    patches = xT.unfold(dimension=2, size=W, step=stride)   # (B, C, M, W)
    patches = patches.permute(0, 2, 3, 1).contiguous()      # (B, M, W, C)
    return patches

def cosine_similiar(chunks, eps=1e-8):
    if chunks.dim() == 4:
        x = chunks.mean(dim=-1)
    else:
        x = chunks
    
    x_norm = x.norm(p=2, dim=-1, keepdim=True) + eps
    safe_norm = torch.where(x_norm < eps, torch.full_like(x_norm, eps), x_norm)
    x_normalized = x / safe_norm

    A = torch.einsum('bif, bjf->bij', x_normalized, x_normalized)
    return A

def pearson_adj(chunks, eps=1e-8):
    X = chunks.mean(dim=-1)            # (B,M,W)
    X = X - X.mean(dim=-1, keepdim=True)
    X = X / (X.std(dim=-1, keepdim=True) + eps)
    Xn = F.normalize(X, p=2, dim=-1)
    
    return torch.einsum('bmw,bnw->bmn', Xn, Xn)   # (B,M,M) ∈ [-1,1]

def restore_dimension_soft(A_chunk, L, W, stride, symmetrize=True):
    """
    使用软分配矩阵（考虑重叠）来还原维度。

    Args:
        A_chunk (torch.Tensor): 区块邻接矩阵 (B, M, M).
        L (int): 原始序列长度.
        W (int): 分块时的窗口大小.
        stride (int): 分块时的步长.

    Returns:
        torch.Tensor: 还原后的时间点邻接矩阵 (B, L, L).
    """
    B, M, _ = A_chunk.shape
    device = A_chunk.device

    # 1. 构建分配矩阵 S (L, M)，S[i, j]=1 表示时间点 i 属于区块 j
    j = torch.arange(M, device=device)            # (M,)
    starts = j * stride                           # (M,)
    i = torch.arange(L, device=device).unsqueeze(1)  # (L,1)
    mask = (i >= starts) & (i < (starts + W))     # (L,M) bool
    S = mask.to(torch.float32)
    
    # 2. 归一化：处理重叠区域
    # S_norm[i,:] 表示时间点i对所有其所属区块的贡献权重
    S_norm = S / (S.sum(dim=1, keepdim=True) + 1e-9)
    
    # 3. 上采样：A_point = S_norm @ A_chunk @ S_norm.T
    # 使用 einsum 实现批处理下的矩阵乘法
    # temp (B, L, M) = S_norm @ A_chunk
    temp = torch.einsum('im,bjm->bij', S_norm, A_chunk)
    # A_point (B, L, L) = temp @ S_norm.T
    A_point = torch.einsum('bij,kj->bik', temp, S_norm)
    
    # 确保对称性
    if symmetrize:
        A_point = 0.5 * (A_point + A_point.transpose(1, 2))
    
    return A_point

def lift_window_graphs_to_token(
    graph_list: List[torch.Tensor],         # len=R, each (B, M_r, M_r)
    bins_list: List[torch.Tensor],     # len=R, each (M_r,)
    res: torch.Tensor,
    batch_k: int,
    L: int,
    stride_ratio: float = 1.0,
    symmetrize: bool = True,
) -> List[torch.Tensor]:
    device = graph_list[0].device
    dtype  = graph_list[0].dtype

    A_tok_list = []
    for r in range(batch_k):
        A_win = graph_list[r]                # (B, M_r, M_r)
        centers = bins_list[r].to(device=device, dtype=dtype)

        k_bin = int(round(float(centers.item())))
        W_r = int(round(L / k_bin))
        stride = int(round(W_r * stride_ratio))
        A_tok = restore_dimension_soft(A_win, L, W_r, stride=stride, symmetrize=symmetrize)  # (B, L, L)

        A_tok_list.append(A_tok)

    A_win = graph_list[-1]           # (B, M_res, M_res)
    centers = res.to(device=device, dtype=dtype)
    k_bin = int(round(float(centers.item())))
    W_r = int(round(L / k_bin))
    stride = int(round(W_r * stride_ratio))
    A_tok = restore_dimension_soft(A_win, L, W_r, stride=stride, symmetrize=symmetrize)  # (B, L, L)

    A_tok_list.append(A_tok)

    A_all_periods = torch.stack(A_tok_list, dim=1)  # (B, R, L, L)

    return A_tok_list, A_all_periods

class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.1):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X, A):  # X:(B,M,d), A:(B,M,M)
        B, M, _ = X.shape
        I = torch.eye(M, device=A.device, dtype=A.dtype)

        A_pos = A.clamp(min=0)
        A_ = A_pos + I.unsqueeze(0)
        
        deg = A_.sum(-1).clamp_min(1e-8)
        deg_inv_sqrt = deg.rsqrt()
        A_hat = deg_inv_sqrt.unsqueeze(-1) * A_ * deg_inv_sqrt.unsqueeze(-2)  # D^-0.5 * A_ * D^-0.5
        
        H = torch.bmm(A_hat, X)
        H = F.relu(self.lin(H))
        return self.dropout(H)

class GCN(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, num_layers=3, dropout=0.1):
        super().__init__()
        layers = [GCNLayer(in_dim, hid_dim, dropout=dropout)]
        for _ in range(num_layers-2):
            layers.append(GCNLayer(hid_dim, hid_dim, dropout=dropout))
        layers.append(GCNLayer(hid_dim, out_dim, dropout=dropout))
        self.layers = nn.ModuleList(layers)
        
    def forward(self, X, A):
        H = X
        for l in self.layers:
            H = l(H, A)
        return H

class FreqPool(nn.Module):
    def __init__(self, pool_capacity: int, sigma_bins: float = 2.0, 
                 ema: float = 0.15, merge_theta: float = 0.2, device='cuda'):
        """
        K_pool: 频率池大小(不含 residual;residual = 1 - sum band_w)
        sigma_bins: 频带核在“离散bin”坐标上的带宽
        ema: 质心的指数滑动更新系数
        """
        super().__init__()
        self.ema = ema
        self.L = pool_capacity
        self.merge_theta = merge_theta
        self.initialized = True

        self.register_buffer("top_bins", torch.zeros(self.L, dtype=torch.float32, device=device))
        self.register_buffer("top_scores", torch.zeros(self.L, dtype=torch.float32, device=device))

        self.register_buffer("res_bins", torch.tensor(0.0, dtype=torch.float32, device=device))
        self.register_buffer("res_scores", torch.tensor(0.0, dtype=torch.float32, device=device))

    @torch.no_grad()
    def update_freq_pool(self, freq_info: dict):
        top_bins = freq_info['top_bins']
        top_scores = freq_info['top_scores']
        # res_bins = freq_info['residual_bins']
        # res_scores = freq_info['residual_score']

        # merge top-k freq pool
        cand_bins = top_bins.reshape(-1).float()
        cand_scores = top_scores.reshape(-1).float()
        all_bins = torch.cat([self.top_bins, cand_bins])
        all_scores = torch.cat([self.top_scores, cand_scores])

        verified_bins = all_bins != 0
        all_bins = all_bins[verified_bins]
        all_scores = all_scores[verified_bins]

        # Sort by scores
        sorted_indices = torch.argsort(all_scores, descending=True)
        bins_sorted = all_bins[sorted_indices]
        scores_sorted = all_scores[sorted_indices]

        keep_bins = []
        keep_scores = []
        
        for b, s in zip(bins_sorted, scores_sorted):
            b_item, s_item = b.item(), s.item()

            found = False
            for i in range(len(keep_bins)):
                if abs(b_item - keep_bins[i]) <= self.merge_theta:
                    # merge
                    new_s = 0.6 * keep_scores[i] + 0.4 * s_item
                    keep_scores[i] = new_s
                    found = True
                    break
            
            if not found:
                keep_bins.append(b_item)
                keep_scores.append(s_item)

        merged_bins = torch.tensor(keep_bins, dtype=torch.float32)
        merged_scores = torch.tensor(keep_scores, dtype=torch.float32)

        final_sort_indices = torch.argsort(merged_scores, descending=True)
        final_bins = merged_bins[final_sort_indices]
        final_scores = merged_scores[final_sort_indices]

        self.top_bins.copy_(final_bins[:self.L])
        self.top_scores.copy_(final_scores[:self.L])
        
        # set residual freq pool base
        res_bins_batch_mean = final_bins[self.L:].mean(dim=0, dtype=self.res_bins.dtype)
        res_scores_batch_mean = final_scores[self.L:].mean(dim=0, dtype=self.res_scores.dtype)
        if self.initialized:
            self.res_bins.copy_(res_bins_batch_mean)
            self.res_scores.copy_(res_scores_batch_mean)
            self.initialized = False
        else:
            self.res_bins.copy_((1-self.ema) * self.res_bins + self.ema * res_bins_batch_mean)
            self.res_scores.copy_((1-self.ema) * self.res_scores + self.ema * res_scores_batch_mean)
        
        # return torch.cat((self.top_bins, self.res_bins.unsqueeze(0)))

    def build_graphs_with_pool(
            self,
            x: torch.Tensor,                 # (B, L, C)
            gnn: nn.Module,
            stride_ratio: float = 1,
            batch_K: int = 7
        ) -> List[torch.Tensor]:
        """
        返回:长度 K+1 的列表,每个元素是该频带(含 residual)下
            经 GNN 精炼后的邻接矩阵 A_ref: (B, M_r, M_r)
        """
        _, L, _ = x.shape
        device, dtype = x.device, x.dtype
        top_bins = self.top_bins.detach()              # (K, )
        K = batch_K
        graphs = []

        # 主频带图
        for r in range(K):
            try:
                k_bin = int(round(float(top_bins[r].item())))
                W_r = int(round(L / k_bin))
                stride = int(round(W_r * stride_ratio))
                chunks = chunk_by_window(x, W=W_r, stride=stride)       # (B, M, W, C)
            except:
                raise ValueError(f"Invalid top bin: {top_bins[r].item(), top_bins}")

            A0 = cosine_similiar(chunks)                        # (B, M, M)
            X0 = chunks.mean(dim=2)                                  # (B, M, C)  简单节点特征
            
            H = gnn(X0, A0)                                        # (B, M, d_out)
            Aref = cosine_similiar(H)
            graphs.append(Aref)

        # residual 图(不过带),或可用 (1 - sum band) 掩码强调弱成分
        res_bin = int(round(float(self.res_bins.item())))
        W_res = int(round(L / res_bin))
        stride = int(round(W_res * stride_ratio))
        chunks = chunk_by_window(x, W=W_res, stride=stride)
        A0 = cosine_similiar(chunks)
        X0 = chunks.mean(dim=2)                                  # (B, M, C)  简单节点特征
        H = gnn(X0, A0)
        Aref = cosine_similiar(H)
        graphs.append(Aref)

        return graphs   # len = K + 1

class GraphAttentionLayer(nn.Module):
    def __init__(self, mask_flag=True, 
                 factor=5, scale=None, 
                 attention_dropout=0.1, 
                 output_attention=False,
                 n_graph=8, n_head=8):
        super().__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        
        self.graph_map = nn.Linear(n_graph, n_head)
        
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


        if graph_fusion is not None:
            G = F.relu(self.graph_map(graph_fusion.permute(0,2,3,1))).permute(0,3,1,2)
            scores = scores * scale + G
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
    def __init__(self, attn_layers, conv_layers=None, norm_layer=None):
        super().__init__(attn_layers, conv_layers, norm_layer)
        
    
    def forward(self, x, attn_mask=None, graph_fusion=None, tau=None, delta=None):
        attns = []
        for attn_layer in self.attn_layers:
            x, attn = attn_layer(x, attn_mask=attn_mask, 
                                 graph_fusion=graph_fusion, 
                                 tau=tau, delta=delta)
            attns.append(attn)
        
        if self.norm is not None:
            x = self.norm(x)
            
        return x, attns