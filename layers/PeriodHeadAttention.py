import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
from typing import List, Tuple, Optional
from utils.masking import TriangularCausalMask
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SimpleGraphAttention import FreqPool
import pdb



class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.1):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X, A):  # X:(B,M,d), A:(B,M,M)
        B, M, _ = X.shape
        I = torch.eye(M, device=A.device, dtype=A.dtype)

        A_pos = A#.clamp(min=0)
        A_ = A_pos + I.unsqueeze(0)
        
        deg = A_.sum(-1)#.clamp_min(1e-8)  # (B, M)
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

# class FreqPool(nn.Module):
#     def __init__(self, sample_K, d_model):
#         super().__init__()
#         self.latent_nodes = nn.Parameter(torch.randn(sample_K, d_model))
        
#         def

class GraphAttentionLayer(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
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

        if graph_fusion is not None:
            G = graph_fusion
            scores = scores * scale + G * 0.3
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
            x, attn = attn_layer(x, attn_mask=attn_mask, tau=tau, delta=delta)
            attns.append(attn)
        
        if self.norm is not None:
            x = self.norm(x)
            
        return x, attns