import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from layers.GraphAttentionConv import GraphAttention, GraphAttentionLayer, GraphEncoder, GraphEncoderLayer
from layers.Embed import DataEmbedding


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.use_cl = configs.use_cl
        self.cl_lambda = configs.cl_lambda
        
        self.output_attention = configs.output_attention
        # Embedding
        self.enc_embedding = DataEmbedding(configs.enc_in, configs.d_model, configs.embed, configs.freq, configs.dropout)

        # Encoder
        self.encoder = GraphEncoder(
            [
                GraphEncoderLayer(
                    GraphAttention(
                        GraphAttentionLayer(False, configs.factor, 
                                            attention_dropout=configs.dropout,
                                            output_attention=configs.output_attention),
                        configs.d_model,
                        configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            d_model=configs.d_model,
            K=configs.graph_k,
            norm_layer=nn.LayerNorm(configs.d_model),
        )
        
        self.act = F.gelu
        self.dropout = nn.Dropout(configs.dropout)
        self.projection = nn.Linear(configs.d_model * configs.seq_len, configs.num_class)

    def classification(self, x_enc, x_mark_enc):
        # Embedding
        enc_out = self.enc_embedding(x_enc, None)
        enc_out, attns, S, A_lat = self.encoder(enc_out, attn_mask=None)

        # Output
        output = self.act(enc_out)  # the output transformer encoder/decoder embeddings don't include non-linearity
        output = self.dropout(output)
        output = output * x_mark_enc.unsqueeze(-1)  # zero-out padding embeddings
        
        logits_input = output.reshape(output.shape[0], -1)  # (batch_size, seq_length * d_model)
        logits = self.projection(logits_input)  # (batch_size, num_classes)
        
        return logits, enc_out, S

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out, enc_out, S = self.classification(x_enc, x_mark_enc)
        return dec_out, enc_out, S  # [B, N], enc_out [B, L, D], S [B, L, K]
