import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Decoder, DecoderLayer
from layers.SimpleGraphAttention import GraphAttentionLayer, GraphAttention, FreqPool, GCN, \
    GraphEncoder, GraphEncoderLayer, fft_topk_periods, lift_window_graphs_to_token
# from layers.GraphAttention import GraphAttention, GraphAttentionLayer, GraphEncoder, GraphEncoderLayer
from layers.Embed import embed_dict


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        # Embedding
        self.enc_embedding = embed_dict[configs.embedding_position](configs.enc_in, configs.d_model, configs.embed, configs.freq, configs.dropout)

        # Freq-Pool
        self.sample_k = configs.sample_k
        self.pool_k = configs.pool_k
        self.batch_k = configs.graph_k - 1
        self.freq_pool = FreqPool(self.pool_k)
        self.graph_gcn = GCN(in_dim=configs.d_model, 
                             hid_dim=configs.gcn_hidden_dim, 
                             out_dim=configs.d_model, 
                             num_layers=configs.gcn_layers,
                             dropout=configs.gcn_dropout)
        self.stride_ratio = 1

        # Encoder
        self.encoder = GraphEncoder(
            [
                GraphEncoderLayer(
                    GraphAttention(
                        GraphAttentionLayer(False, configs.factor, 
                                            attention_dropout=configs.dropout,
                                            output_attention=configs.output_attention,
                                            n_graph=configs.graph_k, n_head=configs.n_heads),
                        configs.d_model,
                        configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        # Decoder
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.dec_embedding = embed_dict[configs.embedding_position](configs.dec_in, configs.d_model, configs.embed, configs.freq, configs.dropout)
            self.decoder = Decoder(
                [
                    DecoderLayer(
                        GraphAttentionLayer(
                            GraphAttention(True, configs.factor, attention_dropout=configs.dropout,
                                          output_attention=False),
                            configs.d_model, configs.n_heads),
                        GraphAttentionLayer(
                            GraphAttention(False, configs.factor, attention_dropout=configs.dropout,
                                          output_attention=False),
                            configs.d_model, configs.n_heads),
                        configs.d_model,
                        configs.d_ff,
                        dropout=configs.dropout,
                        activation=configs.activation,
                    )
                    for l in range(configs.d_layers)
                ],
                norm_layer=torch.nn.LayerNorm(configs.d_model),
                projection=nn.Linear(configs.d_model, configs.c_out, bias=True)
            )
        if self.task_name == 'imputation' or self.task_name == 'anomaly_detection':
            self.projection = nn.Linear(configs.d_model, configs.c_out, bias=True)
        if self.task_name == 'classification':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(configs.d_model * configs.seq_len, configs.num_class)

    def forecast(self, enc_out, x_dec, x_mark_dec):
        dec_out = self.dec_embedding(x_dec, x_mark_dec)
        dec_out = self.decoder(dec_out, enc_out, x_mask=None, cross_mask=None)
        return dec_out

    def imputation(self, enc_out, x_dec, x_mark_dec, mask):
        dec_out = self.projection(enc_out)
        return dec_out

    def anomaly_detection(self, enc_out):
        dec_out = self.projection(enc_out)
        return dec_out

    def classification(self, enc_out, x_mark_enc):
        # Output
        output = self.act(enc_out)  # the output transformer encoder/decoder embeddings don't include non-linearity
        output = self.dropout(output)
        output = output * x_mark_enc.unsqueeze(-1)  # zero-out padding embeddings
        output = output.reshape(output.shape[0], -1)  # (batch_size, seq_length * d_model)
        output = self.projection(output)  # (batch_size, num_classes)
        return output

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        # 1. Embedding
        embed_out = self.enc_embedding(x_enc, None)
        B, L, _ = embed_out.shape
        x_graph = embed_out
        # 2. Construct the global freq pool
        period_info, _ = fft_topk_periods(x_graph, K=self.sample_k)
        if self.training:
            self.freq_pool.update_freq_pool(period_info)
        graphs = self.freq_pool.build_graphs_with_pool(x_graph, 
                                                       self.graph_gcn,
                                                       batch_K=self.batch_k)
        _, graph_fusion = lift_window_graphs_to_token(graphs, self.freq_pool.top_bins, 
                                                      self.freq_pool.res_bins, self.batch_k, L)
        
        enc_out, attns = self.encoder(embed_out, attn_mask=None, graph_fusion=graph_fusion)
        
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(enc_out, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        if self.task_name == 'imputation':
            dec_out = self.imputation(enc_out, x_dec, x_mark_dec, mask)
            return dec_out  # [B, L, D]
        if self.task_name == 'anomaly_detection':
            dec_out = self.anomaly_detection(enc_out)
            return dec_out  # [B, L, D]
        if self.task_name == 'classification':
            dec_out = self.classification(enc_out, x_mark_enc)
            return dec_out  # [B, N]
        return None
