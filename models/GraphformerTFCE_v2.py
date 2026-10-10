import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Decoder, DecoderLayer
from layers.GraphAttentionTFCE_v2 import (
    GraphAttention, GraphAttentionLayer, GraphEncoderV2, GraphEncoderLayer,
)
from layers.Embed import embed_dict


class Model(nn.Module):
    """
    GraphformerTFCE 的 v2 版：仅把 encoder 换成 GraphEncoderV2（修复后的
    SoftPeriodAssigner，避免 S 在初始化时塌缩）。其余结构与原 GraphformerTFCE
    完全一致，原模型文件保持不变。

    新增可选 config（均有默认值，缺省时行为等价于一个不塌缩的 assigner）：
      - assigner_tau:        assigner softmax 温度，默认 1.0
      - assigner_init_scale: assigner fc 权重 xavier gain，默认 0.1
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.use_cl = configs.use_cl
        self.cl_lambda = configs.cl_lambda
        self.bal_lambda = configs.bal_lambda

        self.task_name = configs.task_name
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention

        assigner_tau = getattr(configs, 'assigner_tau', 1.0)
        assigner_init_scale = getattr(configs, 'assigner_init_scale', 0.1)

        # Embedding
        self.enc_embedding = embed_dict[configs.embedding_position](
            configs.enc_in, configs.d_model, configs.embed, configs.freq, configs.dropout)

        # Encoder（唯一改动点：GraphEncoderV2）
        self.encoder = GraphEncoderV2(
            [
                GraphEncoderLayer(
                    GraphAttention(
                        GraphAttentionLayer(False, configs.factor,
                                            attention_dropout=configs.dropout,
                                            output_attention=configs.output_attention,
                                            use_gnn=configs.use_gnn),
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
            norm_layer=torch.nn.LayerNorm(configs.d_model),
            use_gnn=configs.use_gnn,
            use_dynamic=configs.use_dynamic,
            fixed_k=configs.fixed_k,
            assigner_tau=assigner_tau,
            assigner_init_scale=assigner_init_scale,
        )

        self.contrastive_head = nn.Linear(configs.d_model, configs.d_model)

        # Decoder
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.dec_embedding = embed_dict[configs.embedding_position](
                configs.dec_in, configs.d_model, configs.embed, configs.freq, configs.dropout)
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

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        dec_out = self.dec_embedding(x_dec, x_mark_dec)
        dec_out = self.decoder(dec_out, enc_out, x_mask=None, cross_mask=None)
        return dec_out

    def imputation(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask):
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        dec_out = self.projection(enc_out)
        return dec_out

    def anomaly_detection(self, x_enc):
        enc_out = self.enc_embedding(x_enc, None)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        dec_out = self.projection(enc_out)
        return dec_out

    def classification(self, x_enc, x_mark_enc):
        enc_out = self.enc_embedding(x_enc, None)
        enc_out, attns, S, A_lat = self.encoder(enc_out, attn_mask=None)

        output = self.act(enc_out)
        output = self.dropout(output)
        output = output * x_mark_enc.unsqueeze(-1)  # zero-out padding embeddings

        logits_input = output.reshape(output.shape[0], -1)
        logits = self.projection(logits_input)

        feat = output.mean(dim=1)
        feat = self.contrastive_head(feat)
        feat = F.normalize(feat, dim=-1)

        return logits, enc_out, S

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]
        if self.task_name == 'imputation':
            dec_out = self.imputation(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
            return dec_out
        if self.task_name == 'anomaly_detection':
            dec_out = self.anomaly_detection(x_enc)
            return dec_out
        if self.task_name == 'classification':
            dec_out, enc_out, S = self.classification(x_enc, x_mark_enc)
            return dec_out, enc_out, S
        return None
