import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.block(x)


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        in_channels = configs.enc_in
        num_class = configs.num_class
        dropout = configs.dropout

        base_channels = max(16, min(64, configs.d_model // 4))
        conv_channels = [
            base_channels,
            base_channels * 2,
            configs.d_model,
        ]
        lstm_hidden = max(16, configs.d_model // 2)

        self.conv_reduction = 8
        self.feature_extractor = nn.Sequential(
            ConvBlock(in_channels, conv_channels[0], kernel_size=7, dropout=dropout),
            # ConvBlock(conv_channels[0], conv_channels[1], kernel_size=5, dropout=dropout),
            ConvBlock(conv_channels[0], conv_channels[2], kernel_size=3, dropout=dropout),
        )
        self.lstm = nn.LSTM(
            input_size=conv_channels[2],
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(lstm_hidden * 2),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden * 2, num_class),
        )

    def _downsampled_lengths(self, padding_mask, feature_length):
        if padding_mask is None:
            return None

        lengths = padding_mask.long().sum(dim=1)
        lengths = lengths // self.conv_reduction
        lengths = lengths.clamp(min=1, max=feature_length)
        return lengths

    def forward(self, x, x_mark_enc, x_dec, x_mark_dec):
        features = self.feature_extractor(x.transpose(1, 2)).transpose(1, 2)
        lengths = self._downsampled_lengths(x_mark_enc, features.size(1))

        if lengths is None:
            _, (hidden, _) = self.lstm(features)
        else:
            packed = pack_padded_sequence(
                features,
                lengths.detach().cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            _, (hidden, _) = self.lstm(packed)

        representation = torch.cat([hidden[-2], hidden[-1]], dim=-1)
        return self.classifier(representation)
