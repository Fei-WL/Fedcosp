import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, pool=True):
        super().__init__()
        layers = [
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        in_channels = configs.enc_in
        num_class = configs.num_class
        dropout = configs.dropout

        base_channels = max(16, min(64, configs.d_model // 8))
        feature_channels = base_channels * 2
        hidden_dim = max(32, configs.d_model // 2)

        self.features = nn.Sequential(
            nn.Conv1d(
                in_channels,
                base_channels,
                kernel_size=32,
                stride=16,
                padding=24,
                bias=False,
            ),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True),
            ConvBlock(base_channels, base_channels * 2, kernel_size=3),
            ConvBlock(base_channels * 2, feature_channels, kernel_size=3),
            # ConvBlock(feature_channels, feature_channels, kernel_size=3),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(feature_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_class),
        )

    def forward(self, x, x_mark_enc, x_dec, x_mark_dec):
        features = self.features(x.transpose(1, 2))
        return self.classifier(features)
