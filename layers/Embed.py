import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm
import math
import pdb

class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()      # [max_len, d_model]
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)    # [max_len, 1]
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp() # [d_model/2]

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]

class GaussianEmbedding(nn.Module):
    def __init__(self, noise_ratio=0.1, eps=1e-5, mode='timestep'):
        super(GaussianEmbedding, self).__init__()
        self.noise_ratio = noise_ratio
        self.eps = eps
        self.mode = mode
        
    def forward(self, x: torch.tensor):
        if not self.training:
            return x
        if self.mode == 'feature':
            # 按特征维度计算 [Batch, seq_len, hidden_dim] -> [1, 1, hidden_dim]
            feature_std = torch.std(x, dim=[0, -2], keepdim=True) + self.eps
            noise_std = self.noise_ratio * feature_std
            
        elif self.mode == 'global':
            # 全局统一标准差
            global_std = torch.std(x) + self.eps
            noise_std = self.noise_ratio * global_std
            
        elif self.mode == 'sample':
            # 按样本计算 [Batch, seq_len, hidden_dim] -> [Batch, 1, 1]
            sample_std = torch.std(x, dim=[-2, -1], keepdim=True) + self.eps
            noise_std = self.noise_ratio * sample_std
            
        elif self.mode == 'timestep':
            # 按时间步计算 [Batch, seq_len, hidden_dim] -> [1, seq_len, 1]
            timestep_std = torch.std(x, dim=[0, -1], keepdim=True) + self.eps
            noise_std = self.noise_ratio * timestep_std
            
        else:
            raise ValueError(f"Choose from 'feature', 'global', 'sample', 'timestep'")
        
        noise = torch.randn_like(x) * noise_std
        return noise
        
class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model,
                                   kernel_size=3, padding=padding, padding_mode='circular', bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class FixedEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(FixedEmbedding, self).__init__()

        w = torch.zeros(c_in, d_model).float()
        w.require_grad = False

        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)

        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return self.emb(x).detach()


class TemporalEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='fixed', freq='h'):
        super(TemporalEmbedding, self).__init__()

        minute_size = 4
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13

        Embed = FixedEmbedding if embed_type == 'fixed' else nn.Embedding
        if freq == 't':
            self.minute_embed = Embed(minute_size, d_model)
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        self.day_embed = Embed(day_size, d_model)
        self.month_embed = Embed(month_size, d_model)

    def forward(self, x):
        x = x.long()
        minute_x = self.minute_embed(x[:, :, 4]) if hasattr(
            self, 'minute_embed') else 0.
        hour_x = self.hour_embed(x[:, :, 3])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 1])
        month_x = self.month_embed(x[:, :, 0])

        return hour_x + weekday_x + day_x + month_x + minute_x


class TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='timeF', freq='h'):
        super(TimeFeatureEmbedding, self).__init__()

        freq_map = {'h': 4, 't': 5, 's': 6,
                    'm': 1, 'a': 1, 'w': 2, 'd': 3, 'b': 3}
        d_inp = freq_map[freq]
        self.embed = nn.Linear(d_inp, d_model, bias=False)

    def forward(self, x):
        return self.embed(x)


class DataEmbedding(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding, self).__init__()

        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.temporal_embedding = TemporalEmbedding(d_model=d_model, embed_type=embed_type,
                                                    freq=freq) if embed_type != 'timeF' else TimeFeatureEmbedding(
            d_model=d_model, embed_type=embed_type, freq=freq)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        if x_mark is None:
            x = self.value_embedding(x) + self.position_embedding(x)
        else:
            x = self.value_embedding(x) + self.temporal_embedding(x_mark) + self.position_embedding(x)
        return self.dropout(x)


class DataEmbedding_inverted(DataEmbedding):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_inverted, self).__init__(c_in, d_model, embed_type, freq, dropout)
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        x = x.permute(0, 2, 1)
        # x: [Batch Variate Time]
        if x_mark is None:
            x = self.value_embedding(x)
        else:
            x = self.value_embedding(torch.cat([x, x_mark.permute(0, 2, 1)], 1))
        # x: [Batch Variate d_model]
        return self.dropout(x)


class DataEmbedding_wo_pos(DataEmbedding):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_wo_pos, self).__init__(c_in, d_model, embed_type, freq, dropout)

    def forward(self, x, x_mark):
        if x_mark is None:
            x = self.value_embedding(x)
        else:
            x = self.value_embedding(x) + self.temporal_embedding(x_mark)
        return self.dropout(x)


class DataEmbedding_wo_tp(DataEmbedding):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_wo_tp, self).__init__(c_in, d_model, embed_type, freq, dropout)

    def forward(self, x, x_mark):
        if x_mark is None:
            x = self.value_embedding(x)
        else:
            x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x)


class DataEmbedding_wo_tp_pos(DataEmbedding):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_wo_tp_pos, self).__init__(c_in, d_model, embed_type, freq, dropout)

    def forward(self, x, x_mark):
        x = self.value_embedding(x)

        return self.dropout(x)
    
class DataEmbedding_Gaussiaon_pos(DataEmbedding):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1, noise_ratio=0.1, eps=1e-5):
        super(DataEmbedding_Gaussiaon_pos, self).__init__(c_in, d_model, embed_type, freq, dropout)
        self.gaussian_pos = GaussianEmbedding(noise_ratio=noise_ratio, eps=eps)

    def forward(self, x, x_mark):
        if x_mark is None:
            x = self.value_embedding(x)
            x = x + self.gaussian_pos(x)
        else:
            if self.training:
                x = self.value_embedding(x)
                x = x + self.gaussian_pos(x) + self.temporal_embedding(x_mark)
            else:
                x = self.value_embedding(x) + self.temporal_embedding(x_mark)
        return self.dropout(x)

class DataEmbedding_Gaussiaon_tp(DataEmbedding):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1, noise_ratio=0.1, eps=1e-5):
        super(DataEmbedding_Gaussiaon_tp, self).__init__(c_in, d_model, embed_type, freq, dropout)
        self.gaussian_tp = GaussianEmbedding(noise_ratio=noise_ratio, eps=eps)

    def forward(self, x, x_mark):
        if x_mark is None:
            x = self.value_embedding(x) + self.position_embedding(x)
        else:
            if self.training:
                x = self.value_embedding(x)
                x = x + self.position_embedding(x) + self.gaussian_tp(x)
            else:
                x = self.value_embedding(x) + self.position_embedding(x)
            
        return self.dropout(x)

class PatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len, stride, padding, dropout):
        super(PatchEmbedding, self).__init__()
        # Patching
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))

        # Backbone, Input encoding: projection of feature vectors onto a d-dim vector space
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)

        # Positional embedding
        self.position_embedding = PositionalEmbedding(d_model)

        # Residual dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # do patching
        n_vars = x.shape[1]
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        # Input encoding
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x), n_vars

class PatchEmbedding_wo_pos(PatchEmbedding):
    def __init__(self, d_model, patch_len, stride, padding, dropout, noise_ratio=0.1, eps=1e-5):
        super(PatchEmbedding_wo_pos, self).__init__(d_model, patch_len, stride, padding, dropout)
        self.gaussian_pos = GaussianEmbedding(noise_ratio, eps)

    def forward(self, x):
        # do patching
        n_vars = x.shape[1]
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        # Input encoding
        if self.training:
            x = self.value_embedding(x)
            x = x + self.gaussian_pos(x)
        else:
            x = self.value_embedding(x)
        return self.dropout(x), n_vars

class MultiScaleConvFeatureExtractor(nn.Module):
    """
    多尺度瞬态冲击提取器。
    采用四个不同感受野的并行一维卷积，分别捕捉不同频带的机械振动特征。
    """
    def __init__(self, c_in, d_model):
        super(MultiScaleConvFeatureExtractor, self).__init__()
        # 为了保证输出维度 d_model，我们将通道数均分为四份
        sub_dim = d_model // 4
        
        # 感受野为 3：捕捉极高频的微小局部冲击尖峰
        self.conv1 = nn.Conv1d(in_channels=c_in, out_channels=sub_dim, kernel_size=3, padding=1, bias=False)
        # 感受野为 7：捕捉常规宽度的故障冲击波形
        self.conv2 = nn.Conv1d(in_channels=c_in, out_channels=sub_dim, kernel_size=7, padding=3, bias=False)
        # 感受野为 15：捕捉较宽泛的频带弥散与结构共振特征
        self.conv3 = nn.Conv1d(in_channels=c_in, out_channels=sub_dim, kernel_size=15, padding=7, bias=False)
        # 感受野为 31：捕捉低频的转子宏观旋转周期背景
        self.conv4 = nn.Conv1d(in_channels=c_in, out_channels=d_model - 3 * sub_dim, kernel_size=31, padding=15, bias=False)

        self.bn = nn.BatchNorm1d(d_model)
        self.activation = nn.GELU()

    def forward(self, x):
        # x 的初始形状为 (Batch, Length, Channels)
        # PyTorch 的 Conv1d 需要输入形状为 (Batch, Channels, Length)
        x = x.permute(0, 2, 1)
        
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.conv3(x)
        x4 = self.conv4(x)
        
        # 将不同频带的特征在通道维度进行级联
        out = torch.cat([x1, x2, x3, x4], dim=1)
        out = self.bn(out)
        out = self.activation(out)
        
        # 恢复为 Transformer 所需的 (Batch, Length, d_model) 形状
        out = out.permute(0, 2, 1)
        return out


class TimeFrequencyEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int, n_fft: int = 64, hop_length: int = 16):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.F = n_fft // 2 + 1
        
        # 轻量级 2D 卷积网络提取时频图像的局部纹理特征
        self.conv1 = nn.Conv2d(in_channels=c_in, out_channels=16, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(32)
        self.act = nn.GELU()
        
        # 沿时间维度展平后的线性投影映射
        self.proj = nn.Conv1d(in_channels=32 * self.F, out_channels=d_model, kernel_size=1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape
        
        # PyTorch 的 STFT 需要 1D/2D 输入，此处将 Batch 和通道数折叠
        x_flat = x.transpose(1, 2).reshape(B * C, L)
        
        window = torch.hann_window(self.n_fft, device=x.device)
        stft_out = torch.stft(x_flat, n_fft=self.n_fft, hop_length=self.hop_length, 
                              window=window, return_complex=True, center=True)
        
        # 获取幅值谱 X_STFT 并恢复形状为 (B, C, F, T)
        mag = torch.abs(stft_out).view(B, C, self.F, -1)
        
        out = self.act(self.bn1(self.conv1(mag)))
        out = self.act(self.bn2(self.conv2(out)))
        
        # 将频率和通道维度展平，准备映射到 d_model
        out = out.view(B, -1, out.size(-1))
        out = self.proj(out)
        
        # 利用线性插值将 STFT 的时间帧数 T 强制对齐到序列长度 L
        out = F.interpolate(out, size=L, mode='linear', align_corners=False)
        
        return out.transpose(1, 2)


class DataEmbedding_MultiScale(nn.Module):
    """
    完整的多尺度词元嵌入层，替代原有的线性投影 TokenEmbedding。
    """
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_MultiScale, self).__init__()

        self.value_embedding = MultiScaleConvFeatureExtractor(c_in=c_in, d_model=d_model)
        # 此处假设您的 Embed.py 中已经定义了 PositionalEmbedding 类
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark=None):
        # 将多尺度提取的局部物理特征与绝对位置信息相加
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x)


class DataEmbedding_MultiScale_TF(nn.Module):
    """
    完整的多尺度词元嵌入层，替代原有的线性投影 TokenEmbedding。
    """
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_MultiScale_TF, self).__init__()

        self.value_embedding = MultiScaleConvFeatureExtractor(c_in=c_in, d_model=d_model)
        # 此处假设您的 Embed.py 中已经定义了 PositionalEmbedding 类
        self.tf_embedding = TimeFrequencyEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark=None):
        # 将多尺度提取的局部物理特征与绝对位置信息相加
        E = self.value_embedding(x)
        E_tf = self.tf_embedding(x)
        
        # 双域协同：时频特征与多尺度时域特征显式融合
        E_fused = E + E_tf
        
        x_out = E_fused + self.position_embedding(x)
        return self.dropout(x_out)
    
class DataEmbedding_TimeOnly(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_TimeOnly, self).__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark=None):
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x)
    
class DataEmbedding_STFTOnly(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_STFTOnly, self).__init__()
        self.tf_embedding = TimeFrequencyEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark=None):
        x = self.tf_embedding(x) + self.position_embedding(x)
        return self.dropout(x)

embed_dict = {
    "all": DataEmbedding,
    "wo_pos": DataEmbedding_wo_pos,
    "wo_tp": DataEmbedding_wo_tp,
    "wo_tp_pos": DataEmbedding_wo_tp_pos,
    "tp_gaussian": DataEmbedding_Gaussiaon_tp,
    "pos_gaussian": DataEmbedding_Gaussiaon_pos,
    "inverted": DataEmbedding_inverted,
    "patch": PatchEmbedding,
    "time_only": DataEmbedding_TimeOnly,
    "stft_only": DataEmbedding_STFTOnly,
    "multiscale": DataEmbedding_MultiScale,
    "multiscale_tf": DataEmbedding_MultiScale_TF
    # "patch_wo_pos": PatchEmbedding_wo_pos,
}