"""v2 主体模型：小骨干 + 共享投影/coarse head + 私有 adapter/fine head。

模块命名**是一部分接口**：``v2/pipeline.py`` 的 state 划分按前缀
``backbone`` / ``shared_projection`` / ``coarse_head``（共享、会聚合）与
``private_adapter`` / ``fine_head``（私有、永不上行）切分。改名会让划分直接报错（故意的）。

前向：

    h  = backbone(x)                 # 共享主干（v2 里可训练，30k 参数）
    zs = shared_projection(h)        # 共享语义空间，原型库在这个空间
    yc = coarse_head(zs)             # Normal/Fault
    zp = private_adapter([h, zs])    # 私有残差
    yf = fine_head([zs, zp])         # 本地 K_i 类
"""

import torch
import torch.nn as nn


class FedCoSPNet(nn.Module):
    def __init__(self, backbone, backbone_dim, fine_classes, shared_dim=128,
                 private_dim=128, dropout=0.0, detach_fine=False):
        super(FedCoSPNet, self).__init__()
        # detach_fine=True：fine 损失不回传到共享主干/共享投影，共享分支只由共享语义训练。
        # 否则 fine 梯度会把共享主干拉成"本客户端专用特征"，跨来源聚合时互相破坏。
        self.detach_fine = bool(detach_fine)
        self.backbone = backbone
        self.backbone_dim = int(backbone_dim)
        self.fine_classes = int(fine_classes)
        self.shared_dim = int(shared_dim)
        self.private_dim = int(private_dim)
        self.shared_projection = nn.Linear(self.backbone_dim, self.shared_dim)
        self.coarse_head = nn.Linear(self.shared_dim, 2)
        self.private_adapter = nn.Sequential(
            nn.Linear(self.backbone_dim + self.shared_dim, self.private_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=float(dropout)),
            nn.Linear(self.private_dim, self.private_dim),
        )
        self.fine_head = nn.Linear(self.shared_dim + self.private_dim, self.fine_classes)

    def forward(self, x_enc, mask=None):
        if x_enc.dim() != 3:
            raise ValueError("输入应为 [B, L, C]，实际 %s" % (tuple(x_enc.shape),))
        h = self.backbone(x_enc, mask)
        shared = self.shared_projection(h)
        coarse_logits = self.coarse_head(shared)
        h_side = h.detach() if self.detach_fine else h
        shared_side = shared.detach() if self.detach_fine else shared
        private = self.private_adapter(torch.cat([h_side, shared_side], dim=1))
        fine_logits = self.fine_head(torch.cat([shared_side, private], dim=1))
        return {"shared_embedding": shared, "private_embedding": private,
                "coarse_logits": coarse_logits, "fine_logits": fine_logits}

    def embed(self, x_enc, mask=None):
        outputs = self.forward(x_enc, mask)
        return outputs["shared_embedding"], outputs["private_embedding"]

    def train(self, mode=True):
        super(FedCoSPNet, self).train(mode)
        return self
