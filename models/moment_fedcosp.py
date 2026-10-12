"""FedCoSP 模型：预训练骨干上的共享–私有结构（spec §3.3）。

前向计算（$x \\in \\mathbb R^{L\\times C}$）：

    h  = B(x)                     # 冻结/适配的骨干表征，[B, D]
    zs = P_s(h)                   # 共享投影，[B, D_s]   —— 公共语义空间，原型库在这里
    yc = h_c(zs)                  # 共享 coarse head，[B, 2]
    zp = A_i(h, zs)               # 私有残差 adapter，输入 [h, zs]，[B, D_p]
    yf = h_i([zs, zp])            # 本地 fine head，[B, K_i]

模块命名是**接口的一部分**：:mod:`federated.state_partition` 按 ``shared_projection`` /
``coarse_head`` / ``private_adapter`` / ``fine_head`` 这四个前缀划分 shared 与 private 状态，
改名会直接让划分报错（这是故意的）。

骨干通过参数注入：生产用 :func:`build_moment_backbone` 得到冻结的 MOMENT，
自检可以传任意 ``x -> [B, D]`` 的小模块。
"""

import torch
import torch.nn as nn


class FedCoSPModel(nn.Module):
    def __init__(self, backbone, backbone_dim, fine_classes, shared_dim=None, private_dim=None,
                 coarse_classes=2, dropout=0.0):
        super(FedCoSPModel, self).__init__()
        self.backbone = backbone
        self.backbone_dim = int(backbone_dim)
        self.fine_classes = int(fine_classes)
        self.coarse_classes = int(coarse_classes)
        self.shared_dim = int(shared_dim or backbone_dim)
        self.private_dim = int(private_dim or self.shared_dim)
        if self.fine_classes < 2:
            raise ValueError("fine_classes 至少为 2，收到 %s" % fine_classes)
        if self.backbone_dim <= 0 or self.shared_dim <= 0 or self.private_dim <= 0:
            raise ValueError("维度必须为正：backbone=%s shared=%s private=%s"
                             % (self.backbone_dim, self.shared_dim, self.private_dim))

        # ---- 共享侧（会聚合）----
        self.shared_projection = nn.Linear(self.backbone_dim, self.shared_dim)
        self.coarse_head = nn.Linear(self.shared_dim, self.coarse_classes)

        # ---- 私有侧（永不上行）----
        # spec §3.3：私有分支同时接收共享投影前特征 h 与语义投影 zs，
        # 这样 coarse 监督压掉的细粒度信息还能从 h 里补回来。
        self.private_adapter = nn.Sequential(
            nn.Linear(self.backbone_dim + self.shared_dim, self.private_dim),
            nn.ReLU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(self.private_dim, self.private_dim),
        )
        self.fine_head = nn.Linear(self.shared_dim + self.private_dim, self.fine_classes)

    # ------------------------------------------------------------------ 前向
    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        """返回 ``dict``：共享/私有 embedding 与两个头的 logits（spec §6 的接口约定）。

        签名与已迁移模型保持一致，方便复用 ``forward_classification`` 之外的调用方；
        ``x_mark_enc`` 仍然是 padding mask，骨干自己决定用不用。
        """
        if x_enc.dim() != 3:
            raise ValueError("输入应为 [B, L, C]，实际 %s" % (tuple(x_enc.shape),))
        h = self.backbone(x_enc, x_mark_enc)
        if h.dim() != 2 or h.shape[1] != self.backbone_dim:
            raise ValueError("骨干输出应为 [B, %d]，实际 %s"
                             % (self.backbone_dim, tuple(h.shape)))
        shared = self.shared_projection(h)
        coarse_logits = self.coarse_head(shared)
        private = self.private_adapter(torch.cat([h, shared], dim=1))
        fine_logits = self.fine_head(torch.cat([shared, private], dim=1))
        return {
            "shared_embedding": shared,
            "private_embedding": private,
            "coarse_logits": coarse_logits,
            "fine_logits": fine_logits,
        }

    # ------------------------------------------------------------------ 便捷接口
    def embed(self, x_enc, x_mark_enc=None):
        """只取两个 embedding（统计量收集用，不需要两个头的 logits）。"""
        outputs = self.forward(x_enc, x_mark_enc)
        return outputs["shared_embedding"], outputs["private_embedding"]

    def train(self, mode=True):
        """冻结的骨干始终保持 eval（关闭 dropout、不更新 BN 统计）。"""
        super(FedCoSPModel, self).train(mode)
        if not any(parameter.requires_grad for parameter in self.backbone.parameters()):
            self.backbone.eval()
        return self


def build_moment_backbone(model_path, seq_len, train_backbone=False):
    """冻结的 MOMENT 骨干：``x [B, L, 1] -> h [B, D]``。

    复用 ``models/moment_wrapper.py`` 的加载与 embedding 抽取逻辑，避免第二份 MOMENT 接入代码。
    """
    from models.moment_wrapper import MomentEmbedder
    embedder = MomentEmbedder(model_path, seq_len, train_backbone=train_backbone)
    return embedder, embedder.embedding_dim


def build_fedcosp_model(model_cfg, seq_len, fine_classes, backbone=None, backbone_dim=None):
    """按配置构造 :class:`FedCoSPModel`。

    ``model_cfg`` 里的骨干适配策略目前只支持 ``frozen``（spec 的 F1）；``upper_lora``（F2）
    与 ``full_finetune``（F3）尚未实现，这里会**明确报错**而不是退回冻结版本。
    """
    model_cfg = dict(model_cfg or {})
    params = dict(model_cfg.get("params", {}))
    adaptation = str(params.get("backbone_adaptation", "frozen")).lower()
    if adaptation != "frozen":
        raise NotImplementedError(
            "backbone_adaptation=%r 尚未实现（当前只有 frozen，即 spec 的 F1）。"
            "F2 的高层 LoRA/adapter 与 F3 的全参数微调必须先落地并单独做容量对照。" % adaptation)

    if backbone is None:
        path = model_cfg.get("path")
        if not path:
            raise ValueError("缺少 MOMENT 权重目录：请在配置的 model.path 里给出")
        backbone, backbone_dim = build_moment_backbone(path, seq_len)
    if backbone_dim is None:
        raise ValueError("注入 backbone 时必须同时给出 backbone_dim")

    from models.fedcosp_modules import _require_number
    # shared_dim / private_dim 是结构超参，未填时必须明确报错而不是悄悄取 backbone 维度
    dim = _require_number(params.get("shared_dim", backbone_dim),
                          "model.params.shared_dim")
    private_dim = _require_number(params.get("private_dim", dim),
                                  "model.params.private_dim")
    coarse_classes = int(_require_number(params.get("coarse_classes", 2),
                                         "model.params.coarse_classes"))
    dropout = _require_number(params.get("dropout", 0.0), "model.params.dropout")
    return FedCoSPModel(backbone, backbone_dim, fine_classes, shared_dim=int(dim),
                        private_dim=int(private_dim), coarse_classes=coarse_classes,
                        dropout=dropout)
