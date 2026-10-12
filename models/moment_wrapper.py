"""MOMENT-1-base 分类包装：冻结的预训练骨干 + 线性共享头。

接入方式与 ``MOMENT_BACKBONE_DECISION.md`` 一致：

    x [B, 1024, 1] -> transpose -> [B, 1, 1024] -> MOMENT embedding [B, D] -> 线性头 [B, K]

约定：

* 骨干以 ``task_name="embedding"`` 加载并**冻结**（``requires_grad=False``），
  因此联邦聚合只会收集线性头的参数，通信量与客户端数无关地保持很小；
* 输入输出协议与已迁移模型一致：``forward(x_enc, x_mark_enc, x_dec, x_mark_dec)`` 返回
  ``logits: [B, K]``，``x_mark_enc`` 是 :func:`federated.model_io.forward_classification`
  传入的 padding_mask，MOMENT 用不到定长窗口的掩码；
* ``momentfm`` 在 ``__init__`` 里才导入，未安装时本模块仍可被 import，
  错误只在真正构造 MOMENT 时抛出。
"""

import torch
import torch.nn as nn


def _extract_embedding(outputs):
    """从 MOMENT 输出里取出 ``[B, D]`` 的 embedding。

    ``momentfm`` 不同版本返回的对象字段不完全一样，这里按已知字段名逐个尝试，
    再退回“取第一个张量”，与本地 fedpaad 参考实现的做法一致。
    """
    names = ("embeddings", "embedding", "last_hidden_state", "encoder_last_hidden_state",
             "hidden_states", "reconstruction")
    value = None
    for name in names:
        candidate = getattr(outputs, name, None)
        if isinstance(candidate, torch.Tensor):
            value = candidate
            break
        if isinstance(outputs, dict) and isinstance(outputs.get(name), torch.Tensor):
            value = outputs[name]
            break
    if value is None:
        if isinstance(outputs, torch.Tensor):
            value = outputs
        elif isinstance(outputs, (tuple, list)):
            value = next((item for item in outputs if isinstance(item, torch.Tensor)), None)
        elif isinstance(outputs, dict):
            value = next((item for item in outputs.values() if isinstance(item, torch.Tensor)), None)
    if value is None:
        raise TypeError("无法从 MOMENT 输出 %r 中取出 embedding" % (type(outputs),))
    if value.dim() == 3:
        return value.mean(dim=1)
    if value.dim() > 3:
        return value.flatten(start_dim=1)
    return value


def _load_pipeline(model_path, seq_len, train_backbone=False):
    """加载 MOMENT embedding pipeline；不训练时整体冻结并切到 eval。

    抽出来给 :class:`Model` 与 :class:`MomentEmbedder` 共用，避免出现第二份 MOMENT 接入代码。
    """
    if not model_path:
        raise ValueError("缺少 MOMENT 权重目录：请在配置的 model.path 里给出")
    try:
        from momentfm import MOMENTPipeline
    except ImportError as exc:  # 只在真正构造 MOMENT 时才需要 momentfm
        raise ImportError("MOMENT 需要 momentfm（建议在带 momentfm 的 conda 环境里运行）：%s"
                          % exc)
    pipeline = MOMENTPipeline.from_pretrained(
        model_path, model_kwargs={"task_name": "embedding", "seq_len": int(seq_len)})
    pipeline.init()
    if not train_backbone:
        for parameter in pipeline.parameters():
            parameter.requires_grad = False
        pipeline.eval()
    return pipeline


def _pipeline_dim(pipeline):
    """取骨干的隐层维度 d_model。"""
    config = getattr(pipeline, "config", None)
    if config is None:
        config = getattr(getattr(pipeline, "model", None), "config", None)
    dim = getattr(config, "d_model", None)
    if dim is None:
        raise ValueError("无法从 MOMENT 配置里取到 d_model，不能确定下游输入维度")
    return int(dim)


class MomentEmbedder(nn.Module):
    """只要表征的 MOMENT 骨干：``x [B, L, C] -> h [B, D]``。

    FedCoSP 的共享投影/私有 adapter 需要投影**前**的特征，所以这里不接任何头。
    """

    def __init__(self, model_path, seq_len, train_backbone=False):
        super(MomentEmbedder, self).__init__()
        self.model_path = model_path
        self.seq_len = int(seq_len)
        self.train_backbone = bool(train_backbone)
        self.backbone = _load_pipeline(model_path, self.seq_len, self.train_backbone)
        self.embedding_dim = _pipeline_dim(self.backbone)

    def train(self, mode=True):
        super(MomentEmbedder, self).train(mode)
        if not self.train_backbone:
            self.backbone.eval()
        return self

    def forward(self, x_enc, mask=None):
        if x_enc.dim() != 3:
            raise ValueError("输入应为 [B, L, C]，实际 %s" % (tuple(x_enc.shape),))
        x = x_enc.transpose(1, 2).contiguous()          # [B, C, L]
        if self.train_backbone:
            return _extract_embedding(self.backbone(x_enc=x))
        with torch.no_grad():
            return _extract_embedding(self.backbone(x_enc=x))


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.num_class = int(configs.num_class)
        self.seq_len = int(configs.seq_len)
        self.n_channels = int(configs.enc_in)
        self.model_path = getattr(configs, "moment_model_path", None)
        self.train_backbone = bool(getattr(configs, "moment_train_backbone", False))

        if not self.model_path:
            raise ValueError("缺少 MOMENT 权重目录：请在配置的 model.path 里给出")
        if self.n_channels != 1:
            raise ValueError("MOMENT 包装目前只支持单通道输入，收到 %d 路" % self.n_channels)

        self.backbone = _load_pipeline(self.model_path, self.seq_len, self.train_backbone)
        self.head = nn.Linear(self._embedding_dim(), self.num_class)

    def _embedding_dim(self):
        """取骨干的隐层维度，用于确定线性头输入。"""
        return _pipeline_dim(self.backbone)

    def train(self, mode=True):
        """冻结骨干时，无论如何都让骨干保持 eval（关闭 dropout）。"""
        super(Model, self).train(mode)
        if not self.train_backbone:
            self.backbone.eval()
        return self

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        if x_enc.dim() != 3:
            raise ValueError("输入应为 [B, L, C]，实际 %s" % (tuple(x_enc.shape),))
        x = x_enc.transpose(1, 2).contiguous()          # [B, C, L]
        if self.train_backbone:
            embedding = _extract_embedding(self.backbone(x_enc=x))
        else:
            with torch.no_grad():
                embedding = _extract_embedding(self.backbone(x_enc=x))
        return self.head(embedding)
