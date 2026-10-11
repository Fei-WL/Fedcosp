"""模型侧适配：把已迁移的分类模型统一到联邦训练使用的调用协议。

职责边界：

* 模型本身不改：``models/`` 下的算法结构保持迁移时的样子；
* 输入输出协议差异只在本文件里加一个**显式分支**；
* 模型构造需要的 ``configs`` 属性在本文件集中定义，避免各脚本各写一份默认值。

上游分类模型的统一协议是 ``model(x, x_mark_enc, x_dec, x_mark_dec)``，其中第二个入参
就是 :func:`data_provider.federated_dataset.federated_collate` 产生的 ``padding_mask``。
"""

import importlib
from types import SimpleNamespace

import torch

# 模型读取的 configs 属性全集（对 models/*.py 里所有 `configs.<attr>` 取并集）。
# 取值来源：run.py 的 argparse 默认值 + 上游分类脚本 scripts/classification/ 的实际参数
# （--e_layers 3 --d_model 128 --d_ff 512 --top_k 3 --dropout 0.1 --embedding_position all）。
# 图机制相关的属性（graph_k / use_gnn / use_dynamic / fixed_k / pool_k / sample_k / gcn_* /
# use_cl / cl_lambda / bal_lambda）随 Graphformer 家族一起删除，保留的模型都不再读取它们。
MODEL_CONFIG_DEFAULTS = {
    "task_name": "classification",
    "seq_len": 1024, "label_len": 0, "pred_len": 0,
    "enc_in": 1, "dec_in": 1, "c_out": 2, "num_class": 2,
    "d_model": 128, "n_heads": 8, "e_layers": 3, "d_layers": 1, "d_ff": 512,
    "factor": 1, "dropout": 0.1, "activation": "gelu",
    "embed": "timeF", "embedding_position": "all", "freq": "h",
    "output_attention": False, "distil": True,
    "moving_avg": 25, "top_k": 3, "num_kernels": 6,
    "channel_independence": 1, "decomp_method": "moving_avg", "use_norm": 1,
    "down_sampling_layers": 0, "down_sampling_window": 1, "down_sampling_method": None,
    "seg_len": 6, "modes": 64, "ratio": 0.5,
    "expand": 2, "d_conv": 4,
    "p_hidden_dims": [128, 128], "p_hidden_layers": 2,
    # MOMENT 预训练权重目录；由 models/moment_wrapper.py 读取
    "moment_model_path": None,
}

# 名字与文件不一致的模型：MOMENT 的包装实现在 models/moment_wrapper.py
MODEL_MODULE_ALIASES = {
    "MOMENT": "models.moment_wrapper",
}


def build_model_config(model_cfg, seq_len, channels, num_class):
    """把配置里的 ``model.params`` 叠加到默认值上，返回 ``(configs, unknown_params)``。

    ``seq_len`` / 通道数 / 类别数由数据决定，配置不能覆盖，避免和数据集不一致。
    """
    params = dict(MODEL_CONFIG_DEFAULTS)
    overrides = dict(model_cfg.get("params", {}))
    unknown = sorted(set(overrides) - set(MODEL_CONFIG_DEFAULTS))
    params.update(overrides)
    if model_cfg.get("path"):
        params["moment_model_path"] = model_cfg["path"]
    if model_cfg.get("name") == "MOMENT" and not params.get("moment_model_path"):
        raise ValueError("MOMENT 需要在 model.path 或 model.params.moment_model_path 里给出权重目录")
    params.update({
        "task_name": "classification",
        "seq_len": int(seq_len),
        "label_len": 0,
        "pred_len": 0,
        "enc_in": int(channels),
        "dec_in": int(channels),
        "c_out": int(num_class),
        "num_class": int(num_class),
    })
    return SimpleNamespace(**params), unknown


def load_model_class(model_name):
    """按名字取 ``models/<name>.py`` 里的 ``Model``；别名见 ``MODEL_MODULE_ALIASES``。"""
    module_name = MODEL_MODULE_ALIASES.get(model_name, "models.%s" % model_name)
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ValueError("无法导入模型 %r（模块 %s）：%s" % (model_name, module_name, exc))
    if not hasattr(module, "Model"):
        raise ValueError("%s 里没有 Model 类" % module_name)
    return module.Model


def build_model(model_cfg, seq_len, channels, num_class):
    """按配置构造一个分类模型，返回 ``(model, configs, unknown_params)``。"""
    name = model_cfg.get("name")
    if not name:
        raise ValueError("配置缺少 model.name")
    configs, unknown = build_model_config(model_cfg, seq_len, channels, num_class)
    model = load_model_class(name)(configs).float()
    return model, configs, unknown


def forward_classification(model, x, padding_mask):
    """调用已迁移分类模型并统一返回 ``logits: [B, K]``。

    现有模型的分类分支返回 ``(logits, ...)`` 或直接返回 ``logits``，两种都在这里收敛。
    将来接入输入协议不同的模型（例如 MOMENT embedding），在本函数里加一个显式分支。
    """
    output = model(x, padding_mask, None, None)
    if isinstance(output, (tuple, list)):
        output = output[0]
    if not torch.is_tensor(output) or output.dim() != 2:
        raise ValueError("分类输出应为 [B, K] 张量，实际 %r" % (type(output),))
    return output
