"""FedCoSP 的 shared / private 状态划分（spec §3.2、§9.2、§9.8）。

这一层的存在只有一个目的：**让"哪些参数会上行聚合"在代码层面是显式的、可审计的**。
基础框架里的 ``get_trainable_state(model)`` 会把**所有**可训练参数收进状态，直接拿它做
FedCoSP 会误把私有 adapter 与本地 fine head 送上服务器（spec §3.2 明令禁止）。所以这里
按模块名做白名单划分：

* ``SHARED_MODULES``：共享投影 $P_s$、共享 coarse head $h_c$（F2 之后还会包含共享 PEFT）；
* ``PRIVATE_MODULES``：私有残差 adapter $A_i$、本地 fine head $h_i$；
* 冻结的骨干不属于任何一侧（``requires_grad=False``，本来就不参与通信）。

任何一侧都没覆盖到的**可训练**参数会直接报错，而不是被静默丢进"共享"或"私有"。
"""

import torch

from federated.aggregation import BUFFER_SUFFIXES

# 模块名前缀 -> 归属。前缀必须能匹配 ``named_parameters()`` 的名字（例如 "coarse_head."）。
SHARED_MODULES = ("shared_projection", "coarse_head")
PRIVATE_MODULES = ("private_adapter", "fine_head")


def _side_of(name):
    """按名字前缀判断归属；未分类返回 ``None``。"""
    for prefix in SHARED_MODULES:
        if name == prefix or name.startswith(prefix + "."):
            return "shared"
    for prefix in PRIVATE_MODULES:
        if name == prefix or name.startswith(prefix + "."):
            return "private"
    return None


def partition(model):
    """返回 ``(shared_keys, private_keys)``，两边都是排序后的键列表。

    参与划分的键 = 可训练参数 + BatchNorm 的 ``running_mean``/``running_var``（与基础
    聚合的口径一致：``*.pt`` 里的 position embedding 之类冻结浮点 buffer 不参与）。
    出现未分类的可训练键时直接报错——这是最危险的静默错误来源。
    """
    shared, private, unclassified = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        side = _side_of(name)
        if side == "shared":
            shared.append(name)
        elif side == "private":
            private.append(name)
        else:
            unclassified.append(name)
    for name, buffer in model.named_buffers():
        if not (name.endswith(BUFFER_SUFFIXES) and buffer.is_floating_point()):
            continue
        side = _side_of(name)
        if side == "shared":
            shared.append(name)
        elif side == "private":
            private.append(name)
        else:
            unclassified.append(name)

    if unclassified:
        raise ValueError(
            "这些可训练参数/buffer 没有归属（既不在 SHARED_MODULES %s 也不在 PRIVATE_MODULES %s）："
            "%s。请显式归类，不要用『所有可训练参数』兜底。"
            % (list(SHARED_MODULES), list(PRIVATE_MODULES), sorted(unclassified)))
    if not shared:
        raise ValueError("共享侧为空：检查模型里是否存在 %s 模块" % list(SHARED_MODULES))
    return sorted(shared), sorted(private)


def _collect(model, keys):
    targets = dict(model.named_parameters())
    targets.update(dict(model.named_buffers()))
    state = {}
    for name in keys:
        if name not in targets:
            raise KeyError("模型里没有 %s" % name)
        state[name] = targets[name].detach().cpu().clone()
    return state


def shared_state(model):
    """共享侧状态（可上行）。"""
    keys, _private = partition(model)
    return _collect(model, keys)


def private_state(model):
    """私有侧状态（**永不上行**，只保存在本地/checkpoint 里）。"""
    _shared, keys = partition(model)
    return _collect(model, keys)


def split_fedcosp_state(model):
    """``(shared, private)`` 一次取两侧，内部只做一次划分检查。"""
    keys, private_keys = partition(model)
    return _collect(model, keys), _collect(model, private_keys)


def _load(model, state, allowed):
    targets = dict(model.named_parameters())
    targets.update(dict(model.named_buffers()))
    outside = sorted(name for name in state if name not in allowed)
    if outside:
        raise ValueError("拒绝写入不属于该侧的状态：%s" % outside)
    missing = sorted(name for name in state if name not in targets)
    if missing:
        raise KeyError("模型里没有这些键：%s" % missing)
    with torch.no_grad():
        for name, tensor in state.items():
            target = targets[name]
            if tuple(target.shape) != tuple(tensor.shape):
                raise ValueError("%s 形状不一致：模型 %s，状态 %s"
                                 % (name, tuple(target.shape), tuple(tensor.shape)))
            target.copy_(tensor.to(device=target.device, dtype=target.dtype))


def load_shared_state(model, state):
    """只把共享状态下发写回；私有状态由客户端自己保留。"""
    keys, _private = partition(model)
    _load(model, state, set(keys))


def load_private_state(model, state):
    """恢复本地私有状态（checkpoint 用；服务器不参与这一步）。"""
    _shared, keys = partition(model)
    _load(model, state, set(keys))


def state_bytes(state):
    """状态占用的字节数：用于审计通信量（spec §9.8）。"""
    total = 0
    for tensor in state.values():
        total += int(tensor.numel()) * int(tensor.element_size())
    return total


def describe(model):
    """人类可读的划分摘要，写进日志/配置便于事后核对。"""
    keys, private_keys = partition(model)
    return {
        "shared_modules": list(SHARED_MODULES),
        "private_modules": list(PRIVATE_MODULES),
        "shared_keys": keys,
        "private_keys": private_keys,
        "shared_params": int(sum(_numel(model, name) for name in keys)),
        "private_params": int(sum(_numel(model, name) for name in private_keys)),
    }


def _numel(model, name):
    targets = dict(model.named_parameters())
    targets.update(dict(model.named_buffers()))
    return targets[name].numel()


def assert_partition_consistent(model):
    """自检：共享与私有键不重叠，且并集恰好覆盖全部可训练键。"""
    keys, private_keys = partition(model)
    overlap = set(keys) & set(private_keys)
    if overlap:
        raise ValueError("同一个键同时出现在两侧：%s" % sorted(overlap))
    trainable = set(name for name, param in model.named_parameters() if param.requires_grad)
    buffers = set(name for name, buffer in model.named_buffers()
                  if name.endswith(BUFFER_SUFFIXES) and buffer.is_floating_point())
    expected = trainable | buffers
    if set(keys) | set(private_keys) != expected:
        raise ValueError("划分没有覆盖全部可训练键：缺 %s"
                         % sorted(expected - (set(keys) | set(private_keys))))
    return True


def clone_to_cpu(state):
    """深拷贝一份 CPU 状态（保存 checkpoint 时避免与在线参数共享存储）。"""
    return dict((name, tensor.detach().cpu().clone()) for name, tensor in state.items())


def state_keys_equal(state_a, state_b):
    return sorted(state_a) == sorted(state_b)


def tensors_allclose(state_a, state_b, atol=0.0):
    """逐键比较两个状态是否一致（自检"私有状态没被改动"用）。"""
    if not state_keys_equal(state_a, state_b):
        return False
    for name in state_a:
        if not torch.allclose(state_a[name].to(torch.float64), state_b[name].to(torch.float64),
                              atol=atol, rtol=0.0):
            return False
    return True
