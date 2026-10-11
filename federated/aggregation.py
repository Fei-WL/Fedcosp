"""参数提取、FedAvg 聚合与可选的 FedProx 项。

聚合对象的定义（与 ``FederatedClient`` / ``FederatedServer`` 共用）：

* **参与聚合**：``requires_grad`` 为真的参数，加上 BatchNorm 的 running 统计量
  （``running_mean`` / ``running_var``，它们是 buffer 而不是参数）；
* **不参与聚合**：其余 buffer。这里必须按名字精确挑选，不能“所有浮点 buffer 都要”：
  MOMENT 的 ``patch_embedding.position_embedding.pe`` 就是一个冻结的浮点 buffer，
  一旦被收进状态，每轮都会白白通信几百万个参数；
* 冻结的骨干（``requires_grad=False``）不进入通信内容。

所有状态在返回时都放到 CPU，避免把显存占用带进聚合过程。
"""

import torch

# 只有这两类 buffer 跟着参数一起聚合（BatchNorm 的滑动统计量）
BUFFER_SUFFIXES = ("running_mean", "running_var")


def get_trainable_state(model):
    """提取可聚合状态：``{参数名: CPU 张量}``。"""
    state = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            state[name] = param.detach().cpu().clone()
    for name, buffer in model.named_buffers():
        if name.endswith(BUFFER_SUFFIXES) and buffer.is_floating_point():
            state[name] = buffer.detach().cpu().clone()
    return state


def load_trainable_state(model, state):
    """把聚合后的状态写回模型；只覆盖 ``state`` 里出现的键。"""
    targets = dict(model.named_parameters())
    targets.update(dict(model.named_buffers()))
    missing = sorted(name for name in state if name not in targets)
    if missing:
        raise KeyError("模型里没有这些参数/buffer：%s" % missing)
    with torch.no_grad():
        for name, tensor in state.items():
            target = targets[name]
            if tuple(target.shape) != tuple(tensor.shape):
                raise ValueError("%s 形状不一致：模型 %s，状态 %s"
                                 % (name, tuple(target.shape), tuple(tensor.shape)))
            target.copy_(tensor.to(device=target.device, dtype=target.dtype))


def fedavg(states, num_examples):
    """按样本数加权的参数平均。

    ``num_examples`` 是每个客户端本轮的 TRAIN 样本数；权重和为 0 时直接报错，
    不做静默的等权退化。
    """
    if not states:
        raise ValueError("fedavg 需要至少一个客户端状态")
    if len(states) != len(num_examples):
        raise ValueError("状态数与样本数个数不一致：%d vs %d" % (len(states), len(num_examples)))
    total = float(sum(num_examples))
    if total <= 0:
        raise ValueError("客户端样本数之和为 0，无法加权平均")

    keys = set(states[0])
    for index, state in enumerate(states[1:], start=1):
        if set(state) != keys:
            raise ValueError("第 %d 个客户端的状态键与第一个不一致" % index)

    averaged = {}
    for key in sorted(keys):
        acc = None
        for state, count in zip(states, num_examples):
            term = state[key].to(torch.float64) * (float(count) / total)
            acc = term if acc is None else acc + term
        averaged[key] = acc.to(states[0][key].dtype)
    return averaged


def fedprox_penalty(model, global_state, mu):
    """FedProx 的近端项 ``mu/2 * ||w - w_global||^2``；``mu <= 0`` 时返回 ``None``。"""
    if mu is None or mu <= 0:
        return None
    total = None
    for name, param in model.named_parameters():
        if not param.requires_grad or name not in global_state:
            continue
        reference = global_state[name].to(device=param.device, dtype=param.dtype)
        term = ((param - reference) ** 2).sum()
        total = term if total is None else total + term
    if total is None:
        return None
    return 0.5 * mu * total


def state_distance(state_a, state_b):
    """两个状态之间的 L2 距离，用于自检聚合是否真的改变了参数。"""
    total = 0.0
    for key in sorted(set(state_a) & set(state_b)):
        diff = state_a[key].to(torch.float64) - state_b[key].to(torch.float64)
        total += float((diff ** 2).sum().item())
    return total ** 0.5
