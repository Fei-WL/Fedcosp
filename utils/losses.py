# This source code is provided for the purposes of scientific reproducibility
# under the following limited license from Element AI Inc. The code is an
# implementation of the N-BEATS model (Oreshkin et al., N-BEATS: Neural basis
# expansion analysis for interpretable time series forecasting,
# https://arxiv.org/abs/1905.10437). The copyright to the source code is
# licensed under the Creative Commons - Attribution-NonCommercial 4.0
# International license (CC BY-NC 4.0):
# https://creativecommons.org/licenses/by-nc/4.0/.  Any commercial use (whether
# for the benefit of third parties or internally in production) requires an
# explicit license. The subject-matter of the N-BEATS model and associated
# materials are the property of Element AI Inc. and may be subject to patent
# protection. No license to patents is granted hereunder (whether express or
# implied). Copyright © 2020 Element AI Inc. All rights reserved.

"""
Loss functions for PyTorch.
"""
import math

import torch as t
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import pdb


def divide_no_nan(a, b):
    """
    a/b where the resulted NaN or Inf are replaced by 0.
    """
    result = a / b
    result[result != result] = .0
    result[result == np.inf] = .0
    return result


class mape_loss(nn.Module):
    def __init__(self):
        super(mape_loss, self).__init__()

    def forward(self, insample: t.Tensor, freq: int,
                forecast: t.Tensor, target: t.Tensor, mask: t.Tensor) -> t.float:
        """
        MAPE loss as defined in: https://en.wikipedia.org/wiki/Mean_absolute_percentage_error

        :param forecast: Forecast values. Shape: batch, time
        :param target: Target values. Shape: batch, time
        :param mask: 0/1 mask. Shape: batch, time
        :return: Loss value
        """
        weights = divide_no_nan(mask, target)
        return t.mean(t.abs((forecast - target) * weights))


class smape_loss(nn.Module):
    def __init__(self):
        super(smape_loss, self).__init__()

    def forward(self, insample: t.Tensor, freq: int,
                forecast: t.Tensor, target: t.Tensor, mask: t.Tensor) -> t.float:
        """
        sMAPE loss as defined in https://robjhyndman.com/hyndsight/smape/ (Makridakis 1993)

        :param forecast: Forecast values. Shape: batch, time
        :param target: Target values. Shape: batch, time
        :param mask: 0/1 mask. Shape: batch, time
        :return: Loss value
        """
        return 200 * t.mean(divide_no_nan(t.abs(forecast - target),
                                          t.abs(forecast.data) + t.abs(target.data)) * mask)


class mase_loss(nn.Module):
    def __init__(self):
        super(mase_loss, self).__init__()

    def forward(self, insample: t.Tensor, freq: int,
                forecast: t.Tensor, target: t.Tensor, mask: t.Tensor) -> t.float:
        """
        MASE loss as defined in "Scaled Errors" https://robjhyndman.com/papers/mase.pdf

        :param insample: Insample values. Shape: batch, time_i
        :param freq: Frequency value
        :param forecast: Forecast values. Shape: batch, time_o
        :param target: Target values. Shape: batch, time_o
        :param mask: 0/1 mask. Shape: batch, time_o
        :return: Loss value
        """
        masep = t.mean(t.abs(insample[:, freq:] - insample[:, :-freq]), dim=1)
        masked_masep_inv = divide_no_nan(mask, masep[:, None])
        return t.mean(t.abs(target - forecast) * masked_masep_inv)


def node_mass_balance_loss_floor(
    S: t.Tensor,
    target_nodes: int = 4,
    sample_weight: float = 1.0,
    batch_weight: float = 0.5,
    eps: float = 1e-8,
) -> t.Tensor:
    """
    熵下限 (entropy-floor) 版抗塌缩正则。

    与 node_mass_balance_loss_kl 的关键区别：
      KL-to-uniform 把“均匀分布”当成唯一最优，会主动把 S 往均匀推 ->
      与 contrastive 抢方向，容易把 S 焊死在均匀态（另一种退化）。
      本版只在节点利用率低于 log(target_nodes) 时惩罚，高于下限即放手，
      从而“只防极端塌缩、不强推均匀”，给 contrastive 留出塑造非均匀
      周期簇结构的空间。

    用 softplus 形式的平滑下限，避免 relu 在恰好触底时梯度为 0 的硬拐点；
    target_nodes 取中等值（如 4）即可，远小于 K，不会逼向均匀。

    Returns: 标量，越大表示越塌缩。
    """
    if S.ndim != 3:
        raise ValueError(f"Expected S with shape (B, L, K), got {tuple(S.shape)}")

    B, L, K = S.shape
    target_nodes = max(2, min(int(target_nodes), K))
    target_entropy = math.log(float(target_nodes))

    mass = S.mean(dim=1)                                   # (B, K)
    mass = mass / mass.sum(dim=-1, keepdim=True).clamp_min(eps)
    sample_entropy = -(mass * mass.clamp_min(eps).log()).sum(dim=-1)   # (B,)
    sample_loss = F.softplus(target_entropy - sample_entropy).mean()

    batch_mass = S.mean(dim=(0, 1))                        # (K,)
    batch_mass = batch_mass / batch_mass.sum().clamp_min(eps)
    batch_entropy = -(batch_mass * batch_mass.clamp_min(eps).log()).sum()
    batch_loss = F.softplus(target_entropy - batch_entropy)

    return sample_weight * sample_loss + batch_weight * batch_loss


def period_cluster_contrastive_loss(
    h: t.Tensor,
    S: t.Tensor,
    tau: float = 0.1,
    min_count: int = 1,
) -> t.Tensor:
    """
    h: (B, L, D)   —— encoder 输出的 token 表征
    S: (B, L, K)   —— soft assignment, token -> K 个周期簇
    tau: 温度系数
    min_count: 若某个簇下 token 太少，可以过滤（可选）

    返回: 一个标量 loss
    """
    B, L, D = h.shape
    _, _, K = S.shape

    # 1) 取 hard label（哪一个周期簇占比最大），用于定义“该 token 属于哪一簇”
    with t.no_grad():
        z_hard = S.argmax(dim=-1)         # (B, L)
        # one-hot，方便做加权平均
        S_hard = F.one_hot(z_hard, num_classes=K).float()  # (B, L, K)
    
    # 2) 计算每个样本的簇原型 c_{b,k}
    #    weights: (B, K, L)
    weights = S_hard.transpose(1, 2)      # (B, K, L)
    #    h: (B, L, D) -> (B, K, D)
    prototypes = t.bmm(weights, h)    # sum over L
    counts = weights.sum(dim=-1, keepdim=True).clamp_min(1.0)  # (B, K, 1)
    prototypes = prototypes / counts      # (B, K, D)

    # 3) 对每个 token，做 "prototype-level" 的 InfoNCE
    losses = []
    for b in range(B):
        h_b = h[b]                        # (L, D)
        z_b = z_hard[b]                   # (L,)
        proto_b = prototypes[b]           # (K, D)

        # 如果你想过滤掉某些簇（比如 min_count > 1），可以这里基于 counts[b] 来做

        # 相似度: token vs 各簇原型
        logits = (h_b @ proto_b.T) / tau  # (L, K)

        # 交叉熵: 让 token 更接近自己所属簇的原型
        loss_b = F.cross_entropy(logits, z_b, reduction="mean")
        losses.append(loss_b)

    return t.stack(losses).mean()

# def period_cluster_contrastive_loss(
#     h: t.Tensor,
#     S: t.Tensor,
#     tau: float = 0.1,
#     sharpen_temp: float = 0.7,
#     alpha: float = 1.0,      # confidence exponent
#     beta: float = 1.0,       # entropy exponent
#     min_mass: float = 1.0,   # NOTE: soft assignment下更像“mass”不是count
#     detach_assign: bool = True,
#     eps: float = 1e-8,
# ) -> t.Tensor:
#     """
#     h: (B, L, D)   encoder token features
#     S: (B, L, K)   soft assignment
#     """

#     B, L, D = h.shape
#     K = S.shape[-1]

#     # 1) cosine-style matching更稳
#     h = F.normalize(h, p=2, dim=-1)

#     # 2) 先用一个稳定版本：PCR分支默认不反向改S，避免早期塌缩
#     S_prob = S.clamp_min(eps)
#     S_ref = S_prob.detach() if detach_assign else S_prob   # (B, L, K)

#     # 3) soft prototypes
#     mass = S_ref.sum(dim=1)                                # (B, K)
#     valid = mass >= min_mass                               # (B, K)

#     proto = t.einsum("blk,bld->bkd", S_ref, h)            # (B, K, D)
#     proto = proto / mass.unsqueeze(-1).clamp_min(eps)
#     proto = F.normalize(proto, p=2, dim=-1)

#     # 4) token -> prototype similarity
#     logits = t.einsum("bld,bkd->blk", h, proto) / tau      # (B, L, K)
#     logits = logits.masked_fill(~valid.unsqueeze(1), -1e4)

#     # 5) soft targets (optional sharpening)
#     target = S_ref.pow(1.0 / sharpen_temp)
#     target = target * valid.unsqueeze(1).float()

#     target_sum = target.sum(dim=-1, keepdim=True)
#     fallback = S_ref / S_ref.sum(dim=-1, keepdim=True).clamp_min(eps)
#     target = t.where(
#         target_sum > eps,
#         target / target_sum.clamp_min(eps),
#         fallback
#     )

#     # 6) soft cross entropy
#     logp = F.log_softmax(logits, dim=-1)
#     per_token_loss = -(target * logp).sum(dim=-1)         # (B, L)

#     # 7) uncertainty-aware token weights
#     conf = S_ref.max(dim=-1).values                       # (B, L)
#     ent = -(S_ref * S_ref.log()).sum(dim=-1) / math.log(K)
#     weight = (conf.clamp_min(eps) ** alpha) * ((1.0 - ent).clamp_min(0.0) ** beta)

#     # 8) normalize weights per sample to stabilize loss scale
#     weight = weight / weight.mean(dim=-1, keepdim=True).clamp_min(eps)

#     loss = (weight * per_token_loss).sum() / weight.sum().clamp_min(eps)
#     return loss


def node_mass_balance_loss_kl(
    S: t.Tensor,
    sample_weight: float = 1.0,
    batch_weight: float = 0.5,
    eps: float = 1e-8,
) -> t.Tensor:
    """
    KL-to-uniform load-balance regularizer for soft assignment S (B, L, K).

    与 relu-entropy-floor 版 (node_mass_balance_loss) 的关键区别：
    该 loss = KL(node_mass || Uniform)，在塌缩时梯度最大、在均匀时趋于 0，
    不存在 hinge 饱和导致的“梯度消失 / loss 卡常数”问题，因此能持续把
    塌缩的 assignment 拉开（解决 loss_bal 恒等于 ln(8)=2.0794 的现象）。

    Returns: 标量。0 表示节点利用已完全均匀；越大表示越塌缩。
    """
    if S.ndim != 3:
        raise ValueError(f"Expected S with shape (B, L, K), got {tuple(S.shape)}")

    B, L, K = S.shape
    log_uniform = math.log(1.0 / float(K))  # = -log K

    # 1) 每个样本的节点质量分布 u_{b,k} = mean_t S_{b,t,k}
    mass = S.mean(dim=1)                                   # (B, K)
    mass = mass / mass.sum(dim=-1, keepdim=True).clamp_min(eps)
    sample_kl = (mass * (mass.clamp_min(eps).log() - log_uniform)).sum(dim=-1).mean()

    # 2) batch 边际利用率：防止所有样本都塌缩到同一个节点索引
    batch_mass = S.mean(dim=(0, 1))                        # (K,)
    batch_mass = batch_mass / batch_mass.sum().clamp_min(eps)
    batch_kl = (batch_mass * (batch_mass.clamp_min(eps).log() - log_uniform)).sum()

    return sample_weight * sample_kl + batch_weight * batch_kl


def period_cluster_contrastive_loss_soft(
    h: t.Tensor,
    S: t.Tensor,
    tau: float = 0.1,
    sharpen_temp: float = 0.7,
    alpha: float = 1.0,        # confidence exponent
    beta: float = 1.0,         # entropy exponent
    min_mass: float = 1.0,
    detach_assign: bool = False,
    detach_h: bool = False,
    eps: float = 1e-8,
) -> t.Tensor:
    """
    Soft-prototype InfoNCE 版周期簇对比 loss。

    与原版 period_cluster_contrastive_loss 的关键区别：
    原版用 S.argmax() + torch.no_grad() 取 hard label，梯度无法回传到 assigner，
    且塌缩时只剩单簇 -> cross_entropy 恒为 0（loss_cl 假性归零）。
    本版用 soft assignment 构造原型与软目标，默认 detach_assign=False，
    使梯度可经 S 回传去塑造 assignment，让对比约束与负载均衡真正协同。

    detach_h（方案2）：构造原型时用 h.detach()。soft-prototype 对比的已知陷阱是
    “改 h 去匹配当前原型”比“改 S 重新分配”容易得多，导致梯度几乎全流向 encoder
    特征 h、assigner 几乎不更新（实测 cl-only 回传到 assigner.fc 的梯度仅 ~1e-3，
    S 卡在近均匀的对称鞍点 loss_cl≈ln(有效节点数)）。detach 原型里的 h 后，
    降低 loss 只能靠调整 S 的分配，从而把梯度逼向 assigner。

    h: (B, L, D) encoder token features
    S: (B, L, K) soft assignment
    """
    B, L, D = h.shape
    K = S.shape[-1]

    # 1) cosine 匹配更稳定
    h = F.normalize(h, p=2, dim=-1)
    h_proto = h.detach() if detach_h else h   # 构造原型用的特征

    S_prob = S.clamp_min(eps)
    S_ref = S_prob.detach() if detach_assign else S_prob   # (B, L, K)

    # 2) soft prototypes（按质量加权）
    mass = S_ref.sum(dim=1)                                # (B, K)
    valid = mass >= min_mass                               # (B, K)

    proto = t.einsum("blk,bld->bkd", S_ref, h_proto)       # (B, K, D)
    proto = proto / mass.unsqueeze(-1).clamp_min(eps)
    proto = F.normalize(proto, p=2, dim=-1)

    # 3) token -> prototype 相似度
    logits = t.einsum("bld,bkd->blk", h, proto) / tau      # (B, L, K)
    logits = logits.masked_fill(~valid.unsqueeze(1), -1e4)

    # 4) soft targets（可选 sharpening），无效簇置零并回退
    target = S_ref.pow(1.0 / sharpen_temp)
    target = target * valid.unsqueeze(1).float()
    target_sum = target.sum(dim=-1, keepdim=True)
    fallback = S_ref / S_ref.sum(dim=-1, keepdim=True).clamp_min(eps)
    target = t.where(target_sum > eps, target / target_sum.clamp_min(eps), fallback)

    # 5) soft cross entropy
    logp = F.log_softmax(logits, dim=-1)
    per_token_loss = -(target * logp).sum(dim=-1)          # (B, L)

    # 6) 不确定性感知的 token 权重
    conf = S_ref.max(dim=-1).values                        # (B, L)
    ent = -(S_ref * S_ref.clamp_min(eps).log()).sum(dim=-1) / math.log(K)
    weight = (conf.clamp_min(eps) ** alpha) * ((1.0 - ent).clamp_min(0.0) ** beta)
    weight = weight / weight.mean(dim=-1, keepdim=True).clamp_min(eps)

    loss = (weight * per_token_loss).sum() / weight.sum().clamp_min(eps)
    return loss


def node_mass_balance_loss(
    S: t.Tensor,
    min_active_nodes: int = 4,
    sample_weight: float = 1.0,
    batch_weight: float = 0.5,
    eps: float = 1e-8,
) -> t.Tensor:
    """
    Anti-collapse regularizer for soft assignment matrix S.

    Args:
        S: (B, L, K) soft assignment probabilities.
        min_active_nodes: target lower bound on the effective number of used nodes.
            This is implemented through an entropy floor of log(min_active_nodes).
        sample_weight: weight of the per-sample entropy-floor term.
        batch_weight: weight of the batch-marginal entropy-floor term.
        eps: numerical stability constant.

    Returns:
        Scalar tensor. Zero means the assignment already uses at least the desired
        number of nodes in entropy sense; positive values penalize collapse.
    """
    if S.ndim != 3:
        raise ValueError(f"Expected S with shape (B, L, K), got {tuple(S.shape)}")

    B, L, K = S.shape
    target_nodes = max(2, min(int(min_active_nodes), K))
    target_entropy = math.log(float(target_nodes))

    # Per-sample node mass distribution: u_{b,k} = 1/L * sum_t S_{b,t,k}
    mass = S.mean(dim=1)  # (B, K)
    mass = mass / mass.sum(dim=-1, keepdim=True).clamp_min(eps)

    sample_entropy = -(mass * mass.clamp_min(eps).log()).sum(dim=-1)  # (B,)
    sample_loss = F.relu(target_entropy - sample_entropy).mean()

    # Batch-marginal utilization: prevents every sample from always collapsing to the same node index.
    batch_mass = mass.mean(dim=0)  # (K,)
    batch_mass = batch_mass / batch_mass.sum().clamp_min(eps)
    batch_entropy = -(batch_mass * batch_mass.clamp_min(eps).log()).sum()
    batch_loss = F.relu(target_entropy - batch_entropy)

    return sample_weight * sample_loss + batch_weight * batch_loss

