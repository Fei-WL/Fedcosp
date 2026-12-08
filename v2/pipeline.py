"""v2 联邦流程：客户端 / 服务器 / 入口（三种 mode 共用同一份代码）。

三种 mode（消融就是这个开关）：

* ``local_only``：不聚合、无 coarse 损失、无原型项；
* ``shared_only``：聚合共享状态（backbone + shared_projection + coarse_head），无 coarse 损失、
  无原型项；
* ``full``：聚合共享状态 + coarse 损失 + 原型对比项（align / sep / balance）。

三个 mode 用**同一条选模规则**：按 VAL 的 ``client_macro_f1`` 选"全体客户端共用"的最佳轮次，
恢复该轮所有客户端的共享+私有状态，再在 TEST 上评估一次。这修掉了 v1 里 local_only
"逐客户端各选各的轮次"造成的不可比。

上行契约（与 v1 相同、与本地 $K_i$ 无关）：共享状态 + ``fault_slot_sum [M,D]`` +
``fault_slot_count [M]``。私有分支永不上行。

用法::

    python -m v2.pipeline --config configs/v2/balanced_setting2.json --mode full
    python -m v2.pipeline --config ... --mode local_only --rounds 60 --out outputs/v2/xx
"""

import argparse
import copy
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data_provider.federated_data import (build_client_loaders, load_config,  # noqa: E402
                                          resolve_setting_dir)
from data_provider.federated_dataset import load_client_desc  # noqa: E402
from federated.aggregation import fedavg  # noqa: E402
from federated.metrics import (aggregate_client_metrics, binary_metrics,  # noqa: E402
                               multiclass_metrics, per_client_key)
from v2.backbones import build_backbone, convert_norm, count_parameters  # noqa: E402
from v2.model import FedCoSPNet  # noqa: E402
from v2.proto_module import (PrototypeBank, check_stat, class_means,  # noqa: E402
                             prototype_contrastive_loss, slot_stats_from_directions,
                             two_stage_directions)
from v2.motif_module import (PersistentMotifBank, composition_similarity,  # noqa: E402
                             motify_loss, ot_cost, sinkhorn_with_dustbin,
                             slot_stats_from_composition, two_level_decompose)

SHARED_PREFIXES = ("backbone.", "shared_projection.", "coarse_head.", "prototype_head.")
PRIVATE_PREFIXES = ("private_adapter.", "fine_head.")
MODES = ("local_only", "shared_only", "full", "proto_only")
# 模型异构时的骨干配置池（--hetero）：不同宽度/首层核，输出维度统一 128 以便原型可比
HETERO_BACKBONES = ({"width": 16, "first_kernel": 16}, {"width": 24, "first_kernel": 32},
                    {"width": 32, "first_kernel": 48})

STATE_SIDES = {}
SHARE_BN_BUFFERS = True
BN_SUFFIXES = ("running_mean", "running_var", "num_batches_tracked")


def set_share_bn_buffers(value):
    """FedBN 开关：False 时 BN 的 running 统计量留在本地，不参与聚合。"""
    global SHARE_BN_BUFFERS
    SHARE_BN_BUFFERS = bool(value)
    STATE_SIDES.clear()


def state_side(name):
    if name in STATE_SIDES:
        return STATE_SIDES[name]
    if not SHARE_BN_BUFFERS and name.endswith(BN_SUFFIXES):
        STATE_SIDES[name] = "private"
        return "private"
    side = None
    for prefix in SHARED_PREFIXES:
        if name.startswith(prefix):
            side = "shared"
            break
    if side is None:
        for prefix in PRIVATE_PREFIXES:
            if name.startswith(prefix):
                side = "private"
                break
    if side is None:
        raise ValueError("参数 %r 没有归属：检查模块命名与 SHARED/PRIVATE_PREFIXES" % name)
    STATE_SIDES[name] = side
    return side


def split_state(model):
    """返回 ``(shared, private)`` 两个 CPU state dict（含 BN buffer）。"""
    shared, private = {}, {}
    for name, tensor in model.state_dict().items():
        target = shared if state_side(name) == "shared" else private
        target[name] = tensor.detach().cpu().clone()
    return shared, private


def load_state(model, state):
    """只写入给定的键，其它键保持不动（用于只下发共享状态）。

    返回 ``_IncompatibleKeys``，调用方可据此检查 backbone 是否匹配。
    """
    return model.load_state_dict(state, strict=False)


def _shared_names(model):
    return set(name for name, _tensor in split_state(model)[0].items())


def state_bytes(state):
    return int(sum(tensor.numel() * tensor.element_size() for tensor in state.values()))


def set_seed(seed):
    if seed is None:
        return
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def resolve_device(spec):
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


# ---------------------------------------------------------------------------------- 客户端
class Client(object):
    def __init__(self, client_id, model, loaders, device, normal_index, cfg):
        self.client_id = client_id
        self.model = model.to(device)
        self.loaders = loaders
        self.device = device
        self.normal_index = int(normal_index)
        self.num_classes = len(loaders["train"].dataset.class_names)
        self.class_names = loaders["train"].dataset.class_names
        federated = cfg.get("federated", {})
        self.local_epochs = int(federated.get("local_epochs", 1))
        self.max_batches = int(federated.get("max_batches", 0) or 0)
        self.optimizer_name = str(federated.get("optimizer", "adam")).lower()
        self.learning_rate = float(federated.get("learning_rate", 0.001))
        self.weight_decay = float(federated.get("weight_decay", 0.0))
        self.num_examples = len(loaders["train"].dataset)
        self.ce_mask = bool(cfg.get("fedcosp", {}).get("ce_mask", False))
        self.align_weight = float(cfg.get("fedcosp", {}).get("align_loss", 0.0) or 0.0)
        desc = load_client_desc(os.path.dirname(loaders["train"].dataset.inputs_path))
        self.seen_class_ids = desc.get("seen_class_ids") or list(range(self.num_classes))
        motif = cfg.get("fedcosp", {}).get("motif", {})
        self.motif_eps = float(motif.get("eps", 0.05))
        self.motif_ot_iters = int(motif.get("ot_iters", 20))
        self.motif_col_ratio = float(motif.get("col_ratio", 0.8))
        self.motif_lam_rec = float(motif.get("lam_rec", 0.1))
        self.motif_lam_sparse = float(motif.get("lam_sparse", 0.01))
        self.motif_lam_cover = float(motif.get("lam_cover", 0.01))
        self.motif_loss_scale = float(motif.get("loss_scale", 1.0) or 0.0)
        self.cl_local_weight = float(cfg.get("fedcosp", {}).get("cl_local_weight", 0.0) or 0.0)
        self.cl_peer_weight = float(cfg.get("fedcosp", {}).get("cl_peer_weight", 0.0) or 0.0)
        self.cl_tau = float(cfg.get("fedcosp", {}).get("cl_tau", 0.1) or 0.1)
        self.proto_baseline = str(cfg.get("fedcosp", {}).get("proto_baseline", "none")).lower()
        self.proto_weight = float(cfg.get("fedcosp", {}).get("proto_weight", 0.1) or 0.0)
        self.proto_tau = float(cfg.get("fedcosp", {}).get("proto_tau", 0.1) or 0.1)
        self.proto_margin = float(cfg.get("fedcosp", {}).get("proto_margin", 0.0) or 0.0)
        self.proto_alpha = float(cfg.get("fedcosp", {}).get("proto_alpha", 0.25) or 0.25)
        self.fedfa = bool(cfg.get("fedcosp", {}).get("fedfa", False))
        self.fedfa_alpha = float(cfg.get("fedcosp", {}).get("fedfa_alpha", 0.5) or 0.5)
        self.mpc_weight = float(cfg.get("fedcosp", {}).get("mpc_weight", 0.0) or 0.0)
        self.mpc_tau = float(cfg.get("fedcosp", {}).get("mpc_tau", 0.1) or 0.1)
        # Step2: CL-peer 分母屏蔽本地缺失类（缺失类不再作为负样本被排斥）
        self.cl_peer_mask_missing = bool(
            cfg.get("fedcosp", {}).get("cl_peer_mask_missing", False))
        # 训练期 Parent-Anchor 关系约束（Fault 父锚残差方向 + Normal→Fault 父方向一致性）
        self.parent_loss_weight = float(
            cfg.get("fedcosp", {}).get("parent_loss_weight", 0.0) or 0.0)
        # Step2+：visible-class peer-consensus feature consistency（CPDR 式）
        self.consist_weight = float(
            cfg.get("fedcosp", {}).get("consist_weight", 0.0) or 0.0)
        self.consist_enabled = True

    def _optimizer(self):
        parameters = [p for p in self.model.parameters() if p.requires_grad]
        if not parameters:
            raise ValueError("%s 没有可训练参数" % self.client_id)
        if self.optimizer_name == "adam":
            return torch.optim.Adam(parameters, lr=self.learning_rate,
                                    weight_decay=self.weight_decay)
        if self.optimizer_name == "adamw":
            return torch.optim.AdamW(parameters, lr=self.learning_rate,
                                     weight_decay=self.weight_decay)
        if self.optimizer_name == "sgd":
            return torch.optim.SGD(parameters, lr=self.learning_rate, momentum=0.9,
                                   weight_decay=self.weight_decay)
        raise ValueError("不支持的优化器 %r" % self.optimizer_name)

    def _fedsc_loss(self, emb, target, fedsc_rel, fedsc_co, tau=0.05):
        """FedSC 忠实版：RPCL（多正/多负原型 InfoNCE）+ CPDR（特征到一致原型 MSE）。
        参考官方实现 main_fedsc.py / infonce_lcl.py。
        负样本集合包含所有类的 relational prototypes（含本地缺失类），
        这是 FedSC 的原始行为；masked variant 另行实现。
        """
        z = nn.functional.normalize(emb, dim=1)
        rpcl_terms, rpcl_n = [], 0
        for y in target.unique():
            y_int = int(y.item())
            pos_list = fedsc_rel.get(y_int)
            if not pos_list:
                continue
            mask = target == y
            if int(mask.sum()) == 0:
                continue
            pos = torch.stack([v.to(self.device) for v in pos_list], 0).mean(0)
            pos = nn.functional.normalize(pos.unsqueeze(0), dim=1)
            negs = []
            for c, vs in fedsc_rel.items():
                if int(c) == y_int:
                    continue
                negs.extend(vs)
            if not negs:
                continue
            neg = nn.functional.normalize(
                torch.stack([v.to(self.device) for v in negs], 0), dim=1)
            q = z[mask]
            logits = torch.cat([(q @ pos.t()) / tau, (q @ neg.t()) / tau], dim=1)
            labels = torch.zeros(q.size(0), dtype=torch.long, device=self.device)
            rpcl_terms.append(nn.functional.cross_entropy(logits, labels))
            rpcl_n += q.size(0)
        rpcl = (sum(rpcl_terms) / max(1, len(rpcl_terms))) if rpcl_terms else None
        cpdr = None
        if fedsc_co:
            co_target = torch.zeros_like(emb)
            co_valid = torch.zeros(target.size(0), dtype=torch.bool, device=self.device)
            for y in target.unique():
                y_int = int(y.item())
                if y_int in fedsc_co:
                    m = target == y
                    co_target[m] = fedsc_co[y_int].to(self.device)
                    co_valid[m] = True
            if bool(co_valid.any()):
                cpdr = nn.functional.mse_loss(emb[co_valid], co_target[co_valid])
        return rpcl, cpdr

    def train_round(self, weights, use_coarse, bank, reference_shared=None,
                    fedprox_mu=0.0, motif_bank=None, align_protos=None,
                    local_protos=None, peer_protos=None, global_protos=None,
                    style_stats=None, fedsc_rel=None, fedsc_co=None):
        self.model.train()
        optimizer = self._optimizer()
        reference = None
        if fedprox_mu > 0 and reference_shared is not None:
            reference = dict((name, tensor.to(self.device))
                             for name, tensor in reference_shared.items()
                             if name in _shared_names(self.model))
        totals = {"loss": 0.0, "fine": 0.0, "coarse": 0.0, "pem": 0.0, "motif": 0.0}
        seen, pem_batches, pem_skipped = 0, 0, 0
        motif_batches = 0
        align_mat = None
        if align_protos and self.align_weight > 0:
            proto_dim = int(getattr(self.model, "prototype_dim", self.model.shared_dim))
            align_mat = torch.zeros(self.num_classes, proto_dim, device=self.device)
            for cls, vec in align_protos.items():
                if 0 <= int(cls) < self.num_classes:
                    align_mat[int(cls)] = vec.to(self.device)
            align_mat = nn.functional.normalize(align_mat, dim=1)
        cl_mats = {}
        for _name, _protos, _w in (("cl_local", local_protos, self.cl_local_weight),
                                   ("cl_peer", peer_protos, self.cl_peer_weight)):
            if not _protos or _w <= 0:
                continue
            proto_dim = int(getattr(self.model, "prototype_dim", self.model.shared_dim))
            mat = torch.zeros(self.num_classes, proto_dim, device=self.device)
            valid = torch.zeros(self.num_classes, dtype=torch.bool, device=self.device)
            for cls, vec in _protos.items():
                if 0 <= int(cls) < self.num_classes:
                    mat[int(cls)] = vec.to(self.device)
                    valid[int(cls)] = True
            cl_mats[_name] = (nn.functional.normalize(mat, dim=1), valid, float(_w))
        mpc_mat, mpc_rows = None, {}
        if peer_protos and self.mpc_weight > 0:
            proto_dim = int(getattr(self.model, "prototype_dim", self.model.shared_dim))
            rows, vecs = [], []
            for cls, vec in peer_protos.items():
                if 0 <= int(cls) < self.num_classes:
                    mpc_rows[int(cls)] = len(rows)
                    rows.append(int(cls))
                    vecs.append(vec.to(self.device))
            if len(rows) >= 2:
                mpc_mat = nn.functional.normalize(torch.stack(vecs, 0), dim=1)
        consist_mat = None
        if self.consist_weight > 0 and self.consist_enabled and peer_protos:
            proto_dim = int(getattr(self.model, "prototype_dim", self.model.shared_dim))
            consist_mat = torch.zeros(self.num_classes, proto_dim, device=self.device)
            consist_valid = torch.zeros(self.num_classes, dtype=torch.bool, device=self.device)
            for c, vec in peer_protos.items():
                if 0 <= int(c) < self.num_classes:
                    consist_mat[int(c)] = vec.to(self.device)
                    consist_valid[int(c)] = True
            consist_mat = nn.functional.normalize(consist_mat, dim=1)
        proto_mat, proto_valid, proto_w = None, None, 0.0
        if (global_protos and self.proto_baseline != "none"
                and self.proto_baseline != "fedsc_faithful" and self.proto_weight > 0):
            proto_dim = int(getattr(self.model, "prototype_dim", self.model.shared_dim))
            proto_mat = torch.zeros(self.num_classes, proto_dim, device=self.device)
            proto_valid = torch.zeros(self.num_classes, dtype=torch.bool, device=self.device)
            for cls, vec in global_protos.items():
                if 0 <= int(cls) < self.num_classes:
                    proto_mat[int(cls)] = vec.to(self.device)
                    proto_valid[int(cls)] = True
            proto_mat = nn.functional.normalize(proto_mat, dim=1)
            proto_w = float(self.proto_weight)
        style_sum, style_sq, style_n = 0.0, 0.0, 0.0
        proto_sums = torch.zeros(self.num_classes,
                                 int(getattr(self.model, "prototype_dim", self.model.shared_dim)),
                                 device=self.device)
        proto_counts = torch.zeros(self.num_classes, device=self.device)
        for _epoch in range(self.local_epochs):
            for step, batch in enumerate(self.loaders["train"]):
                if self.max_batches and step >= self.max_batches:
                    break
                x, local_y, semantic_y, mask = batch
                x = x.to(self.device, non_blocking=True)
                mask = mask.to(self.device, non_blocking=True)
                target = local_y.reshape(-1).long().to(self.device)
                coarse_target = semantic_y.reshape(-1).long().to(self.device)

                # FedFA 风格的输入级 style 混合（近似：在信号空间混合均值/方差）
                if self.fedfa and style_stats is not None:
                    with torch.no_grad():
                        mu_l = x.mean()
                        var_l = x.var(unbiased=False)
                        style_sum += float(mu_l) * x.shape[0]
                        style_sq += float(var_l + mu_l * mu_l) * x.shape[0]
                        style_n += x.shape[0]
                        mu_g = float(style_stats.get("mean", float(mu_l)))
                        var_g = float(style_stats.get("var", float(var_l)))
                        lam = float(np.random.beta(self.fedfa_alpha, self.fedfa_alpha))
                        mu_mix = lam * float(mu_l) + (1.0 - lam) * mu_g
                        var_mix = lam * float(var_l) + (1.0 - lam) * var_g
                        x = ((x - mu_l) / torch.sqrt(var_l + 1e-8)
                             * torch.sqrt(torch.tensor(var_mix, device=x.device) + 1e-8)
                             + mu_mix)
                else:
                    with torch.no_grad():
                        style_sum += float(x.mean()) * x.shape[0]
                        style_sq += float(x.var(unbiased=False) + x.mean() ** 2) * x.shape[0]
                        style_n += x.shape[0]
                optimizer.zero_grad()
                outputs = self.model(x, mask)
                fine_logits = outputs["fine_logits"]
                if self.ce_mask:
                    allowed = torch.full_like(fine_logits, -1e9)
                    allowed[:, self.seen_class_ids] = 0.0
                    fine_logits = fine_logits + allowed
                loss = nn.functional.cross_entropy(fine_logits, target)
                totals["fine"] += float(loss.detach().item()) * int(target.shape[0])
                if self.proto_baseline == "fedsc_faithful" and fedsc_rel and fedsc_co:
                    emb_fs = outputs.get("prototype_embedding", outputs["shared_embedding"])
                    rpcl, cpdr = self._fedsc_loss(emb_fs, target, fedsc_rel, fedsc_co)
                    if rpcl is not None:
                        loss = loss + rpcl
                        totals["fedsc_rpcl"] = totals.get("fedsc_rpcl", 0.0) + float(
                            rpcl.detach().item()) * int(target.shape[0])
                    if cpdr is not None:
                        loss = loss + cpdr
                        totals["fedsc_cpdr"] = totals.get("fedsc_cpdr", 0.0) + float(
                            cpdr.detach().item()) * int(target.shape[0])
                if align_mat is not None:
                    emb = outputs.get("prototype_embedding", outputs["shared_embedding"])
                    emb = nn.functional.normalize(emb, dim=1)
                    cos = (emb * align_mat[target]).sum(dim=1)
                    align_loss = 0.5 * self.align_weight * (1.0 - cos).mean()
                    loss = loss + align_loss
                    totals["align"] = totals.get("align", 0.0) + float(
                        (1.0 - cos).mean().detach().item()) * int(target.shape[0])
                for cl_name, (cl_mat, cl_valid, cl_w) in cl_mats.items():
                    emb_cl = outputs.get("prototype_embedding", outputs["shared_embedding"])
                    emb_cl = nn.functional.normalize(emb_cl, dim=1)
                    if cl_name == "cl_peer" and self.cl_peer_mask_missing:
                        visible = torch.zeros(self.num_classes, dtype=torch.bool,
                                               device=self.device)
                        for _c in self.seen_class_ids:
                            if 0 <= int(_c) < self.num_classes:
                                visible[int(_c)] = True
                        cl_valid = cl_valid & visible
                    cl_logits = emb_cl @ cl_mat.t() / self.cl_tau
                    cl_logits = cl_logits.masked_fill(~cl_valid.unsqueeze(0), -1e9)
                    row_ok = cl_valid[target]
                    if not bool(row_ok.any()):
                        continue
                    cl_loss = nn.functional.cross_entropy(cl_logits[row_ok], target[row_ok])
                    loss = loss + cl_w * cl_loss
                    totals[cl_name] = totals.get(cl_name, 0.0) + float(
                        cl_loss.detach().item()) * int(row_ok.sum())

                if self.parent_loss_weight > 0 and peer_protos:
                    # Current-batch embeddings, not detached previous-round prototypes.
                    emb_p = nn.functional.normalize(
                        outputs.get("prototype_embedding", outputs["shared_embedding"]),
                        dim=1)
                    local_means = {}
                    for c in target.unique():
                        ci = int(c.item())
                        local_means[ci] = emb_p[target == c].mean(0)
                    n_idx = int(self.normal_index)
                    shared_p = [c for c in local_means if c in peer_protos and c != n_idx]
                    local_fault = [c for c in local_means if c != n_idx]
                    peer_fault = [c for c in peer_protos if int(c) != n_idx]
                    if shared_p and local_fault and peer_fault:
                        pFl = torch.stack([local_means[c] for c in local_fault]).mean(0)
                        pFp = torch.stack([peer_protos[c].to(self.device) for c in peer_fault]).mean(0)
                        dl = nn.functional.normalize(
                            torch.stack([local_means[c] for c in shared_p]) - pFl, dim=1)
                        dp = nn.functional.normalize(
                            torch.stack([peer_protos[c].to(self.device) for c in shared_p]) - pFp,
                            dim=1)
                        parent_batch = (1.0 - (dl * dp).sum(dim=1)).mean()
                        if n_idx in local_means and n_idx in peer_protos:
                            pNl = local_means[n_idx]
                            pNp = peer_protos[n_idx].to(self.device)
                            dNl = nn.functional.normalize((pFl - pNl).unsqueeze(0), dim=1)
                            dNp = nn.functional.normalize((pFp - pNp).unsqueeze(0), dim=1)
                            parent_batch = parent_batch + (1.0 - (dNl * dNp).sum(dim=1).mean())
                        loss = loss + self.parent_loss_weight * parent_batch
                        totals["parent"] = totals.get("parent", 0.0) + float(
                            parent_batch.detach().item()) * int(target.shape[0])

                if consist_mat is not None:
                    z_c = nn.functional.normalize(
                        outputs.get("prototype_embedding", outputs["shared_embedding"]), dim=1)
                    rows_c = consist_valid[target]
                    if bool(rows_c.any()):
                        cos_c = (z_c * consist_mat[target]).sum(dim=1)
                        consist_loss = (1.0 - cos_c[rows_c]).mean()
                        loss = loss + self.consist_weight * consist_loss
                        totals["consist"] = totals.get("consist", 0.0) + float(
                            consist_loss.detach().item()) * int(rows_c.sum())

                if use_coarse and weights["coarse"] > 0:
                    coarse_loss = nn.functional.cross_entropy(outputs["coarse_logits"],
                                                              coarse_target)
                    loss = loss + float(weights["coarse"]) * coarse_loss
                    totals["coarse"] += float(coarse_loss.detach().item()) * int(target.shape[0])

                if bank is not None:
                    # 注意：这里**不能** detach，原型项必须能把梯度传回共享投影/骨干
                    proto_embedding = outputs.get("prototype_embedding",
                                                  outputs["shared_embedding"])
                    means, ids, counts = class_means(proto_embedding, target,
                                                     self.num_classes)
                    fault_rows = [row for row, cid in enumerate(ids)
                                  if int(cid) != self.normal_index]
                    normal_present = int(self.normal_index) in ids
                    if normal_present and len(fault_rows) >= 2:
                        try:
                            directions, _fids, fault_counts, _info = two_stage_directions(
                                means, ids, counts, self.normal_index, fault_center=True)
                            pem, _parts = prototype_contrastive_loss(
                                directions, fault_counts, bank,
                                lam_align=weights["align"], lam_sep=weights["sep"],
                                lam_balance=weights["balance"])
                            loss = loss + pem
                            pem_batches += 1
                            totals["pem"] += float(pem.detach().item())
                        except ValueError:
                            pem_skipped += 1
                    else:
                        pem_skipped += 1

                if motif_bank is not None:
                    embedding = outputs.get("prototype_embedding",
                                            outputs["shared_embedding"])
                    means, ids, counts = class_means(embedding, target,
                                                     self.num_classes)
                    decomp = two_level_decompose(means, ids, counts,
                                                 self.normal_index)
                    if decomp is not None:
                        cost = ot_cost(decomp["residual"], motif_bank.slots)
                        composition = sinkhorn_with_dustbin(
                            cost, col_ratio=self.motif_col_ratio,
                            eps=self.motif_eps,
                            iters=self.motif_ot_iters).detach()
                        motif_loss, _motif_parts = motify_loss(
                            decomp, motif_bank, composition,
                            lam_rec=self.motif_lam_rec,
                            lam_sparse=self.motif_lam_sparse,
                            lam_cover=self.motif_lam_cover)
                        if self.motif_loss_scale > 0:
                            loss = loss + self.motif_loss_scale * motif_loss
                            totals["motif"] += float(motif_loss.detach().item())
                        motif_batches += 1

                if mpc_mat is not None:
                    emb_m = nn.functional.normalize(
                        outputs.get("prototype_embedding", outputs["shared_embedding"]), dim=1)
                    mpc_losses = []
                    for c in torch.unique(target).tolist():
                        c = int(c)
                        if c not in mpc_rows:
                            continue
                        pos_m = target == c
                        if int(pos_m.sum()) < 2:
                            continue
                        logits_m = emb_m[pos_m] @ mpc_mat.t() / self.mpc_tau
                        mpc_losses.append(nn.functional.cross_entropy(
                            logits_m, torch.full((int(pos_m.sum()),), mpc_rows[c],
                                                 dtype=torch.long, device=self.device)))
                    if mpc_losses:
                        mpc_loss = torch.stack(mpc_losses).mean()
                        loss = loss + self.mpc_weight * mpc_loss
                        totals["mpc"] = totals.get("mpc", 0.0) + float(mpc_loss.detach().item())

                emb_p = outputs.get("prototype_embedding", outputs["shared_embedding"])
                with torch.no_grad():
                    proto_sums.index_add_(0, target, emb_p.detach())
                    proto_counts.index_add_(0, target, torch.ones_like(target, dtype=torch.float32))
                if proto_mat is not None:
                    z = nn.functional.normalize(emb_p, dim=1)
                    rows = proto_valid[target]
                    if bool(rows.any()):
                        mode_p = self.proto_baseline
                        if mode_p in ("fedproto", "fedgp"):
                            cos = (z * proto_mat[target]).sum(dim=1)
                            proto_loss = (1.0 - cos[rows]).mean()
                        elif mode_p == "fedmr":
                            raise NotImplementedError(
                                "FedMR prototype/manifold loss is not implemented; "
                                "refusing to silently train it as proto_loss=0.")
                        elif mode_p == "fedtgp":
                            logits_p = z @ proto_mat.t() / self.proto_tau
                            pos = nn.functional.one_hot(target, self.num_classes).bool()
                            pos = pos & proto_valid.unsqueeze(0)
                            logits_p = logits_p - self.proto_margin * pos.float()
                            logits_p = logits_p.masked_fill(~proto_valid.unsqueeze(0), -1e9)
                            proto_loss = nn.functional.cross_entropy(logits_p[rows], target[rows])
                        elif mode_p == "fedsc":
                            logits_p = z @ proto_mat.t() / self.proto_tau
                            logits_p = logits_p.masked_fill(~proto_valid.unsqueeze(0), -1e9)
                            proto_loss = nn.functional.cross_entropy(logits_p[rows], target[rows])
                        elif mode_p == "fedplvm":
                            cos = (z @ proto_mat.t()).clamp(min=0.0, max=1.0)
                            s_alpha = cos.pow(self.proto_alpha)
                            s_alpha = s_alpha.masked_fill(~proto_valid.unsqueeze(0), -1e9)
                            exp_s = torch.exp(s_alpha / self.proto_tau)
                            pos = nn.functional.one_hot(target, self.num_classes).bool()
                            pos = pos & proto_valid.unsqueeze(0)
                            num = (exp_s * pos.float()).sum(dim=1).clamp_min(1e-8)
                            den = (exp_s * proto_valid.unsqueeze(0).float()).sum(dim=1).clamp_min(1e-8)
                            proto_loss = (-torch.log(num[rows] / den[rows])).mean()
                        else:
                            proto_loss = loss.new_zeros(())
                        loss = loss + proto_w * proto_loss
                        totals["proto"] = totals.get("proto", 0.0) + float(
                            proto_loss.detach().item()) * int(rows.sum())

                if reference is not None:
                    distance = loss.new_zeros(())
                    for name, parameter in self.model.named_parameters():
                        if name in reference:
                            distance = distance + ((parameter - reference[name]) ** 2).sum()
                    loss = loss + 0.5 * float(fedprox_mu) * distance

                loss.backward()
                optimizer.step()
                totals["loss"] += float(loss.detach().item()) * int(target.shape[0])
                seen += int(target.shape[0])
        if seen == 0:
            raise RuntimeError("%s 本轮没有训练样本" % self.client_id)
        return {"client_id": self.client_id, "num_examples": self.num_examples,
                "trained_samples": seen, "pem_batches": pem_batches,
                "pem_skipped": pem_skipped, "motif_batches": motif_batches,
                "loss": totals["loss"] / seen, "fine": totals["fine"] / seen,
                "coarse": totals["coarse"] / seen,
                "pem": totals["pem"] / max(1, pem_batches),
                "motif": totals["motif"] / max(1, motif_batches),
                "proto": totals.get("proto", 0.0) / max(1, seen),
                "parent": totals.get("parent", 0.0) / max(1, seen),
                "fedsc_rpcl": totals.get("fedsc_rpcl", 0.0) / max(1, seen),
                "fedsc_cpdr": totals.get("fedsc_cpdr", 0.0) / max(1, seen),
                "consist": totals.get("consist", 0.0) / max(1, seen),
                "class_sums": proto_sums.detach().cpu(),
                "class_counts": proto_counts.detach().cpu(),
                "style_mean": style_sum / max(1, style_n),
                "style_var": max(0.0, style_sq / max(1, style_n) - (style_sum / max(1, style_n)) ** 2)}

    @torch.no_grad()
    def collect_stats(self, bank):
        """一次无梯度遍历，返回固定形状的上行统计量。"""
        self.model.eval()
        proto_dim = getattr(self.model, "prototype_dim", self.model.shared_dim)
        sums = torch.zeros(self.num_classes, proto_dim, device=self.device)
        counts = torch.zeros(self.num_classes, device=self.device)
        for step, batch in enumerate(self.loaders["train"]):
            if self.max_batches and step >= self.max_batches:
                break
            x, local_y, _semantic_y, mask = batch
            x = x.to(self.device, non_blocking=True)
            mask = mask.to(self.device, non_blocking=True)
            if hasattr(self.model, "embed_prototype"):
                shared = self.model.embed_prototype(x, mask)
            else:
                shared, _private = self.model.embed(x, mask)
            labels = local_y.reshape(-1).long().to(self.device)
            sums.index_add_(0, labels, shared.detach())
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float32))
        present = [index for index in range(self.num_classes) if float(counts[index]) > 0]
        means = torch.stack([sums[index] / counts[index] for index in present], dim=0)
        directions, _ids, fault_counts, _info = two_stage_directions(
            means, present, torch.stack([counts[index] for index in present]),
            self.normal_index, fault_center=True)
        stats = slot_stats_from_directions(directions, fault_counts, bank)
        check_stat(stats, bank)
        return stats

    @torch.no_grad()
    def collect_motif_stats(self, motif_bank):
        """无梯度遍历 TRAIN，返回 motif 槽位统计与组内组合权重（上行包）。"""
        self.model.eval()
        proto_dim = getattr(self.model, "prototype_dim", self.model.shared_dim)
        sums = torch.zeros(self.num_classes, proto_dim, device=self.device)
        counts = torch.zeros(self.num_classes, device=self.device)
        for step, batch in enumerate(self.loaders["train"]):
            if self.max_batches and step >= self.max_batches:
                break
            x, local_y, _semantic_y, mask = batch
            x = x.to(self.device, non_blocking=True)
            mask = mask.to(self.device, non_blocking=True)
            if hasattr(self.model, "embed_prototype"):
                shared = self.model.embed_prototype(x, mask)
            else:
                shared, _private = self.model.embed(x, mask)
            labels = local_y.reshape(-1).long().to(self.device)
            sums.index_add_(0, labels, shared.detach())
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float32))
        present = [index for index in range(self.num_classes) if float(counts[index]) > 0]
        if len(present) < 3:
            return None
        means = torch.stack([sums[index] / counts[index] for index in present], dim=0)
        decomp = two_level_decompose(means, present,
                                     torch.stack([counts[index] for index in present]),
                                     self.normal_index)
        if decomp is None:
            return None
        cost = ot_cost(decomp["residual"], motif_bank.slots)
        composition = sinkhorn_with_dustbin(
            cost, col_ratio=self.motif_col_ratio, eps=self.motif_eps,
            iters=self.motif_ot_iters)
        stats = slot_stats_from_composition(decomp["residual"], composition,
                                            decomp["fault_counts"])
        return {"dirs": stats["dirs"].detach().cpu(),
                "mass": stats["mass"].detach().cpu(),
                "kappa": stats["kappa"].detach().cpu(),
                "composition": composition.detach().cpu(),
                "fault_ids": decomp["fault_ids"],
                "normal": decomp["normal"].detach().cpu(),
                "d": decomp["d"].detach().cpu(),
                "gamma": decomp["gamma"].detach().cpu()}

    @torch.no_grad()
    def collect_class_means(self):
        """一次无梯度遍历 TRAIN，返回 (类均值 dict, 类计数 dict)，供服务器构造 peer 原型。"""
        self.model.eval()
        proto_dim = int(getattr(self.model, "prototype_dim", self.model.shared_dim))
        sums = torch.zeros(self.num_classes, proto_dim, device=self.device)
        counts = torch.zeros(self.num_classes, device=self.device)
        for step, batch in enumerate(self.loaders["train"]):
            if self.max_batches and step >= self.max_batches:
                break
            x, local_y, _semantic_y, mask = batch
            x = x.to(self.device, non_blocking=True)
            mask = mask.to(self.device, non_blocking=True)
            if hasattr(self.model, "embed_prototype"):
                shared = self.model.embed_prototype(x, mask)
            else:
                shared, _private = self.model.embed(x, mask)
            labels = local_y.reshape(-1).long().to(self.device)
            sums.index_add_(0, labels, shared.detach())
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float32))
        present = [c for c in range(self.num_classes) if float(counts[c]) > 0]
        if not present:
            return None
        means = {c: (sums[c] / counts[c]).cpu() for c in present}
        cnts = {c: int(counts[c].item()) for c in present}
        return means, cnts

    @torch.no_grad()
    def evaluate(self, split):
        self.model.eval()
        fine_labels, fine_probabilities = [], []
        coarse_labels, coarse_probabilities = [], []
        total_loss, total = 0.0, 0
        for batch in self.loaders[split]:
            x, local_y, semantic_y, mask = batch
            x = x.to(self.device, non_blocking=True)
            mask = mask.to(self.device, non_blocking=True)
            target = local_y.reshape(-1).long().to(self.device)
            outputs = self.model(x, mask)
            loss = nn.functional.cross_entropy(outputs["fine_logits"], target)
            total_loss += float(loss.detach().item()) * int(target.shape[0])
            total += int(target.shape[0])
            fine_labels.append(target.detach().cpu().numpy())
            fine_probabilities.append(torch.softmax(outputs["fine_logits"], dim=1)
                                      .detach().cpu().numpy())
            coarse_labels.append(semantic_y.reshape(-1).long().numpy())
            coarse_probabilities.append(torch.softmax(outputs["coarse_logits"], dim=1)[:, 1]
                                        .detach().cpu().numpy())
        fine = multiclass_metrics(np.concatenate(fine_labels),
                                  np.concatenate(fine_probabilities),
                                  class_names=self.class_names)
        coarse = binary_metrics(np.concatenate(coarse_labels),
                                np.concatenate(coarse_probabilities))
        fine["loss"] = total_loss / max(1, total)
        return {"metrics": fine, "coarse": coarse}


# ---------------------------------------------------------------------------------- 服务器
class Server(object):
    def __init__(self, clients, cfg, banks, group_of, log, motif_bank=None,
                 bn_group_of=None):
        self.clients = clients
        self.cfg = cfg
        # banks: {group_id: PrototypeBank}；group_of: {client_id: group_id}
        self.banks = banks
        self.motif_bank = motif_bank
        self.motif_random = bool(cfg.get("fedcosp", {}).get("motif", {}).get("random", False))
        self.peer_protos = {}
        self.local_protos = {}
        self.proto_baseline = str(cfg.get("fedcosp", {}).get("proto_baseline", "none")).lower()
        self.proto_momentum = float(cfg.get("fedcosp", {}).get("proto_momentum", 0.5))
        self.proto_tau = float(cfg.get("fedcosp", {}).get("proto_tau", 0.1) or 0.1)
        self.proto_margin = float(cfg.get("fedcosp", {}).get("proto_margin", 0.0) or 0.0)
        self.global_protos = {}
        self.proto_params = {}
        # FedSC 忠实版：relational prototypes（每客户端每类）与 consistent prototypes
        self.fedsc_rel = {}
        self.fedsc_co = {}
        self.consist_max_group = int(
            cfg.get("fedcosp", {}).get("consist_max_group", 0) or 0)
        self.cl_local_weight = float(cfg.get("fedcosp", {}).get("cl_local_weight", 0.0) or 0.0)
        self.cl_peer_weight = float(cfg.get("fedcosp", {}).get("cl_peer_weight", 0.0) or 0.0)
        self.align_weight = float(cfg.get("fedcosp", {}).get("align_loss", 0.0) or 0.0)
        self.parent_loss_weight = float(
            cfg.get("fedcosp", {}).get("parent_loss_weight", 0.0) or 0.0)
        self.consist_weight = float(
            cfg.get("fedcosp", {}).get("consist_weight", 0.0) or 0.0)
        self.mpc_weight = float(cfg.get("fedcosp", {}).get("mpc_weight", 0.0) or 0.0)
        self.stats_every = int(cfg.get("fedcosp", {}).get("motif", {}).get("stats_every", 5))
        self.peer_weight_mode = str(cfg.get("fedcosp", {}).get("peer_weight_mode", "counts")).lower()
        self.peer_ema = float(cfg.get("fedcosp", {}).get("peer_ema", 0.0) or 0.0)
        self.peer_domain_aware = bool(cfg.get("fedcosp", {}).get("peer_domain_aware", False))
        # Step2: 单 donor（组内仅 2 客户端）时 peer 原型向自身原型收缩的 anchor 系数
        self.peer_anchor_alpha = float(
            cfg.get("fedcosp", {}).get("peer_anchor_alpha", 0.0) or 0.0)
        # Step3b: BN 统计共享范围：local(FedBN) / global / group（组内共享）
        self.bn_share_scope = str(
            cfg.get("fedcosp", {}).get("bn_share_scope",
                                       "global" if SHARE_BN_BUFFERS else "local")).lower()
        self.group_bn = {}
        # 仅对客户端数 <= 该值的组共享 BN（0 = 所有组；Step3c 用 3 覆盖 SEU/SDUST）
        self.bn_share_max_group = int(
            cfg.get("fedcosp", {}).get("bn_share_max_group", 0) or 0)
        self.fedfa = bool(cfg.get("fedcosp", {}).get("fedfa", False))
        self.style_stats = None
        self.group_of = group_of
        # BN 组内共享使用"标签签名组"（不受 group_prototypes 开关影响）
        self.bn_group_of = bn_group_of or group_of
        self.bank = banks.get(None) if banks else None
        self.log = log
        federated = cfg.get("federated", {})
        self.rounds = int(federated.get("rounds", 100))
        evaluation = cfg.get("evaluation", {})
        self.selection_metric = str(evaluation.get("selection_metric", "client_macro_f1"))
        self.patience = int(evaluation.get("patience", 0) or 0)
        self.min_rounds = int(evaluation.get("min_rounds", 0) or 0)
        self.fedprox_mu = float(federated.get("fedprox_mu", 0.0) or 0.0)
        fedcosp_cfg = cfg.get("fedcosp", {})
        # 对照实验开关：
        #   random_prototypes：原型库保持初始正交锚点、永不更新（检验增益是否只是"对齐到任意固定锚"的正则）
        #   local_prototypes：每个客户端各自一套原型、服务器不共享（检验跨客户端共享本身是否有用）
        self.random_prototypes = bool(fedcosp_cfg.get("random_prototypes", False))
        self.global_shared = None
        self.best = None
        self.history = []
        self.rounds_without_improvement = 0

    def _bn_state(self, model):
        st = model.state_dict()
        suffixes = ("running_mean", "running_var", "num_batches_tracked")
        return {n: tt.detach().cpu() for n, tt in st.items() if n.endswith(suffixes)}

    def _bn_group_ok(self, gid):
        if self.bn_share_max_group <= 0:
            return True
        n = sum(1 for c in self.clients if self.bn_group_of.get(c, c) == gid)
        return n <= self.bn_share_max_group

    def _average_group_bn(self, results=None):
        by_group = {}
        for cid in sorted(self.clients):
            if results is None:
                w = 1.0
            else:
                w = float(next(r["num_examples"] for r in results if r["client_id"] == cid))
            gid = self.bn_group_of.get(cid, cid)
            by_group.setdefault(gid, []).append((self._bn_state(self.clients[cid].model), w))
        out = {}
        for gid, entries in by_group.items():
            tot = sum(w for _s, w in entries)
            if not self._bn_group_ok(gid):
                continue
            out[gid] = {}
            for n in entries[0][0].keys():
                if n.endswith("num_batches_tracked"):
                    out[gid][n] = entries[0][0][n]
                else:
                    out[gid][n] = sum(st[n].float() * w for st, w in entries) / tot
        return out

    def _load_group_bn(self, client_id):
        if self.bn_share_scope != "group":
            return
        gid = self.bn_group_of.get(client_id, client_id)
        if not self._bn_group_ok(gid):
            return
        bn = self.group_bn.get(gid)
        if bn:
            load_state(self.clients[client_id].model, bn)

    def summarize(self, split):
        per_client, coarse = {}, {}
        for client_id in sorted(self.clients):
            result = self.clients[client_id].evaluate(split)
            per_client[client_id] = result["metrics"]
            coarse[client_id] = result["coarse"]
        return (per_client, aggregate_client_metrics(per_client), coarse,
                aggregate_client_metrics(coarse))

    def snapshot(self):
        """全体客户端的完整状态（共享+私有）+ 全部原型库。所有 mode 通用。"""
        states = {}
        for client_id, client in sorted(self.clients.items()):
            shared, private = split_state(client.model)
            states[client_id] = {"shared": shared, "private": private}
        return {"clients": states,
                "banks": dict((gid, copy.deepcopy(bank.state_dict()))
                              for gid, bank in self.banks.items()) if self.banks else None,
                "motif": (copy.deepcopy(self.motif_bank.state_dict())
                          if self.motif_bank is not None else None),
                "protos": ({names: {c: v.clone() for c, v in d.items()}
                            for names, d in self.global_protos.items()},
                           {names: p.clone() for names, p in self.proto_params.items()})}

    def restore(self, snapshot):
        # local_only 下共享侧也是各客户端自己训的，所以两侧都必须逐客户端恢复
        for client_id, state in snapshot["clients"].items():
            load_state(self.clients[client_id].model, state["shared"])
            load_state(self.clients[client_id].model, state["private"])
        for gid, state in (snapshot.get("banks") or {}).items():
            self.banks[gid].load_state_dict(state)
        if self.motif_bank is not None and snapshot.get("motif") is not None:
            self.motif_bank.load_state_dict(snapshot["motif"])
        protos = snapshot.get("protos")
        if protos is not None:
            self.global_protos = protos[0]
            self.proto_params = protos[1]

    def _protos_for(self, client_id):
        if self.proto_baseline == "none":
            return None
        names = tuple(self.clients[client_id].class_names)
        return self.global_protos.get(names)

    def _update_fedsc_prototypes(self, results):
        """FedSC 忠实版服务器端：relational prototypes + consistent prototypes。"""
        groups = {}
        for item in results:
            cid = item["client_id"]
            client = self.clients[cid]
            sums = item.get("class_sums")
            counts = item.get("class_counts")
            if sums is None or counts is None:
                continue
            K = int(counts.numel())
            protos = {}
            for c in range(K):
                if float(counts[c]) > 0:
                    protos[c] = (sums[c] / counts[c]).float()
            if protos:
                groups.setdefault(tuple(client.class_names), []).append((cid, protos, counts))
        for names, entries in groups.items():
            K = int(entries[0][2].numel())
            N = sum(float(counts.sum()) for _cid, _protos, counts in entries)
            if N <= 0:
                continue
            dis = {}
            for cid, protos, counts in entries:
                n = max(float(counts.sum()), 1.0)
                p = counts.float() / n
                uniform = 1.0 / K
                dis[cid] = float(torch.sqrt(0.5 * ((p - uniform) ** 2).sum()))
            dsum = sum(dis.values())
            weights = {}
            for cid, protos, counts in entries:
                n = max(float(counts.sum()), 1.0)
                tval = n / N - (dis[cid] / dsum if dsum > 0 else 0.0)
                weights[cid] = float(torch.sigmoid(torch.tensor(tval)))
            wsum = sum(weights.values())
            for cid in list(weights):
                weights[cid] = float(weights[cid]) / max(wsum, 1e-9)
            rel = {}
            for c in range(K):
                pairs = [(cid, protos[c]) for cid, protos, _counts in entries if c in protos]
                if not pairs:
                    continue
                if len(pairs) == 1:
                    rel[c] = [pairs[0][1]]
                    continue
                mat = torch.stack([v for _cid, v in pairs], 0)
                dists = torch.cdist(mat, mat, p=2)
                dists.fill_diagonal_(float("inf"))
                _vals, nn = torch.min(dists, dim=1)
                rel[c] = [(mat[i] + mat[int(nn[i])]) * 0.5 for i in range(len(pairs))]
            co = {}
            for c, vecs in rel.items():
                cids = [cid for cid, protos, _counts in entries if c in protos]
                w = torch.tensor([weights[cid] for cid in cids], dtype=torch.float32)
                co[c] = (torch.stack(vecs, 0) * w.unsqueeze(1)).sum(0) / w.sum().clamp_min(1e-9)
            self.fedsc_rel[names] = rel
            self.fedsc_co[names] = co
            # 供 ADPR 读出使用：用 consistent prototypes 作为组内全局原型
            self.global_protos[names] = co

    def _update_prototypes(self, results):
        """用本轮客户端上行类均值更新组内全局原型（FedProto/FedTGP/FedGP/FedSC/FedPLVM）。"""
        if self.proto_baseline == "none":
            return
        if self.proto_baseline == "fedsc_faithful":
            self._update_fedsc_prototypes(results)
            return
        groups = {}
        for item in results:
            cid = item["client_id"]
            client = self.clients[cid]
            sums = item.get("class_sums")
            counts = item.get("class_counts")
            if sums is None or counts is None:
                continue
            K = int(counts.numel())
            protos = {}
            for c in range(K):
                if float(counts[c]) > 0:
                    protos[c] = (sums[c] / counts[c]).float()
            if protos:
                groups.setdefault(tuple(client.class_names), []).append((cid, protos, counts))
        for names, entries in groups.items():
            K = len(entries[0][2])
            dim = int(entries[0][1][next(iter(entries[0][1]))].numel())
            old = self.global_protos.get(names, {})
            new = {}
            for c in range(K):
                pairs = [(protos[c], float(counts[c]))
                         for _cid, protos, counts in entries if c in protos]
                if not pairs:
                    continue
                if self.proto_baseline in ("fedproto", "fedmr", "fedplvm"):
                    vec = sum(w * p for p, w in pairs) / sum(w for _p, w in pairs)
                elif self.proto_baseline == "fedgp":
                    mat = torch.stack([p for p, _w in pairs], 0)
                    mat_n = torch.nn.functional.normalize(mat, dim=1)
                    c0 = torch.nn.functional.normalize(mat_n.mean(dim=0, keepdim=True), dim=1).squeeze(0)
                    kappa = (mat_n @ c0).clamp_min(0.0)
                    ws = torch.tensor([w for _p, w in pairs], dtype=torch.float32) * kappa
                    vec = (mat * ws.unsqueeze(1)).sum(0) / ws.sum().clamp_min(1e-8)
                elif self.proto_baseline == "fedsc":
                    mat = torch.stack([p for p, _w in pairs], 0)
                    mat_n = torch.nn.functional.normalize(mat, dim=1)
                    rel = mat_n @ mat_n.t()
                    ws = torch.tensor([w for _p, w in pairs], dtype=torch.float32) * rel.sum(
                        dim=1).clamp_min(1e-8)
                    vec = (mat * ws.unsqueeze(1)).sum(0) / ws.sum().clamp_min(1e-8)
                else:  # fedtgp
                    vec = sum(w * p for p, w in pairs) / sum(w for _p, w in pairs)
                # Normalize the current aggregate before EMA: old[c] is unit-norm,
                # while the raw class mean has norm ~5-15; mixing them directly
                # makes proto_momentum ineffective (B11).
                vec = torch.nn.functional.normalize(vec.unsqueeze(0), dim=1).squeeze(0)
                if c in old:
                    vec = self.proto_momentum * old[c] + (1.0 - self.proto_momentum) * vec
                new[c] = torch.nn.functional.normalize(vec.unsqueeze(0), dim=1).squeeze(0)
            if self.proto_baseline == "fedtgp" and new:
                P = self.proto_params.get(names)
                if P is None:
                    P = torch.zeros(K, dim)
                    for c, v in new.items():
                        P[c] = v
                P = P.detach().clone().requires_grad_(True)
                opt = torch.optim.SGD([P], lr=0.1)
                pts = torch.stack([new[c] for c in sorted(new)], 0)
                labs = torch.tensor(sorted(new))
                for _ in range(2):
                    opt.zero_grad()
                    Pn = torch.nn.functional.normalize(P, dim=1)
                    logits = pts @ Pn.t() / max(1e-3, self.proto_tau)
                    onehot = torch.nn.functional.one_hot(labs, K).bool()
                    logits = logits - self.proto_margin * onehot.float()
                    loss_p = torch.nn.functional.cross_entropy(logits, labs)
                    loss_p.backward()
                    opt.step()
                self.proto_params[names] = P.detach()
                Pd = P.detach()
                new = {c: torch.nn.functional.normalize(Pd[c].unsqueeze(0), dim=1).squeeze(0)
                       for c in new}
            self.global_protos[names] = new

    def fit(self, mode, weights, use_coarse, use_pem, aggregate=True, motif_bank=None):
        selected = sorted(self.clients)
        if aggregate:
            self.global_shared = split_state(self.clients[selected[0]].model)[0]
            if self.bn_share_scope == "group":
                self.group_bn = self._average_group_bn(None)
        for round_idx in range(self.rounds):
            started = time.time()
            results = []
            for client_id in selected:
                client = self.clients[client_id]
                if self.global_shared is not None:
                    load_state(client.model, self.global_shared)
                    self._load_group_bn(client_id)
                client_bank = self.banks[self.group_of.get(client_id)] if use_pem else None
                if self.consist_max_group > 0:
                    gsize = sum(1 for c in self.clients if self.group_of.get(c, c) == self.group_of.get(client_id, client_id))
                    client.consist_enabled = gsize <= self.consist_max_group
                results.append(client.train_round(weights, use_coarse, client_bank,
                                                  reference_shared=self.global_shared,
                                                  fedprox_mu=self.fedprox_mu,
                                                  motif_bank=motif_bank,
                                                  align_protos=self.peer_protos.get(client_id),
                                                  local_protos=self.local_protos.get(client_id),
                                                  peer_protos=self.peer_protos.get(client_id),
                                                  global_protos=self._protos_for(client_id),
                                                  style_stats=self.style_stats,
                                                  fedsc_rel=self.fedsc_rel.get(tuple(client.class_names)),
                                                  fedsc_co=self.fedsc_co.get(tuple(client.class_names))))
            if self.global_shared is not None:
                weights_by_samples = [item["num_examples"] for item in results]
                states = [split_state(self.clients[item["client_id"]].model)[0]
                          for item in results]
                self.global_shared = fedavg(states, weights_by_samples)
                if self.bn_share_scope == "group":
                    self.group_bn = self._average_group_bn(results)
                for client_id in selected:
                    load_state(self.clients[client_id].model, self.global_shared)
                    self._load_group_bn(client_id)
            if self.proto_baseline != "none":
                self._update_prototypes(results)

            if self.fedfa:
                w_sum = sum(float(item.get("style_mean", 0.0)) * item["trained_samples"]
                            for item in results)
                sq_sum = sum(float(item.get("style_var", 0.0)) * item["trained_samples"]
                             for item in results)
                n_sum = max(1, sum(item["trained_samples"] for item in results))
                new_mean = w_sum / n_sum
                new_var = max(0.0, sq_sum / n_sum - new_mean * new_mean)
                if self.style_stats is None:
                    self.style_stats = {"mean": new_mean, "var": new_var}
                else:
                    self.style_stats = {
                        "mean": 0.5 * self.style_stats["mean"] + 0.5 * new_mean,
                        "var": 0.5 * self.style_stats["var"] + 0.5 * new_var}

            # 独立于 motif 的 peer 原型记忆（CL-peer / align-loss 用）
            needs_proto_stats = any([
                self.cl_local_weight > 0,
                self.cl_peer_weight > 0,
                self.align_weight > 0,
                self.parent_loss_weight > 0,
                self.consist_weight > 0,
                self.mpc_weight > 0,
            ])
            do_cl_stats = (needs_proto_stats
                           and (round_idx % max(1, self.stats_every) == 0
                                or round_idx == self.rounds - 1))
            if do_cl_stats:
                means_by_client, counts_by_client = {}, {}
                for client_id in selected:
                    stats_c = self.clients[client_id].collect_class_means()
                    if stats_c is not None:
                        means_by_client[client_id] = stats_c[0]
                        counts_by_client[client_id] = stats_c[1]
                if means_by_client:
                    by_names = {}
                    for client_id in means_by_client:
                        by_names.setdefault(
                            tuple(self.clients[client_id].class_names), []).append(client_id)
                    def _unit(vec):
                        return torch.nn.functional.normalize(vec.unsqueeze(0), dim=1).squeeze(0)

                    new_protos = {}
                    for names, cids in by_names.items():
                        for client_id in cids:
                            own = means_by_client[client_id]
                            dom_sim = {}
                            if self.peer_domain_aware:
                                for other in cids:
                                    if other == client_id:
                                        continue
                                    sims = [float(_unit(own[c]).dot(_unit(means_by_client[other][c])))
                                            for c in own if c in means_by_client[other]]
                                    if sims:
                                        dom_sim[other] = max(0.0, float(np.mean(sims)))
                            protos_i = {}
                            group_classes = sorted({c for other in cids
                                                    for c in means_by_client[other]})
                            for cls in group_classes:
                                entries = []
                                for other in cids:
                                    if other == client_id or cls not in means_by_client[other]:
                                        continue
                                    entries.append((other, means_by_client[other][cls],
                                                    float(counts_by_client[other].get(cls, 1))))
                                if not entries:
                                    continue
                                if self.peer_weight_mode == "sqrtn":
                                    ws = [np.sqrt(n) for _o, _p, n in entries]
                                elif self.peer_weight_mode == "reliability":
                                    tot = sum(n for _o, _p, n in entries)
                                    cons = sum((n / max(tot, 1e-8)) * p for _o, p, n in entries)
                                    cons = _unit(cons)
                                    ws = [np.sqrt(n) * max(0.0, float(_unit(p).dot(cons)))
                                          for _o, p, n in entries]
                                    if max(ws) <= 0:
                                        ws = [n for _o, _p, n in entries]
                                else:
                                    ws = [n for _o, _p, n in entries]
                                if self.peer_domain_aware:
                                    ws = [w * dom_sim.get(o, 1.0)
                                          for (o, _p, _n), w in zip(entries, ws)]
                                    if max(ws) <= 0:
                                        ws = [n for _o, _p, n in entries]
                                tot = sum(ws)
                                agg = sum(w * p for (_o, p, _n), w in zip(entries, ws)) / max(tot, 1e-8)
                                if (self.peer_anchor_alpha > 0 and len(cids) == 2
                                        and cls in own):
                                    agg = ((1.0 - self.peer_anchor_alpha) * agg
                                           + self.peer_anchor_alpha * own[cls])
                                old = self.peer_protos.get(client_id, {}).get(cls)
                                if old is not None and self.peer_ema > 0:
                                    agg = self.peer_ema * old + (1.0 - self.peer_ema) * agg
                                protos_i[cls] = agg
                            if protos_i:
                                new_protos[client_id] = protos_i
                    self.peer_protos = new_protos
                self.local_protos = means_by_client

            bank_report = None
            if use_pem and not self.random_prototypes:
                bank_report = {}
                for gid, bank in self.banks.items():
                    group_clients = [cid for cid in selected if self.group_of.get(cid) == gid]
                    if not group_clients:
                        continue
                    stats_list = [self.clients[cid].collect_stats(bank)
                                  for cid in group_clients]
                    bank_report[gid] = bank.update_from_stats(stats_list, mode="statistical")
                    self.log("      [group %s] %d 客户端" % (gid, len(group_clients)))

            motif_report = None
            stats_every = int(self.cfg.get("fedcosp", {}).get("motif", {}).get("stats_every", 5))
            do_motif_stats = motif_bank is not None and (
                round_idx % max(1, stats_every) == 0 or round_idx == self.rounds - 1)
            if do_motif_stats:
                stats_list, comps, fids = [], {}, {}
                for client_id in selected:
                    stats = self.clients[client_id].collect_motif_stats(motif_bank)
                    if stats is None:
                        continue
                    stats_list.append(stats)
                    comps[client_id] = stats["composition"]
                    fids[client_id] = stats["fault_ids"]
                if stats_list:
                    update = ({"updated": False, "random": True}
                              if self.motif_random else motif_bank.update(stats_list))
                    sims = {}
                    for gid in sorted(set(self.group_of.get(cid) for cid in comps)):
                        group_clients = [cid for cid in comps
                                         if self.group_of.get(cid) == gid]
                        if len(group_clients) < 2:
                            continue
                        group_sims = composition_similarity(
                            dict((cid, comps[cid]) for cid in group_clients),
                            dict((cid, fids[cid]) for cid in group_clients))
                        if group_sims:
                            sims[gid] = round(float(np.mean(list(group_sims.values()))), 4)
                    mass = torch.stack([s["mass"] for s in stats_list]).sum(dim=0)
                    kappa = torch.stack([s["kappa"] for s in stats_list]).mean(dim=0)
                    diagnostics = motif_bank.diagnostics(mass=mass, kappa=kappa)
                    motif_report = {"update": update, "diagnostics": diagnostics,
                                    "composition_sim_group": sims}
                    # peer 原型记忆已在上方独立统计块中更新，这里只做 motif 诊断
                    self.log("      [motif] slots=%d max_cos=%.3f eff_rank=%.2f "
                             "empty=%d share=%s composition_sim=%s"
                             % (diagnostics["num_slots"], diagnostics["max_cos"],
                                diagnostics["eff_rank"], diagnostics["empty_slots"],
                                diagnostics.get("slot_share"), sims))

            per_client, summary, _coarse, coarse_summary = self.summarize("val")
            metric = float(summary[self.selection_metric])
            improved = self.best is None or metric > self.best["val"]
            if improved:
                self.best = {"round": round_idx, "val": metric, "state": self.snapshot()}
                self.rounds_without_improvement = 0
            else:
                self.rounds_without_improvement += 1
            train_loss = sum(item["loss"] * item["trained_samples"] for item in results) \
                / max(1, sum(item["trained_samples"] for item in results))
            record = {"round": round_idx, "train_loss": train_loss, "val": summary,
                      "val_per_client": per_client,
                      "bank": dict((gid, report["diagnostics"])
                                   for gid, report in bank_report.items())
                      if bank_report else None,
                      "motif": motif_report,
                      "seconds": round(time.time() - started, 2)}
            self.history.append(record)
            self.log("[r%3d] loss=%.4f  VAL fine=%.4f  coarse=%.4f  %.1fs%s"
                     % (round_idx, train_loss, metric,
                        float(coarse_summary[self.selection_metric]), record["seconds"],
                        "  <- best" if improved else ""))
            for gid, report in (bank_report or {}).items():
                diag = report["diagnostics"]
                self.log("      bank[%s]: filled=%d max_cos=%s eff_rank=%.2f slot_share=%s "
                         "margin=%.2f restarted=%s emptied=%s"
                         % (gid, diag["filled_slots"],
                            "n/a" if diag["max_pairwise_cosine"] is None
                            else "%+.3f" % diag["max_pairwise_cosine"],
                            diag["effective_rank"],
                            "n/a" if diag["slot_share"] is None else "%.2f" % diag["slot_share"],
                            diag["margin"], report.get("restarted_slots"),
                            report.get("emptied_slots")))
            if self.patience > 0 and round_idx >= self.min_rounds \
                    and self.rounds_without_improvement >= self.patience:
                self.log("[early-stop] 第 %d 轮后停止（连续 %d 轮无提升）"
                         % (round_idx, self.rounds_without_improvement))
                break

        self.restore(self.best["state"])
        per_client, summary, coarse, coarse_summary = self.summarize("test")
        self.log("=" * 78)
        self.log("TEST（best round %d）：fine %s=%.4f  worst=%.4f(%s)  coarse=%.4f"
                 % (self.best["round"], self.selection_metric, summary["client_macro_f1"],
                    summary["worst_client_f1"], summary["worst_client_id_f1"],
                    coarse_summary["client_macro_f1"]))
        return {"mode": mode, "rounds_run": len(self.history), "best_round": self.best["round"],
                "best_val": self.best["val"], "test_per_client": per_client,
                "test_summary": summary, "test_coarse_per_client": coarse,
                "test_coarse_summary": coarse_summary, "history": self.history,
                "bank_summary": dict((gid, bank.public_summary())
                                     for gid, bank in self.banks.items()) if use_pem else None,
                "num_examples": dict((cid, self.clients[cid].num_examples) for cid in selected)}


# ---------------------------------------------------------------------------------- 装配
def build_experiment(cfg, base_dir=None, setting=None, clients=None, device_spec="auto",
                     detach_fine=False, hetero=False):
    loaders = build_client_loaders(cfg, base_dir=base_dir, setting=setting, clients=clients)
    device = resolve_device(device_spec)
    first = loaders[sorted(loaders)[0]]["train"].dataset
    model_cfg = cfg.get("model", {})
    params = dict(model_cfg.get("params", {}))
    out_dim = int(params.get("backbone_out_dim", 128))

    backbone_name = str(model_cfg.get("backbone", "smallcnn")).strip().lower()
    if hetero and backbone_name != "smallcnn":
        raise NotImplementedError(
            "hetero mode currently only supports smallcnn, got %r" % backbone_name)

    last_kwargs = {}

    def _make_backbone(position):
        if hetero:
            spec = dict(HETERO_BACKBONES[position % len(HETERO_BACKBONES)])
            kwargs = dict(spec)
        else:
            kwargs = dict(params.get("backbone_kwargs", {}))
            kwargs.setdefault("width", int(params.get("width", 24)))
        kwargs.setdefault("out_dim", out_dim)
        kwargs.setdefault("dropout", float(params.get("backbone_dropout", 0.0)))
        last_kwargs.clear(); last_kwargs.update(kwargs)
        return build_backbone(backbone_name, **kwargs)

    backbone = _make_backbone(0)
    resolved_backbone = {
        "name": backbone_name,
        "kwargs": dict(getattr(backbone, "backbone_kwargs", last_kwargs)),
        "param_count": int(count_parameters(backbone)),
    }
    cfg.setdefault("model", {})["backbone_effective"] = resolved_backbone
    with torch.no_grad():
        backbone_dim = int(backbone(torch.zeros(2, first.sequence_length,
                                                first.num_features)).shape[1])
    shared_dim = int(params.get("shared_dim", 128))
    private_dim = int(params.get("private_dim", shared_dim))
    probe = FedCoSPNet(backbone, backbone_dim, fine_classes=len(first.class_names),
                       shared_dim=shared_dim, private_dim=private_dim,
                       dropout=float(params.get("dropout", 0.0)), detach_fine=detach_fine,
                       use_prototype_head=bool(params.get("use_prototype_head", False)),
                       prototype_dim=params.get("prototype_dim"))
    client_models = {}
    for position, client_id in enumerate(sorted(loaders)):
        num_classes = len(loaders[client_id]["train"].dataset.class_names)
        model = copy.deepcopy(probe)
        if hetero and position > 0:
            model.backbone = _make_backbone(position).to(device)
        model.fine_head = nn.Linear(shared_dim + private_dim, num_classes)
        norm_mode = str(params.get("norm_mode", "fedbn")).lower()
        if norm_mode in ("gn", "ln"):
            convert_norm(model.backbone, norm_mode)
        client_models[client_id] = model
    return loaders, client_models, device, shared_dim


def run(cfg, mode, device_spec="auto", base_dir=None, setting=None, clients=None,
        rounds=None, out=None, seed=None, pem=True, detach_fine=False, hetero=False):
    if mode not in MODES:
        raise ValueError("mode 必须是 %s 之一，收到 %r" % (MODES, mode))
    if rounds is not None:
        cfg.setdefault("federated", {})["rounds"] = int(rounds)
    if seed is not None:
        cfg["seed"] = int(seed)
    set_seed(cfg.get("seed"))

    lines = []

    def log(message):
        print(message, flush=True)
        lines.append(str(message))

    loaders, client_models, device, shared_dim = build_experiment(
        cfg, base_dir=base_dir, setting=setting, clients=clients, device_spec=device_spec,
        detach_fine=detach_fine, hetero=hetero)
    normal_index = int(cfg.get("task", {}).get("normal_local_index", 0))
    client_objs = dict((client_id, Client(client_id, client_models[client_id],
                                          loaders[client_id], device, normal_index, cfg))
                       for client_id in sorted(loaders))

    fedcosp = cfg.get("fedcosp", {})
    set_share_bn_buffers(bool(fedcosp.get("share_bn_buffers", True)))
    if str(fedcosp.get("bn_share_scope", "")).lower() == "group":
        # 组内共享 BN：BN buffer 不进入全局 fedavg，由 Server 按组平均
        set_share_bn_buffers(False)
    weights = {"coarse": 0.0, "align": 0.0, "sep": 0.0, "balance": 0.0}
    if mode == "full":
        raw = dict(fedcosp.get("loss_weights", {}))
        for key in weights:
            weights[key] = float(raw.get(key, 0.0))
    # 按 class_names 签名把客户端分成"标签共享组"：组内 fine 语义一致，组间只共享父语义。
    # 服务器只拿到组 id 与组内 fine 类数（不拿类名），用于决定每组原型槽位数。
    signatures, group_of, group_sizes = {}, {}, {}
    for client_id in sorted(client_objs):
        names = tuple(client_objs[client_id].class_names)
        gid = hashlib.sha1("|".join(names).encode("utf-8")).hexdigest()[:8]
        signatures.setdefault(gid, names)
        group_of[client_id] = gid
        group_sizes[gid] = max(1, len(names) - 1)          # 组内 fault 类数
    signature_group_of = dict(group_of)                    # BN 共享用的标签签名组
    group_mode = bool(fedcosp.get("group_prototypes", False)) and mode in ("full", "proto_only")
    if not group_mode:
        group_of = dict((client_id, None) for client_id in client_objs)

    banks = {}
    first_model = client_objs[sorted(client_objs)[0]].model
    bank_dim = int(getattr(first_model, "prototype_dim", shared_dim))
    local_proto = bool(fedcosp.get("local_prototypes", False)) and mode in ("full", "proto_only")
    if local_proto:
        group_of = dict((client_id, client_id) for client_id in client_objs)
        group_sizes = dict((client_id, max(1, client_objs[client_id].num_classes - 1))
                           for client_id in client_objs)
        group_mode = False
    if mode in ("full", "proto_only"):
        slots = int(fedcosp.get("fault_slots", 4))
        init_seed = int(fedcosp.get("prototype_init_seed", 0))
        if local_proto:
            for position, client_id in enumerate(sorted(client_objs)):
                banks[client_id] = PrototypeBank(
                    bank_dim, min(slots, group_sizes[client_id]),
                    assignment_temp=float(fedcosp.get("assignment_temp", 0.1)),
                    seed=init_seed + position)
        elif group_mode:
            for position, gid in enumerate(sorted(group_sizes)):
                banks[gid] = PrototypeBank(
                    bank_dim, min(slots, group_sizes[gid]),
                    assignment_temp=float(fedcosp.get("assignment_temp", 0.1)),
                    seed=init_seed + position)
        else:
            banks[None] = PrototypeBank(
                bank_dim, slots, assignment_temp=float(fedcosp.get("assignment_temp", 0.1)),
                seed=init_seed)
    first_client = client_objs[sorted(client_objs)[0]]
    motif_cfg = fedcosp.get("motif", {})
    motif_enabled = bool(motif_cfg.get("enabled", False))
    motif_bank = None
    if motif_enabled:
        # motif 模式下不再使用旧 PrototypeBank，避免两条原型路径叠加
        banks = {}
        motif_bank = PersistentMotifBank(
            int(getattr(first_client.model, "prototype_dim", shared_dim)),
            int(motif_cfg.get("num_slots", 8)),
            seed=int(motif_cfg.get("init_seed", 0)),
            ema=float(motif_cfg.get("ema", 0.9)))
    shared_state, private_state = split_state(first_client.model)
    log("=" * 78)
    bb = cfg.get("model", {}).get("backbone_effective") or {}
    log("v2 联邦：mode=%s  客户端=%d  骨干=%s(kwargs=%s, params=%s)"
        % (mode, len(client_objs), bb.get("name"),
           bb.get("kwargs"), bb.get("param_count")))
    log("数据：%s" % resolve_setting_dir(cfg, base_dir=base_dir, setting=setting))
    log("每客户端 TRAIN 样本：%s" % ", ".join("%s=%d" % (cid, client_objs[cid].num_examples)
                                            for cid in sorted(client_objs)))
    log("共享参数张量 %d 个 / %d 个数值；私有 %d 个 / %d 个数值；共享上行 %.1f KB"
        % (len(shared_state), sum(t.numel() for t in shared_state.values()),
           len(private_state), sum(t.numel() for t in private_state.values()),
           state_bytes(shared_state) / 1024.0))
    log("损失权重：%s" % json.dumps(weights, ensure_ascii=False))
    use_pem = bool(mode in ("full", "proto_only") and pem and not motif_enabled)
    aggregate = mode in ("shared_only", "full")
    log("原型头：%s   FedProx mu：%.4f"
        % ("独立 prototype_head" if getattr(first_client.model, "use_prototype_head", False)
           else "复用 shared_projection",
           float(cfg.get("federated", {}).get("fedprox_mu", 0.0) or 0.0)))
    log("模式：aggregate=%s  PEM=%s  异构骨干=%s" % (aggregate, use_pem, hetero)) 
    log("原型项：%s   fine 梯度回流共享分支：%s   BN 统计量共享：%s"
        % ("开" if use_pem else "关", "否" if detach_fine else "是",
           "是" if SHARE_BN_BUFFERS else "否（FedBN）"))
    if motif_enabled:
        log("motif：M1 开关=开，num_slots=%d（旧原型库禁用）"
            % int(motif_cfg.get("num_slots", 8)))
    if banks:
        log("原型库：%s（组数 %d；槽位 %s）"
            % ("每客户端各自一套（不共享）" if local_proto
               else ("按标签组分开" if group_mode else "全局一个"),
               len(group_sizes) if group_mode else 1,
               {gid: bank.num_slots for gid, bank in banks.items()}))
    server = Server(client_objs, cfg, banks, group_of, log, motif_bank=motif_bank,
                    bn_group_of=signature_group_of)
    summary = server.fit(mode, weights, use_coarse=(mode == "full"), use_pem=use_pem,
                         aggregate=aggregate, motif_bank=motif_bank)
    # 真实生效的运行开关（CLI 覆盖也必须写进来，否则 config_effective.json 无法复现实验）
    effective = {
        "mode": mode, "pem": bool(use_pem), "detach_fine": bool(detach_fine),
        "prototype_head": bool(getattr(first_model, "use_prototype_head", False)),
        "prototype_dim": int(getattr(first_model, "prototype_dim", shared_dim)),
        "shared_dim": int(shared_dim), "bank_dim": int(bank_dim),
        "fault_slots": int(fedcosp.get("fault_slots", 4)),
        "motif": dict(motif_cfg) if motif_enabled else None,
        "ce_mask": bool(fedcosp.get("ce_mask", False)),
        "align_loss": float(fedcosp.get("align_loss", 0.0) or 0.0),
        "cl_local_weight": float(fedcosp.get("cl_local_weight", 0.0) or 0.0),
        "cl_peer_weight": float(fedcosp.get("cl_peer_weight", 0.0) or 0.0),
        "cl_tau": float(fedcosp.get("cl_tau", 0.1) or 0.1),
        "proto_baseline": str(fedcosp.get("proto_baseline", "none")),
        "proto_weight": float(fedcosp.get("proto_weight", 0.1) or 0.1),
        "proto_tau": float(fedcosp.get("proto_tau", 0.1) or 0.1),
        "proto_margin": float(fedcosp.get("proto_margin", 0.0) or 0.0),
        "proto_momentum": float(fedcosp.get("proto_momentum", 0.5)),
        "peer_weight_mode": str(fedcosp.get("peer_weight_mode", "counts")),
        "peer_ema": float(fedcosp.get("peer_ema", 0.0) or 0.0),
        "peer_domain_aware": bool(fedcosp.get("peer_domain_aware", False)),
        "fedfa": bool(fedcosp.get("fedfa", False)),
        "fedfa_alpha": float(fedcosp.get("fedfa_alpha", 0.5) or 0.5),
        "mpc_weight": float(fedcosp.get("mpc_weight", 0.0) or 0.0),
        "mpc_tau": float(fedcosp.get("mpc_tau", 0.1) or 0.1),
        "group_prototypes": bool(group_mode),
        "num_label_groups": int(len(group_sizes)) if group_mode else 1,
        "group_client_counts": dict((gid, sum(1 for cid in group_of if group_of[cid] == gid))
                                    for gid in (group_sizes if group_mode else [None])),
        "loss_weights": dict(weights),
        "fedprox_mu": float(cfg.get("federated", {}).get("fedprox_mu", 0.0) or 0.0),
        "share_bn_buffers": bool(SHARE_BN_BUFFERS),
        "local_epochs": int(cfg.get("federated", {}).get("local_epochs", 1)),
        "learning_rate": float(cfg.get("federated", {}).get("learning_rate", 0.001)),
        "optimizer": str(cfg.get("federated", {}).get("optimizer", "adam")),
        "weight_decay": float(cfg.get("federated", {}).get("weight_decay", 0.0)),
        "batch_size": int(cfg.get("dataloader", {}).get("batch_size", 64)),
        "rounds": int(cfg.get("federated", {}).get("rounds", 0)),
        "patience": int(cfg.get("evaluation", {}).get("patience", 0) or 0),
        "seed": cfg.get("seed"),
        "base_dir": cfg.get("dataset", {}).get("base_dir"),
        "setting": cfg.get("dataset", {}).get("setting"),
        "backbone": cfg.get("model", {}).get("backbone"),
        "backbone_params": dict(cfg.get("model", {}).get("params", {})),
        "backbone_effective": cfg.get("model", {}).get("backbone_effective"),
    }
    summary["config_effective"] = effective
    # Redundant top-level copy for consumers that inspect summary.json directly.
    for key in ("backbone", "backbone_params", "backbone_effective"):
        summary[key] = effective.get(key)
    summary["meta"] = {"mode": mode, "device": str(device), "shared_dim": shared_dim,
                       "client_fine_classes": dict((cid, client_objs[cid].num_classes)
                                                   for cid in sorted(client_objs))}
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
        with open(os.path.join(out, "config_effective.json"), "w", encoding="utf-8") as handle:
            json.dump(effective, handle, ensure_ascii=False, indent=2)
        with open(os.path.join(out, "run.log"), "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
        # 最佳状态落盘（诊断/复评/热启动都需要；原先只在内存里，进程结束就丢）
        best_state = server.best["state"] if server.best else None
        if best_state is not None:
            torch.save({"mode": mode,
                        "round": None if server.best is None else server.best["round"],
                        "clients": best_state["clients"],
                        "bank": best_state.get("bank"),
                        "motif": best_state.get("motif"),
                        "protos": best_state.get("protos"),
                        "config_effective": effective},
                       os.path.join(out, "best.pt"))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="v2 联邦原型学习（三模式）")
    parser.add_argument("--config", required=True)
    parser.add_argument("--backbone", default=None,
                        help="覆盖 config 的 model.backbone，例如 smallcnn / resnet1d / transformer1d")
    parser.add_argument("--mode", default="full", choices=MODES)
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--setting", default=None)
    parser.add_argument("--clients", default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--local-epochs", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--align", type=float, default=None)
    parser.add_argument("--sep", type=float, default=None)
    parser.add_argument("--balance", type=float, default=None)
    parser.add_argument("--slots", type=int, default=None)
    parser.add_argument("--proto-head", action="store_true", help="原型模块读独立共享投影头")
    parser.add_argument("--hetero", action="store_true", help="模型异构：每个客户端不同骨干结构")
    parser.add_argument("--random-prototypes", action="store_true",
                        help="原型库冻结在初始锚点（对照：检验是否只是任意固定锚的正则）")
    parser.add_argument("--local-prototypes", action="store_true",
                        help="每客户端各自一套原型、服务器不共享（对照：检验跨客户端共享是否有用）")
    parser.add_argument("--group-prototypes", action="store_true",
                        help="按标签共享组分别维护原型库（组内 fine 语义一致，组间只共享父语义）")
    parser.add_argument("--proto-dim", type=int, default=None)
    parser.add_argument("--motif", action="store_true",
                        help="启用 M1 motif 组合原型模块（替换旧 PrototypeBank）")
    parser.add_argument("--motif-slots", type=int, default=None)
    parser.add_argument("--peer-weight-mode", default=None,
                        choices=["counts", "sqrtn", "reliability"])
    parser.add_argument("--peer-ema", type=float, default=None)
    parser.add_argument("--parent-loss-weight", type=float, default=None,
                        help="训练期 Parent-Anchor 关系约束权重（0=关闭）")
    parser.add_argument("--consist-weight", type=float, default=None,
                        help="Step2+ peer-consensus feature consistency 权重（0=关闭）")
    parser.add_argument("--consist-max-group-size", type=int, default=None,
                        help="只在客户端数<=该值的组启用 consistency（0=所有组）")
    parser.add_argument("--cl-peer-mask-missing", action="store_true",
                        help="CL-peer 分母屏蔽本地缺失类（缺失类不作为负样本）")
    parser.add_argument("--peer-anchor-alpha", type=float, default=None,
                        help="2 客户端组 peer 原型向 self 原型收缩系数（0~1）")
    parser.add_argument("--norm-mode", default=None,
                        choices=[None, "fedbn", "gn", "ln"],
                        help="backbone 归一化：fedbn=默认 BN；gn=GroupNorm；ln=GroupNorm(1,C)")
    parser.add_argument("--share-bn", action="store_true",
                        help="聚合 BN running 统计量（关闭 FedBN，用于坐标一致性诊断）")
    parser.add_argument("--group-bn", action="store_true",
                        help="BN running 统计量只在组内共享（Step3b）")
    parser.add_argument("--group-bn-max-clients", type=int, default=None,
                        help="仅对客户端数 <= N 的组做组内 BN 共享（Step3c，3=SEU+SDUST）")
    parser.add_argument("--peer-domain-aware", action="store_true")
    parser.add_argument("--mpc-weight", type=float, default=None)
    parser.add_argument("--mpc-tau", type=float, default=None)
    parser.add_argument("--fedfa", action="store_true")
    parser.add_argument("--fedfa-alpha", type=float, default=None)
    parser.add_argument("--motif-loss-scale", type=float, default=None,
                        help="motif 损失缩放（0=关闭 motif 损失，仅保留槽位统计）")
    parser.add_argument("--proto-baseline", default=None,
                        choices=[None, "fedproto", "fedtgp", "fedgp", "fedsc", "fedsc_faithful",
                                 "fedplvm", "fedmr"],
                        help="原型基线：fedproto/fedtgp/fedgp/fedsc/fedsc_faithful/fedplvm/fedmr")
    parser.add_argument("--proto-weight", type=float, default=None)
    parser.add_argument("--proto-tau", type=float, default=None)
    parser.add_argument("--proto-margin", type=float, default=None)
    parser.add_argument("--cl-local-weight", type=float, default=None,
                        help="本地类原型对比（ProtoNCE）权重")
    parser.add_argument("--cl-peer-weight", type=float, default=None,
                        help="跨客户端 peer 原型对比（ProtoNCE）权重")
    parser.add_argument("--cl-tau", type=float, default=None,
                        help="CL 温度")
    parser.add_argument("--align-loss", type=float, default=None,
                        help="训练期 peer 原型对齐损失权重")
    parser.add_argument("--ce-mask", action="store_true",
                        help="训练时屏蔽本地缺失类的 fine logits（CE mask）")
    parser.add_argument("--motif-random", action="store_true",
                        help="motif 槽位冻结在冷启动初始化（对照：检验是否只是任意固定锚）")
    parser.add_argument("--fedprox-mu", type=float, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--no-bn-share", action="store_true",
                        help="FedBN：BN running 统计量不聚合，留在客户端")
    parser.add_argument("--detach-fine", action="store_true",
                        help="fine 损失不回流共享主干（共享分支只由 coarse+原型训练）")
    parser.add_argument("--no-pem", action="store_true",
                        help="full 模式但关闭原型项（用于分离 coarse 与 PEM 的贡献）")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.backbone is not None:
        cfg.setdefault("model", {})["backbone"] = str(args.backbone)
    federated = cfg.setdefault("federated", {})
    if args.local_epochs is not None:
        federated["local_epochs"] = int(args.local_epochs)
    if args.max_batches is not None:
        federated["max_batches"] = int(args.max_batches)
    if args.learning_rate is not None:
        federated["learning_rate"] = float(args.learning_rate)
    if args.patience is not None:
        cfg.setdefault("evaluation", {})["patience"] = int(args.patience)
    if args.no_bn_share:
        cfg.setdefault("fedcosp", {})["share_bn_buffers"] = False
    fedcosp = cfg.setdefault("fedcosp", {})
    weights_cfg = fedcosp.setdefault("loss_weights", {})
    for key, value in (("align", args.align), ("sep", args.sep), ("balance", args.balance)):
        if value is not None:
            weights_cfg[key] = float(value)
    if args.slots is not None:
        fedcosp["fault_slots"] = int(args.slots)
    if args.random_prototypes:
        cfg.setdefault("fedcosp", {})["random_prototypes"] = True
    if args.local_prototypes:
        cfg.setdefault("fedcosp", {})["local_prototypes"] = True
    if args.group_prototypes:
        cfg.setdefault("fedcosp", {})["group_prototypes"] = True
    if args.align_loss is not None:
        cfg.setdefault("fedcosp", {})["align_loss"] = float(args.align_loss)
    if args.peer_weight_mode is not None:
        cfg.setdefault("fedcosp", {})["peer_weight_mode"] = args.peer_weight_mode
    if args.peer_ema is not None:
        cfg.setdefault("fedcosp", {})["peer_ema"] = float(args.peer_ema)
    if args.peer_domain_aware:
        cfg.setdefault("fedcosp", {})["peer_domain_aware"] = True
    if args.consist_weight is not None:
        cfg.setdefault("fedcosp", {})["consist_weight"] = float(args.consist_weight)
    if args.consist_max_group_size is not None:
        cfg.setdefault("fedcosp", {})["consist_max_group"] = int(args.consist_max_group_size)
    if args.parent_loss_weight is not None:
        cfg.setdefault("fedcosp", {})["parent_loss_weight"] = float(args.parent_loss_weight)
    if args.cl_peer_mask_missing:
        cfg.setdefault("fedcosp", {})["cl_peer_mask_missing"] = True
    if args.peer_anchor_alpha is not None:
        cfg.setdefault("fedcosp", {})["peer_anchor_alpha"] = float(args.peer_anchor_alpha)
    if args.norm_mode is not None:
        cfg.setdefault("model", {}).setdefault("params", {})["norm_mode"] = args.norm_mode
    if args.share_bn:
        cfg.setdefault("fedcosp", {})["share_bn_buffers"] = True
    if args.group_bn:
        cfg.setdefault("fedcosp", {})["bn_share_scope"] = "group"
        cfg.setdefault("fedcosp", {})["share_bn_buffers"] = False
    if args.group_bn_max_clients is not None:
        cfg.setdefault("fedcosp", {})["bn_share_max_group"] = int(args.group_bn_max_clients)
    if args.mpc_weight is not None:
        cfg.setdefault("fedcosp", {})["mpc_weight"] = float(args.mpc_weight)
    if args.mpc_tau is not None:
        cfg.setdefault("fedcosp", {})["mpc_tau"] = float(args.mpc_tau)
    if args.fedfa:
        cfg.setdefault("fedcosp", {})["fedfa"] = True
    if args.fedfa_alpha is not None:
        cfg.setdefault("fedcosp", {})["fedfa_alpha"] = float(args.fedfa_alpha)
    if args.motif_loss_scale is not None:
        cfg.setdefault("fedcosp", {}).setdefault("motif", {})["loss_scale"] = float(
            args.motif_loss_scale)
    if args.proto_baseline is not None:
        cfg.setdefault("fedcosp", {})["proto_baseline"] = args.proto_baseline
    if args.proto_weight is not None:
        cfg.setdefault("fedcosp", {})["proto_weight"] = float(args.proto_weight)
    if args.proto_tau is not None:
        cfg.setdefault("fedcosp", {})["proto_tau"] = float(args.proto_tau)
    if args.proto_margin is not None:
        cfg.setdefault("fedcosp", {})["proto_margin"] = float(args.proto_margin)
    if args.cl_local_weight is not None:
        cfg.setdefault("fedcosp", {})["cl_local_weight"] = float(args.cl_local_weight)
    if args.cl_peer_weight is not None:
        cfg.setdefault("fedcosp", {})["cl_peer_weight"] = float(args.cl_peer_weight)
    if args.cl_tau is not None:
        cfg.setdefault("fedcosp", {})["cl_tau"] = float(args.cl_tau)
    if args.ce_mask:
        cfg.setdefault("fedcosp", {})["ce_mask"] = True
    if args.motif or args.motif_slots is not None:
        motif_cfg = cfg.setdefault("fedcosp", {}).setdefault("motif", {})
        motif_cfg["enabled"] = True
        if args.motif_slots is not None:
            motif_cfg["num_slots"] = int(args.motif_slots)
        if args.motif_random:
            motif_cfg["random"] = True
    if args.proto_head:
        cfg.setdefault("model", {}).setdefault("params", {})["use_prototype_head"] = True
    if args.proto_dim is not None:
        cfg.setdefault("model", {}).setdefault("params", {})["prototype_dim"] = int(args.proto_dim)
    if args.fedprox_mu is not None:
        cfg.setdefault("federated", {})["fedprox_mu"] = float(args.fedprox_mu)
    clients = [name.strip() for name in args.clients.split(",")] if args.clients else None
    out = args.out or os.path.join(cfg.get("output_dir", "outputs/v2"),
                                   "%s_seed%s" % (args.mode, args.seed or cfg.get("seed")))
    summary = run(cfg, args.mode, device_spec=args.device, base_dir=args.base_dir,
                  setting=args.setting, clients=clients, rounds=args.rounds, out=out,
                  seed=args.seed, pem=not args.no_pem, detach_fine=args.detach_fine,
                  hetero=args.hetero)
    print("\n产物目录：%s" % os.path.abspath(out))
    print("TEST fine macro-F1=%.4f  worst=%.4f"
          % (summary["test_summary"]["client_macro_f1"],
             summary["test_summary"]["worst_client_f1"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
