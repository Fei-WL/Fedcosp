"""ACPP: Availability-Conditioned Prototype Propagation.

A focused prototype-first federation baseline:

* shared backbone + global parent branch;
* one fine projection per taxonomy group (shared within the group, not across groups);
* label prototypes form a per-client table (seen classes: local means;
  locally missing classes: graph-propagated donor prototypes);
* unified cosine readout + bounded local residual for seen classes only;
* optional visibility-episodic training: hide a local class, replace its
  prototype by the graph prototype that excludes the client, and disable its
  residual during the episode;
* optional client-class-parent graph with domain-offset-corrected donor prop.

This is intentionally a separate entry point so that the existing v2 pipeline
and all frozen baselines remain untouched.

Usage:
  python -m v2.acpp --config configs/v2/setting1_local.json \
    --setting Setting1_M_clean --rounds 100 --seed 1 --device cuda:0 \
    --out outputs/v2/acpp/M_s1
"""
import argparse
import copy
import hashlib
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data_provider.federated_data import (build_client_loaders, load_config,  # noqa: E402
                                          resolve_setting_dir)
from data_provider.federated_dataset import load_client_desc  # noqa: E402
from federated.metrics import aggregate_client_metrics, multiclass_metrics  # noqa: E402
from v2.backbones import build_backbone  # noqa: E402

GLOBAL_PREFIXES = ("backbone.", "parent_proj.", "parent_head.")
GROUP_PREFIXES = ("fine_proj.",)
PRIVATE_PREFIXES = ("residual.",)
BN_SUFFIXES = ("running_mean", "running_var", "num_batches_tracked")
BN_MODE = "group"   # group | fedbn | global


def set_bn_mode(mode):
    global BN_MODE
    mode = str(mode or "group").lower()
    if mode not in ("group", "fedbn", "global"):
        raise ValueError("bn_mode must be group/fedbn/global, got %r" % mode)
    BN_MODE = mode


def _bn_state_names(model):
    names = set()
    for module_name, module in model.named_modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            prefix = (module_name + ".") if module_name else ""
            for key in module.state_dict().keys():
                names.add(prefix + key)
    return names


def resolve_device(spec):
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def set_seed(seed):
    if seed is None:
        return
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _state_side(name):
    for prefix in GLOBAL_PREFIXES:
        if name.startswith(prefix):
            return "global"
    for prefix in GROUP_PREFIXES:
        if name.startswith(prefix):
            return "group"
    for prefix in PRIVATE_PREFIXES:
        if name.startswith(prefix):
            return "private"
    raise ValueError("unknown parameter %r" % name)


def split_state(model):
    global_state, group_state, private_state = {}, {}, {}
    bn_names = _bn_state_names(model)
    for name, tensor in model.state_dict().items():
        if name in bn_names and BN_MODE == "group":
            side = "group"
        elif name in bn_names and BN_MODE == "fedbn":
            side = "private"
        else:
            side = _state_side(name)
        target = {"global": global_state, "group": group_state,
                  "private": private_state}[side]
        target[name] = tensor.detach().cpu().clone()
    return global_state, group_state, private_state


def load_state(model, state):
    model.load_state_dict(state, strict=False)


class ACPPNet(nn.Module):
    """Shared backbone + parent branch + group fine branch + bounded residual."""

    def __init__(self, backbone, backbone_dim, num_classes, dim=128,
                 residual_scale=0.5, residual_mlp=False):
        super(ACPPNet, self).__init__()
        self.backbone = backbone
        self.backbone_dim = int(backbone_dim)
        self.num_classes = int(num_classes)
        self.dim = int(dim)
        self.residual_scale = float(residual_scale)
        self.parent_proj = nn.Linear(self.backbone_dim, self.dim)
        self.parent_head = nn.Linear(self.dim, 2)
        self.fine_proj = nn.Linear(self.backbone_dim, self.dim)
        if residual_mlp:
            hidden = max(32, int(dim) // 2)
            self.residual = nn.Sequential(
                nn.Linear(self.backbone_dim, hidden),
                nn.ReLU(inplace=True),
                nn.Linear(hidden, self.num_classes),
            )
            last = self.residual[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        else:
            self.residual = nn.Linear(self.backbone_dim, self.num_classes)
            nn.init.zeros_(self.residual.weight)
            nn.init.zeros_(self.residual.bias)

    def forward(self, x, mask=None, protos=None, tau=0.1, avail=None,
                residual_scale=None, residual_center=False):
        h = self.backbone(x, mask)
        parent = self.parent_proj(h)
        coarse_logits = self.parent_head(parent)
        z = F.normalize(self.fine_proj(h), dim=1)
        if protos is None:
            return {"shared_embedding": z, "parent_embedding": parent,
                    "coarse_logits": coarse_logits}
        protos = F.normalize(protos.to(z.device), dim=1)
        cos_logits = z @ protos.t() / max(float(tau), 1e-6)
        scale = self.residual_scale if residual_scale is None else float(residual_scale)
        residual = scale * torch.tanh(self.residual(h))
        if avail is not None:
            av = avail.to(residual.device).unsqueeze(0)
            residual = residual * av
            if residual_center:
                denom = av.sum(dim=1, keepdim=True).clamp_min(1.0)
                mean_r = (residual * av).sum(dim=1, keepdim=True) / denom
                residual = (residual - mean_r) * av
        fine_logits = cos_logits + residual
        return {"fine_logits": fine_logits, "cos_logits": cos_logits,
                "residual": residual, "shared_embedding": z,
                "parent_embedding": parent, "coarse_logits": coarse_logits,
                "prototype_embedding": z}


class ACPPClient(object):
    def __init__(self, client_id, model, loaders, device, normal_index, cfg,
                 group_id, group_clients):
        self.client_id = client_id
        self.model = model.to(device)
        self.loaders = loaders
        self.device = device
        self.normal_index = int(normal_index)
        self.num_classes = len(loaders["train"].dataset.class_names)
        self.class_names = list(loaders["train"].dataset.class_names)
        desc = load_client_desc(os.path.dirname(loaders["train"].dataset.inputs_path))
        self.seen_class_ids = [int(c) for c in (desc.get("seen_class_ids")
                                                or list(range(self.num_classes)))]
        self.seen_set = set(self.seen_class_ids)
        self.group_id = group_id
        self.group_clients = list(group_clients)
        fed = cfg.get("federated", {})
        self.local_epochs = int(fed.get("local_epochs", 1))
        self.max_batches = int(fed.get("max_batches", 0) or 0)
        self.lr = float(fed.get("learning_rate", 1e-3))
        self.wd = float(fed.get("weight_decay", 0.0))
        self.num_examples = len(loaders["train"].dataset)
        self.tau = float(cfg.get("acpp", {}).get("tau", 0.1))
        self.residual_l2 = float(cfg.get("acpp", {}).get("residual_l2", 0.0))
        self.coarse_weight = float(cfg.get("acpp", {}).get("coarse_weight", 1.0))
        self.visibility = bool(cfg.get("acpp", {}).get("visibility", False))
        self.residual_scale = float(cfg.get("acpp", {}).get("residual_scale", 0.5))
        self.residual_center = bool(cfg.get("acpp", {}).get("residual_center", False))
        self.fedprox_mu = float(fed.get("fedprox_mu", 0.0) or 0.0)
        self.align_weight = float(cfg.get("acpp", {}).get("align_weight", 0.0) or 0.0)
        self.align_tau = float(cfg.get("acpp", {}).get("align_tau", 0.1) or 0.1)

    def _optimizer(self):
        params = [p for p in self.model.parameters() if p.requires_grad]
        return torch.optim.Adam(params, lr=self.lr, weight_decay=self.wd)

    def _avail(self):
        avail = torch.zeros(self.num_classes, dtype=torch.float32, device=self.device)
        for c in self.seen_class_ids:
            if 0 <= int(c) < self.num_classes:
                avail[int(c)] = 1.0
        return avail

    def train_round(self, protos, pseudo_protos, cfg, reference_state=None,
                    peer_protos=None):
        self.model.train()
        opt = self._optimizer()
        peer_mat, peer_valid = None, None
        if peer_protos and self.align_weight > 0:
            peer_mat = torch.zeros(self.num_classes, self.model.dim, device=self.device)
            peer_valid = torch.zeros(self.num_classes, dtype=torch.bool, device=self.device)
            for c, v in peer_protos.items():
                if 0 <= int(c) < self.num_classes:
                    peer_mat[int(c)] = v.to(self.device)
                    peer_valid[int(c)] = True
            peer_mat = F.normalize(peer_mat, dim=1)
        prox_refs = []
        if self.fedprox_mu > 0 and reference_state:
            for name, param in self.model.named_parameters():
                if not (name.startswith(GLOBAL_PREFIXES) or name.startswith(GROUP_PREFIXES)):
                    continue
                ref = reference_state.get(name)
                if ref is not None:
                    prox_refs.append((param, ref.to(param.device)))
        totals = {"loss": 0.0, "fine": 0.0, "coarse": 0.0, "res": 0.0, "prox": 0.0}
        n = 0
        # One pseudo-hidden class per round, not per batch: this gives a clean
        # episode whose class statistics can be excluded from the next server round.
        episode_hide = None
        if self.visibility and pseudo_protos:
            candidates = [c for c in pseudo_protos
                          if c in self.seen_set and c != self.normal_index]
            if candidates:
                episode_hide = int(random.choice(candidates))
        self.last_hidden = episode_hide
        for _epoch in range(self.local_epochs):
            for step, batch in enumerate(self.loaders["train"]):
                if self.max_batches and step >= self.max_batches:
                    break
                x, local_y, semantic_y, mask = batch
                x = x.to(self.device, non_blocking=True)
                mask = mask.to(self.device, non_blocking=True)
                y = local_y.reshape(-1).long().to(self.device)
                parent_y = semantic_y.reshape(-1).long().to(self.device)
                cur_protos = protos
                real_avail = self._avail()
                avail = real_avail
                if episode_hide is not None:
                    cur_protos = protos.clone()
                    cur_protos[episode_hide] = pseudo_protos[episode_hide].to(self.device)
                    avail = avail.clone()
                    avail[episode_hide] = 0.0
                out = self.model(x, mask, cur_protos, self.tau, avail,
                                 self.residual_scale, self.residual_center)
                # Do not treat real local-missing classes as softmax negatives.
                fine_logits = out["fine_logits"]
                real_missing = (real_avail < 0.5).unsqueeze(0)
                fine_logits = fine_logits.masked_fill(real_missing, -1e9)
                loss = F.cross_entropy(fine_logits, y)
                fine_val = float(loss.detach().item())
                if peer_mat is not None:
                    z_norm = F.normalize(out["shared_embedding"], dim=1)
                    align_logits = z_norm @ peer_mat.t() / self.align_tau
                    align_logits = align_logits.masked_fill(~peer_valid.unsqueeze(0), -1e9)
                    row_ok = peer_valid[y]
                    if bool(row_ok.any()):
                        align_loss = F.cross_entropy(align_logits[row_ok], y[row_ok])
                        loss = loss + self.align_weight * align_loss
                        totals["align"] = totals.get("align", 0.0) + float(
                            align_loss.detach().item()) * int(row_ok.sum())
                if self.coarse_weight > 0:
                    coarse = F.cross_entropy(out["coarse_logits"], parent_y)
                    loss = loss + self.coarse_weight * coarse
                    totals["coarse"] += float(coarse.detach().item()) * y.numel()
                if self.residual_l2 > 0:
                    r = out["residual"]
                    reg = (r ** 2).mean()
                    loss = loss + self.residual_l2 * reg
                    totals["res"] += float(reg.detach().item()) * y.numel()
                if prox_refs:
                    prox = sum(((p - ref) ** 2).sum() for p, ref in prox_refs)
                    loss = loss + 0.5 * self.fedprox_mu * prox
                    totals["prox"] += float(prox.detach().item()) * y.numel()
                opt.zero_grad()
                loss.backward()
                opt.step()
                totals["loss"] += float(loss.detach().item()) * y.numel()
                totals["fine"] += fine_val * y.numel()
                n += int(y.numel())
        return dict((k, v / max(1, n)) for k, v in totals.items())

    @torch.no_grad()
    def collect_stats(self, exclude=None):
        self.model.eval()
        exclude = set(int(c) for c in (exclude or []))
        sums = torch.zeros(self.num_classes, self.model.dim, device=self.device)
        counts = torch.zeros(self.num_classes, device=self.device)
        psum = torch.zeros(2, self.model.dim, device=self.device)
        pcount = torch.zeros(2, device=self.device)
        for batch in self.loaders["train"]:
            x, y, sem, mask = batch
            x = x.to(self.device, non_blocking=True)
            mask = mask.to(self.device, non_blocking=True)
            h = self.model.backbone(x, mask)
            z = F.normalize(self.model.fine_proj(h), dim=1)
            labels = y.reshape(-1).long().to(self.device)
            keep = torch.ones_like(labels, dtype=torch.bool)
            for c in exclude:
                keep &= (labels != c)
            if bool(keep.any()):
                kept = labels[keep]
                sums.index_add_(0, kept, z[keep])
                counts.index_add_(0, kept, torch.ones_like(kept, dtype=torch.float32))
                # Parent anchors must live in the SAME fine_proj space as the
                # class prototypes; otherwise graph messages add vectors from two
                # unrelated linear subspaces (audit B3).  Exclude the hidden
                # fine class from the parent statistics too (G01).
                plabels = sem.reshape(-1).long().to(self.device)[keep]
                psum.index_add_(0, plabels, z[keep])
                pcount.index_add_(0, plabels, torch.ones_like(plabels, dtype=torch.float32))
        means = {}
        for c in range(self.num_classes):
            if float(counts[c]) > 0:
                means[c] = F.normalize((sums[c] / counts[c]).unsqueeze(0), dim=1).squeeze(0)
        pmeans = {}
        for p in range(2):
            if float(pcount[p]) > 0:
                pmeans[p] = F.normalize((psum[p] / pcount[p]).unsqueeze(0), dim=1).squeeze(0)
        return means, counts.detach().cpu(), pmeans

    def calibrate(self, protos, epochs=10, lr=1e-3):
        """Post-hoc seen calibration: freeze backbone/group projection/prototypes, train only residual."""
        params = [p for n, p in self.model.named_parameters() if n.startswith("residual.")]
        if not params:
            return
        for p in self.model.parameters():
            p.requires_grad = False
        for p in params:
            p.requires_grad = True
        opt = torch.optim.Adam(params, lr=lr)
        best, best_val = None, -1.0
        avail = self._avail()
        real_missing = (avail < 0.5).unsqueeze(0)
        for _epoch in range(int(epochs)):
            self.model.eval()
            for batch in self.loaders["train"]:
                x, y, _s, mask = batch
                x = x.to(self.device, non_blocking=True)
                mask = mask.to(self.device, non_blocking=True)
                y = y.reshape(-1).long().to(self.device)
                out = self.model(x, mask, protos, self.tau, avail,
                                 self.residual_scale, self.residual_center)
                logits = out["fine_logits"].masked_fill(real_missing, -1e9)
                loss = F.cross_entropy(logits, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
            vm = self.evaluate(protos, split="val")
            v = float(vm["macro_f1"])
            if v > best_val:
                best_val = v
                best = {n: p.detach().clone() for n, p in self.model.named_parameters()
                        if n.startswith("residual.")}
        if best:
            with torch.no_grad():
                for n, p in self.model.named_parameters():
                    if n in best:
                        p.copy_(best[n])
        for p in self.model.parameters():
            p.requires_grad = True
        return best_val

    @torch.no_grad()
    def evaluate(self, protos, split="test"):
        self.model.eval()
        probs, labels = [], []
        for batch in self.loaders[split]:
            x, y, _s, mask = batch
            x = x.to(self.device, non_blocking=True)
            mask = mask.to(self.device, non_blocking=True)
            out = self.model(x, mask, protos, self.tau, self._avail(),
                             self.residual_scale, self.residual_center)
            probs.append(torch.softmax(out["fine_logits"], dim=1).cpu().numpy())
            labels.append(y.reshape(-1).long().numpy())
        return multiclass_metrics(np.concatenate(labels), np.concatenate(probs),
                                  class_names=self.class_names)


class ACPPServer(object):
    def __init__(self, clients, cfg, log):
        self.clients = clients
        self.cfg = cfg
        self.log = log
        self.acfg = cfg.get("acpp", {})
        self.tau_a = float(self.acfg.get("tau_affinity", 0.1))
        self.beta = float(self.acfg.get("domain_offset_beta", 1.0))
        self.parent_alpha = float(self.acfg.get("parent_affinity", 0.5))
        self.graph_enabled = bool(self.acfg.get("graph", True))
        self.graph_mode = str(self.acfg.get("graph_mode", "donor")).lower()
        self.visibility = bool(self.acfg.get("visibility", False))
        self.protos = {}
        self.pseudo = {}
        self.stats = {}
        self.avail = {}
        self.best = None
        self.history = []

    def _weighted_average(self, states, weights):
        out = {}
        keys = states[0].keys()
        for name in keys:
            vals = [s[name].float() for s in states]
            w = torch.tensor(weights, dtype=torch.float32)
            if name.endswith("num_batches_tracked"):
                out[name] = vals[0].to(torch.long)
            else:
                out[name] = (torch.stack(vals, 0) * w.view(-1, *([1] * (vals[0].dim())))).sum(0) / w.sum()
        return out

    def aggregate(self):
        # global parameters: all clients; group fine projection: within taxonomy group.
        global_states, global_weights = [], []
        group_buckets = {}
        for cid in sorted(self.clients):
            c = self.clients[cid]
            gs, grs, _ps = split_state(c.model)
            global_states.append(gs)
            global_weights.append(float(c.num_examples))
            group_buckets.setdefault(c.group_id, []).append((c, grs))
        new_global = self._weighted_average(global_states, global_weights)
        for gid, entries in group_buckets.items():
            states = [e[1] for e in entries]
            weights = [float(e[0].num_examples) for e in entries]
            new_group = self._weighted_average(states, weights)
            for c, _ in entries:
                load_state(c.model, new_group)
        # Every client receives the global state once.
        for cid in sorted(self.clients):
            load_state(self.clients[cid].model, new_global)

    def _groups(self):
        groups = {}
        for cid, c in self.clients.items():
            groups.setdefault(c.group_id, []).append(cid)
        return groups

    def _donor_proto(self, target_id, cls, use_graph=True, exclude_self=True):
        """Graph-propagated (or simple count-weighted) donor prototype.

        ``use_graph=False`` is the explicit "no graph" ablation: same donor
        information, but no affinity / domain offset / parent weighting.
        """
        target = self.clients[target_id]
        group = [self.clients[c] for c in sorted(self._groups()[target.group_id])]
        donors = [c for c in group
                  if (not exclude_self or c.client_id != target_id)
                  and cls in self.stats[c.client_id][0]]
        if not donors:
            return None
        tmeans = self.stats[target_id][0]
        vals, log_ws, deltas = [], [], []
        for donor in donors:
            dmeans = self.stats[donor.client_id][0]
            count = float(self.stats[donor.client_id][1][cls].item())
            shared = sorted(set(tmeans) & set(dmeans))
            delta = torch.zeros_like(dmeans[cls])
            log_w = float(np.log(count + 1.0))
            if use_graph and shared:
                sims = [float((tmeans[s] * dmeans[s]).sum()) for s in shared]
                log_w = float(np.mean(sims)) / max(self.tau_a, 1e-6)
                delta = torch.stack([tmeans[s] - dmeans[s] for s in shared]).mean(0)
            if use_graph:
                tp = self.parent_stats.get(target_id, {})
                dp = self.parent_stats.get(donor.client_id, {})
                pshared = sorted(set(tp) & set(dp))
                if pshared:
                    psim = float(np.mean([float((tp[k] * dp[k]).sum()) for k in pshared]))
                    log_w += self.parent_alpha * psim
            vals.append(dmeans[cls].to(target.device))
            log_ws.append(float(log_w))
            deltas.append(delta.to(target.device))
        mx = max(log_ws)
        ws = [float(np.exp(v - mx)) for v in log_ws]
        wsum = sum(ws)
        beta = self.beta if use_graph else 0.0
        agg = sum((w / wsum) * (v + beta * d)
                  for v, w, d in zip(vals, ws, deltas))
        return F.normalize(agg.unsqueeze(0), dim=1).squeeze(0)

    def _parent_for_group(self, cids):
        """Aggregate parent anchors only within one taxonomy group.

        fine_proj is group-private (GROUP_PREFIXES), so parent vectors from
        different groups live in different coordinate systems.  Averaging them
        across groups is invalid even though the dimensions match.
        """
        acc = {}
        for cid in cids:
            for p, v in self.parent_stats.get(cid, {}).items():
                acc.setdefault(p, []).append(v)
        out = {}
        for p, vals in acc.items():
            out[p] = F.normalize(torch.stack(vals).mean(0).unsqueeze(0),
                                 dim=1).squeeze(0)
        return out

    def _graph_tables(self):
        """Explicit taxonomy graphs.

        graph44: one explicit client-class-parent graph per taxonomy group;
        perclient: one label graph per client with parent anchors.
        Both use only within-group fine edges and parent-only cross-group semantics.
        """
        class_tables = {}
        for gid, cids in self._groups().items():
            parent_global = self._parent_for_group(cids)
            cids = sorted(cids)
            clients = [self.clients[c] for c in cids]
            K = clients[0].num_classes
            dim = clients[0].model.dim
            means = [self.stats[c][0] for c in cids]
            normal_index = clients[0].normal_index
            vis = torch.zeros(len(cids), K, device=clients[0].device)
            for i, m in enumerate(means):
                for c in m:
                    vis[i, int(c)] = 1.0
            # class base: mean of local means per class (donor target); zeros if absent
            class_base = torch.zeros(K, dim, device=clients[0].device)
            for c in range(K):
                vals = [means[i][c] for i in range(len(cids)) if c in means[i]]
                if vals:
                    class_base[c] = torch.stack(vals).mean(0)
            class_base = F.normalize(class_base, dim=1)
            # client base: mean of visible class nodes
            client_base = []
            for i, m in enumerate(means):
                vals = [class_base[int(c)] for c in m]
                client_base.append(torch.stack(vals).mean(0) if vals else torch.zeros(dim, device=clients[0].device))
            client_base = F.normalize(torch.stack(client_base), dim=1)
            # parent anchors (global parent prototypes)
            parent = torch.zeros(2, dim, device=clients[0].device)
            for p in (0, 1):
                if p in parent_global:
                    parent[p] = parent_global[p].to(parent.device)
            # each class points to Normal (index 0) or Fault (index 1)
            pidx = torch.tensor([0 if c == normal_index else 1 for c in range(K)],
                                dtype=torch.long, device=clients[0].device)
            class1 = F.normalize(
                class_base + parent[pidx] * 0.5 +
                (vis.t() @ client_base) / vis.sum(0, keepdim=True).t().clamp_min(1.0) * 0.5,
                dim=1)
            client1 = F.normalize(
                client_base + 0.5 * (vis @ class1) /
                vis.sum(1, keepdim=True).clamp_min(1.0), dim=1)
            sim = F.normalize(class1, dim=1) @ F.normalize(class1, dim=1).t()
            sim.fill_diagonal_(-1e9)
            neigh = torch.softmax(sim / 0.1, dim=1) @ class1
            # Complete the alternating client -> class -> client message:
            # client1 is computed above and must actually be used (G02).
            client_msg = (vis.t() @ client1) / vis.sum(0, keepdim=True).t().clamp_min(1.0)
            class2 = F.normalize(
                class1 + 0.5 * neigh + 0.5 * parent[pidx] + 0.25 * client_msg,
                dim=1)
            if self.graph_mode == "perclient":
                tables = {}
                for i, cid in enumerate(cids):
                    table = torch.zeros(K, dim, device=clients[0].device)
                    for c in range(K):
                        if c in means[i]:
                            table[c] = means[i][c]
                        else:
                            donor = self._donor_proto(cid, c, use_graph=True, exclude_self=True)
                            if donor is not None:
                                table[c] = donor.to(table.device)
                            else:
                                table[c] = parent[pidx[c]]
                    table = F.normalize(table, dim=1)
                    simc = F.normalize(table, dim=1) @ F.normalize(table, dim=1).t()
                    simc.fill_diagonal_(-1e9)
                    neighc = torch.softmax(simc / 0.1, dim=1) @ table
                    refined = F.normalize(table + 0.4 * neighc + 0.2 * parent[pidx], dim=1)
                    for c in range(K):
                        if c not in means[i]:
                            table[c] = refined[c]
                    tables[cid] = table
                class_tables.update(tables)
            else:
                for i, cid in enumerate(cids):
                    table = torch.zeros(K, dim, device=clients[0].device)
                    for c in range(K):
                        if c in means[i]:
                            table[c] = means[i][c]
                        else:
                            table[c] = class2[c]
                    class_tables[cid] = F.normalize(table, dim=1)
        return class_tables

    def build_tables(self, exclude_by_client=None):
        exclude_by_client = exclude_by_client or {}
        self.stats = {}
        self.parent_stats = {}
        for cid in sorted(self.clients):
            means, counts, pmeans = self.clients[cid].collect_stats(
                exclude=exclude_by_client.get(cid))
            self.stats[cid] = (means, counts)
            self.parent_stats[cid] = pmeans
        self.protos = {}
        self.pseudo = {}
        self.avail = {}
        graph_tables = (self._graph_tables()
                        if self.graph_mode in ("graph44", "perclient") else {})
        self.peer_protos = {}
        for cid in sorted(self.clients):
            c = self.clients[cid]
            peer = {}
            for cls in range(c.num_classes):
                p = self._donor_proto(cid, cls, use_graph=self.graph_enabled,
                                      exclude_self=True)
                if p is not None:
                    peer[cls] = p.detach()
            self.peer_protos[cid] = peer
        for cid in sorted(self.clients):
            c = self.clients[cid]
            means = self.stats[cid][0]
            table = torch.zeros(c.num_classes, c.model.dim, device=c.device)
            avail = torch.zeros(c.num_classes, dtype=torch.float32, device=c.device)
            for cls in range(c.num_classes):
                if cls in means:
                    table[cls] = means[cls]
                    avail[cls] = 1.0
                else:
                    if cid in graph_tables:
                        p = graph_tables[cid][cls]
                    else:
                        p = self._donor_proto(cid, cls, use_graph=self.graph_enabled,
                                              exclude_self=True)
                    if p is None:
                        # fallback: mean of all visible fault prototypes in the same group
                        fault = [v for k, v in means.items() if k != c.normal_index]
                        p = (torch.stack(fault).mean(0) if fault
                             else torch.zeros(c.model.dim, device=c.device))
                    table[cls] = p
                    avail[cls] = 0.0
            self.protos[cid] = F.normalize(table, dim=1)
            self.avail[cid] = avail
            # pseudo prototypes for visibility episodes.  Independent of graph mode:
            # no-graph still uses simple count-weighted donor averaging.
            pseudo = {}
            if self.visibility:
                for cls in c.seen_set:
                    if int(cls) == c.normal_index:
                        continue
                    p = self._donor_proto(cid, cls, use_graph=self.graph_enabled,
                                          exclude_self=True)
                    if p is not None:
                        pseudo[int(cls)] = p.detach()
            self.pseudo[cid] = pseudo

    def evaluate(self, split="val"):
        per_client = {}
        for cid in sorted(self.clients):
            m = self.clients[cid].evaluate(self.protos[cid], split=split)
            per_client[cid] = m
        return per_client, aggregate_client_metrics(per_client)

    def _source_scores(self, per_client):
        """Source-macro all/seen/unseen over taxonomy groups."""
        groups = self._groups()
        all_vals, seen_vals, unseen_vals = [], [], []
        for gid, cids in groups.items():
            g_all, g_seen, g_unseen = [], [], []
            for cid in cids:
                m = per_client[cid]
                c = self.clients[cid]
                names = c.class_names
                f1 = m.get("per_class_f1", {})
                seen_ids = sorted(c.seen_set)
                unseen_ids = [i for i in range(c.num_classes) if i not in c.seen_set]
                def _macro(ids):
                    vals = [f1.get(names[i], 0.0) for i in ids]
                    return float(np.mean(vals)) if vals else float("nan")
                g_all.append(float(m["macro_f1"]))
                if seen_ids:
                    g_seen.append(_macro(seen_ids))
                if unseen_ids:
                    g_unseen.append(_macro(unseen_ids))
            all_vals.append(float(np.mean(g_all)))
            if g_seen:
                seen_vals.append(float(np.mean(g_seen)))
            if g_unseen:
                unseen_vals.append(float(np.mean(g_unseen)))
        return {"all": float(np.mean(all_vals)),
                "seen": float(np.mean(seen_vals)) if seen_vals else float("nan"),
                "unseen": float(np.mean(unseen_vals)) if unseen_vals else float("nan"),
                "groups_all": all_vals}

    def _snapshot(self):
        return {"models": {cid: {k: v.detach().cpu().clone()
                                  for k, v in self.clients[cid].model.state_dict().items()}
                           for cid in self.clients},
                "protos": {cid: p.detach().cpu().clone() for cid, p in self.protos.items()},
                "pseudo": {cid: {k: v.detach().cpu().clone() for k, v in d.items()}
                           for cid, d in self.pseudo.items()},
                "avail": {cid: a.detach().cpu().clone() for cid, a in self.avail.items()}}

    def _restore(self, snap):
        for cid in self.clients:
            self.clients[cid].model.load_state_dict(snap["models"][cid], strict=False)
        self.protos = {cid: p.to(self.clients[cid].device) for cid, p in snap["protos"].items()}
        self.pseudo = {cid: {k: v.to(self.clients[cid].device) for k, v in d.items()}
                       for cid, d in snap["pseudo"].items()}
        self.avail = {cid: a.to(self.clients[cid].device) for cid, a in snap["avail"].items()}

    def fit(self, rounds):
        # initial global model is already identical across clients; initialize tables
        self.aggregate()
        self.build_tables()
        self.best = {"round": -1, "val": -1.0, "snap": None}
        for rnd in range(rounds):
            t0 = time.time()
            logs = {}
            hidden_by_client = {}
            for cid in sorted(self.clients):
                c = self.clients[cid]
                gs, grs, _ps = split_state(c.model)
                reference = dict(gs)
                reference.update(grs)
                logs[cid] = c.train_round(
                    self.protos[cid], self.pseudo[cid], self.cfg,
                    reference_state=reference,
                    peer_protos=self.peer_protos.get(cid))
                hidden_by_client[cid] = ([c.last_hidden]
                                         if getattr(c, "last_hidden", None) is not None
                                         else [])
            self.aggregate()
            self.build_tables(exclude_by_client=hidden_by_client)
            # Visibility episodes exclude a fine class only for the *training*
            # tables. Validation and the selected checkpoint must use the
            # clean (full-statistics) prototypes, otherwise self.protos[cid]
            # for the hidden class is a fallback donor value at snapshot time.
            had_hidden = any(bool(v) for v in hidden_by_client.values())
            if had_hidden:
                self.build_tables()
            pv, vs = self.evaluate("val")
            sm = self._source_scores(pv)
            metric = str(self.acfg.get("selection_metric", "client_macro_f1"))
            v = float(sm["all"] if metric == "source_macro"
                      else vs["client_macro_f1"])
            self.history.append({"round": rnd, "val": v,
                                 "val_source_all": float(sm["all"]),
                                 "val_source_seen": float(sm["seen"]),
                                 "val_source_unseen": float(sm["unseen"]),
                                 "train": {k: float(np.mean([x[k] for x in logs.values()]))
                                           for k in logs[sorted(logs)[0]]},
                                 "time": time.time() - t0})
            if v > self.best["val"]:
                self.best = {"round": rnd, "val": v, "snap": self._snapshot()}
            if had_hidden:
                # Next local round still needs the episode-excluded tables.
                self.build_tables(exclude_by_client=hidden_by_client)
            self.log("[r %03d] val=%.4f best=%.4f (%.1fs)" %
                     (rnd, v, self.best["val"], time.time() - t0))
        if self.best["snap"] is not None:
            self._restore(self.best["snap"])
        if bool(self.acfg.get("post_calibrate", False)):
            for cid in sorted(self.clients):
                self.clients[cid].calibrate(self.protos[cid],
                                            epochs=int(self.acfg.get("calibrate_epochs", 10)))
        per_client, summary = self.evaluate("test")
        return per_client, summary


def build_experiment(cfg, base_dir=None, setting=None, clients=None, device_spec="auto"):
    loaders = build_client_loaders(cfg, base_dir=base_dir, setting=setting, clients=clients)
    device = resolve_device(device_spec)
    first = loaders[sorted(loaders)[0]]["train"].dataset
    mc = cfg.get("model", {})
    params = dict(mc.get("params", {}))
    out_dim = int(params.get("backbone_out_dim", 128))
    backbone = build_backbone(mc.get("backbone", "smallcnn"),
                              width=int(params.get("width", 24)), out_dim=out_dim,
                              dropout=float(params.get("backbone_dropout", 0.0)))
    with torch.no_grad():
        backbone_dim = int(backbone(torch.zeros(2, first.sequence_length,
                                                first.num_features)).shape[1])
    dim = int(cfg.get("acpp", {}).get("dim", params.get("shared_dim", 128)))
    # Build a probe with the first client's class count; copy shared parts to all.
    probe = ACPPNet(backbone, backbone_dim, len(first.class_names), dim=dim,
                    residual_scale=float(cfg.get("acpp", {}).get("residual_scale", 0.5)),
                    residual_mlp=bool(cfg.get("acpp", {}).get("residual_mlp", False)))
    ref_global, ref_group, _ = split_state(probe)
    group_ref = {}
    models = {}
    for cid in sorted(loaders):
        ds = loaders[cid]["train"].dataset
        k = len(ds.class_names)
        b = copy.deepcopy(probe.backbone)
        m = ACPPNet(b, backbone_dim, k, dim=dim,
                    residual_scale=float(cfg.get("acpp", {}).get("residual_scale", 0.5)),
                    residual_mlp=bool(cfg.get("acpp", {}).get("residual_mlp", False)))
        load_state(m, ref_global)
        gid = hashlib.sha1("|".join(ds.class_names).encode("utf-8")).hexdigest()[:8]
        if gid not in group_ref:
            group_ref[gid] = split_state(m)[1]
        load_state(m, group_ref[gid])
        models[cid] = m
    groups = {}
    group_of = {}
    for cid, ds in sorted(loaders.items(), key=lambda kv: kv[0]):
        names = tuple(ds["train"].dataset.class_names)
        gid = hashlib.sha1("|".join(names).encode("utf-8")).hexdigest()[:8]
        group_of[cid] = gid
        groups.setdefault(gid, []).append(cid)
    return loaders, models, device, backbone_dim, group_of, groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--setting", default="Setting1_M_clean")
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--acpp-graph", dest="acpp_graph", action="store_true",
                    default=None, help="enable graph propagation (default from config)")
    ap.add_argument("--no-acpp-graph", dest="acpp_graph", action="store_false",
                    default=None, help="simple count-weighted donor average, no graph")
    ap.add_argument("--domain-offset-beta", type=float, default=None)
    ap.add_argument("--residual-scale", type=float, default=None)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--tau-affinity", type=float, default=None)
    ap.add_argument("--visibility", action="store_true", default=None)
    ap.add_argument("--coarse-weight", type=float, default=None)
    ap.add_argument("--residual-l2", type=float, default=None)
    ap.add_argument("--residual-center", action="store_true", default=None)
    ap.add_argument("--parent-affinity", type=float, default=None)
    ap.add_argument("--bn-mode", default=None, choices=["group", "fedbn", "global"])
    ap.add_argument("--graph-mode", default=None,
                    choices=["donor", "graph44", "perclient"])
    ap.add_argument("--residual-mlp", action="store_true", default=None)
    ap.add_argument("--align-weight", type=float, default=None)
    ap.add_argument("--align-tau", type=float, default=None)
    ap.add_argument("--post-calibrate", action="store_true", default=None)
    ap.add_argument("--selection-metric", default=None,
                    choices=["client_macro_f1", "source_macro"])
    ap.add_argument("--fedprox-mu", type=float, default=None)
    ap.add_argument("--local-epochs", type=int, default=None)
    ap.add_argument("--max-batches", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg.setdefault("acpp", {})
    # Defaults belong to the config; explicit CLI values override only when provided.
    acpp_defaults = {
        "graph": True,
        "domain_offset_beta": 0.0,
        "residual_scale": 0.5,
        "tau": 0.1,
        "tau_affinity": 0.1,
        "visibility": False,
        "coarse_weight": 1.0,
        "residual_l2": 0.0,
        "residual_center": False,
        "parent_affinity": 0.5,
        "bn_mode": "group",
        "graph_mode": "donor",
        "residual_mlp": False,
        "align_weight": 0.0,
        "align_tau": 0.1,
        "post_calibrate": False,
        "selection_metric": "client_macro_f1",
    }
    for key, value in acpp_defaults.items():
        cfg["acpp"].setdefault(key, value)
    cli_values = {
        "graph": args.acpp_graph,
        "domain_offset_beta": args.domain_offset_beta,
        "residual_scale": args.residual_scale,
        "tau": args.tau,
        "tau_affinity": args.tau_affinity,
        "visibility": args.visibility,
        "coarse_weight": args.coarse_weight,
        "residual_l2": args.residual_l2,
        "residual_center": args.residual_center,
        "parent_affinity": args.parent_affinity,
        "bn_mode": args.bn_mode,
        "graph_mode": args.graph_mode,
        "residual_mlp": args.residual_mlp,
        "align_weight": args.align_weight,
        "align_tau": args.align_tau,
        "post_calibrate": args.post_calibrate,
        "selection_metric": args.selection_metric,
    }
    for key, value in cli_values.items():
        if value is not None:
            cfg["acpp"][key] = value
    set_bn_mode(cfg["acpp"]["bn_mode"])
    if cfg["acpp"]["graph_mode"] in ("graph44", "perclient"):
        cfg["acpp"]["graph"] = True
    if args.fedprox_mu is not None:
        cfg.setdefault("federated", {})["fedprox_mu"] = float(args.fedprox_mu)
    if args.local_epochs is not None:
        cfg.setdefault("federated", {})["local_epochs"] = int(args.local_epochs)
    if args.max_batches is not None:
        cfg.setdefault("federated", {})["max_batches"] = int(args.max_batches)
    set_seed(args.seed)
    loaders, models, device, backbone_dim, group_of, groups = build_experiment(
        cfg, setting=args.setting, device_spec=args.device)
    normal_index = int(cfg.get("task", {}).get("normal_local_index", 0))
    clients = {}
    for cid in sorted(loaders):
        clients[cid] = ACPPClient(cid, models[cid], loaders[cid], device,
                                  normal_index, cfg, group_of[cid],
                                  groups[group_of[cid]])
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(str(msg))

    log("=" * 78)
    log("ACPP: setting=%s clients=%d groups=%d rounds=%d graph=%s visibility=%s bn=%s"
        % (args.setting, len(clients), len(groups), args.rounds,
           cfg["acpp"]["graph"], cfg["acpp"]["visibility"], cfg["acpp"]["bn_mode"]))
    log("data=%s" % resolve_setting_dir(cfg, base_dir=None, setting=args.setting))
    server = ACPPServer(clients, cfg, log)
    per_client, summary = server.fit(int(args.rounds))
    log("=" * 78)
    log("TEST: client_macro_f1=%.4f worst=%.4f(%s)" % (
        summary["client_macro_f1"], summary["worst_client_f1"],
        summary["worst_client_id_f1"]))
    # source-macro over taxonomy groups, split by seen/unseen.
    sm = server._source_scores(per_client)
    group_scores = {}
    for gid, cids in groups.items():
        group_scores[gid] = float(np.mean([per_client[c]["macro_f1"] for c in cids]))
    log("source-macro: all=%.4f seen=%.4f unseen=%.4f"
        % (sm["all"], sm["seen"], sm["unseen"]))
    log("source groups all: %s" % {k: round(v, 4) for k, v in group_scores.items()})
    os.makedirs(args.out, exist_ok=True)
    out = {"setting": args.setting, "seed": args.seed, "rounds": int(args.rounds),
           "test_per_client": per_client, "test_summary": summary,
           "source_macro": float(sm["all"]),
           "source_macro_seen": float(sm["seen"]),
           "source_macro_unseen": float(sm["unseen"]),
           "source_groups": group_scores, "history": server.history,
           "config": cfg, "args": vars(args)}
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "run.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    torch.save({"models": {cid: clients[cid].model.state_dict() for cid in clients},
                "protos": {cid: server.protos[cid].cpu() for cid in server.protos}},
               os.path.join(args.out, "best.pt"))


if __name__ == "__main__":
    main()
