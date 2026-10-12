"""FedCoSP 客户端：本地联合训练 + 上行统计量（spec §5 第 2、3 步）。

与基础 :class:`federated.client.FederatedClient` 的区别：

* 每轮从服务器**只接收共享状态**（共享投影 + coarse head）与公共原型库；私有 adapter 与
  本地 fine head 一直留在客户端，从不返回给服务器；
* 本地用六项联合损失训练（:func:`models.fedcosp_modules.fedcosp_loss`）；
* 训练结束后用 :func:`models.fedcosp_modules.collect_slot_stats` 生成**固定形状**的上行
  统计量（只有 normal 与 $M$ 个 Fault slot 的加权和与权重）；
* 评估同时给出 fine（本地 $K_i$ 类）与 coarse（Normal/Fault）指标，选优/判停只用 fine 的
  ``client_macro_f1``（spec §5 第 5 步）。
"""

import numpy as np
import torch

from federated.aggregation import fedprox_penalty
from federated.metrics import binary_metrics, multiclass_metrics
from federated.state_partition import load_shared_state, shared_state
from models.fedcosp_modules import check_weights, collect_slot_stats, detach_stats, fedcosp_loss


class FedCoSPClient(object):
    def __init__(self, client_id, model, loaders, cfg, device, projection, bank):
        self.client_id = client_id
        self.model = model
        self.loaders = loaders
        self.cfg = cfg
        self.device = device
        self.projection = projection
        self.bank = bank          # 服务器下发的公共原型库（这里只读）

        federated = cfg.get("federated", {})
        self.algorithm = str(federated.get("algorithm", "fedavg")).lower()
        self.local_epochs = int(federated.get("local_epochs", 1))
        self.optimizer_name = str(federated.get("optimizer", "radam")).lower()
        self.learning_rate = float(federated.get("learning_rate", 0.001))
        self.weight_decay = float(federated.get("weight_decay", 0.0))
        self.prox_mu = float(federated.get("fedprox_mu", 0.0))
        self.local_max_batches = int(federated.get("local_max_batches", 0))
        self.seed = cfg.get("seed")

        fedcosp = cfg.get("fedcosp", {})
        self.loss_weights = check_weights(fedcosp.get("loss_weights"))
        self.residual_budget = fedcosp.get("residual_budget")
        if self.residual_budget is None or str(self.residual_budget).upper() == "TBD":
            raise ValueError("fedcosp.residual_budget 仍未确定（TBD）：必须在实验前固定，"
                             "不能由代码给隐式默认值")
        self.topology_anchor = None      # 里程碑 3 才接入

        self.num_examples = len(loaders["train"].dataset)
        self.model.to(device)

    # ------------------------------------------------------------------ 工具
    def _seed_local(self, round_idx):
        if self.seed is None:
            return
        seed = int(self.seed) + 1000 * int(round_idx) + self._index()
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _index(self):
        digits = "".join(ch for ch in str(self.client_id) if ch.isdigit())
        return int(digits) if digits else 0

    def _make_optimizer(self):
        parameters = [p for p in self.model.parameters() if p.requires_grad]
        if not parameters:
            raise ValueError("%s 没有可训练参数" % self.client_id)
        if self.optimizer_name == "radam":
            return torch.optim.RAdam(parameters, lr=self.learning_rate,
                                     weight_decay=self.weight_decay)
        if self.optimizer_name == "adam":
            return torch.optim.Adam(parameters, lr=self.learning_rate,
                                    weight_decay=self.weight_decay)
        if self.optimizer_name == "adamw":
            return torch.optim.AdamW(parameters, lr=self.learning_rate,
                                     weight_decay=self.weight_decay)
        if self.optimizer_name == "sgd":
            return torch.optim.SGD(parameters, lr=self.learning_rate, momentum=0.9,
                                   weight_decay=self.weight_decay)
        raise ValueError("不支持的优化器：%s" % self.optimizer_name)

    # ------------------------------------------------------------------ 训练
    def train_round(self, shared, round_idx):
        """本地训练一轮；``shared`` 是服务器下发的共享状态（``None`` 表示不重置）。"""
        self._seed_local(round_idx)
        if shared is not None:
            load_shared_state(self.model, shared)
        self.model.train()
        optimizer = self._make_optimizer()

        total_loss = 0.0
        total_samples = 0
        batches = 0
        parts_sum = None
        for _epoch in range(self.local_epochs):
            for step, batch in enumerate(self.loaders["train"]):
                if self.local_max_batches and step >= self.local_max_batches:
                    break
                x, local_y, _semantic_y, padding_mask = batch
                x = x.to(self.device, non_blocking=True)
                mask = padding_mask.to(self.device, non_blocking=True)
                target = local_y.squeeze(1).long().to(self.device)

                optimizer.zero_grad()
                outputs = self.model(x, mask)
                loss, parts = fedcosp_loss(outputs, target, self.projection, self.bank,
                                           self.loss_weights, self.residual_budget,
                                           topology_anchor=self.topology_anchor)
                if self.algorithm == "fedprox" and shared is not None:
                    penalty = fedprox_penalty(self.model, shared, self.prox_mu)
                    if penalty is not None:
                        loss = loss + penalty
                loss.backward()
                optimizer.step()

                total_loss += float(loss.detach().item()) * int(target.shape[0])
                total_samples += int(target.shape[0])
                batches += 1
                if parts_sum is None:
                    parts_sum = dict(parts)
                else:
                    parts_sum = dict((key, parts_sum[key] + parts[key]) for key in parts_sum)

        if total_samples == 0:
            raise RuntimeError("%s 本轮没有训练样本" % self.client_id)
        averaged_parts = dict((key, value / float(batches)) for key, value in parts_sum.items())

        # 上行统计量：无梯度、eval 模式、与本地 K_i 无关（见 collect_slot_stats 的说明）
        stats = collect_slot_stats(lambda batch: self.model.embed(*self._split(batch)),
                                   self.loaders["train"], self.bank, self.projection,
                                   module=self.model)
        return {
            "client_id": self.client_id,
            "round": int(round_idx),
            "num_examples": int(self.num_examples),
            "trained_samples": int(total_samples),
            "batches": int(batches),
            "train_loss": total_loss / float(total_samples),
            "loss_parts": averaged_parts,
            "shared_state": shared_state(self.model),
            "stats": detach_stats(stats),
        }

    def _split(self, batch):
        x, _local_y, _semantic_y, padding_mask = batch
        return x.to(self.device, non_blocking=True), padding_mask.to(self.device,
                                                                    non_blocking=True)

    # ------------------------------------------------------------------ 评估
    def evaluate(self, split):
        """返回 fine（本地 $K_i$ 类）与 coarse（Normal/Fault）两套指标。"""
        if split not in self.loaders:
            raise ValueError("未知 split：%s" % split)
        self.model.eval()
        fine_labels, fine_probabilities = [], []
        coarse_labels, coarse_probabilities = [], []
        total_loss = 0.0
        total_samples = 0
        with torch.no_grad():
            for batch in self.loaders[split]:
                x, local_y, semantic_y, padding_mask = batch
                x = x.to(self.device, non_blocking=True)
                mask = padding_mask.to(self.device, non_blocking=True)
                target = local_y.squeeze(1).long().to(self.device)
                outputs = self.model(x, mask)
                loss, _parts = fedcosp_loss(outputs, target, self.projection, self.bank,
                                            self.loss_weights, self.residual_budget,
                                            topology_anchor=self.topology_anchor)
                total_loss += float(loss.detach().item()) * int(target.shape[0])
                total_samples += int(target.shape[0])
                fine_labels.append(target.detach().cpu().numpy())
                fine_probabilities.append(torch.softmax(outputs["fine_logits"],
                                                        dim=1).detach().cpu().numpy())
                coarse_labels.append(semantic_y.reshape(-1).long().numpy())
                coarse_probabilities.append(
                    torch.softmax(outputs["coarse_logits"], dim=1)[:, 1].detach().cpu().numpy())

        if total_samples == 0:
            raise RuntimeError("%s 的 %s 没有样本" % (self.client_id, split))
        fine = multiclass_metrics(np.concatenate(fine_labels),
                                  np.concatenate(fine_probabilities),
                                  class_names=self.loaders["train"].dataset.class_names)
        coarse = binary_metrics(np.concatenate(coarse_labels),
                                np.concatenate(coarse_probabilities))
        fine["loss"] = total_loss / float(total_samples)
        return {"client_id": self.client_id, "split": split, "metrics": fine, "coarse": coarse}
