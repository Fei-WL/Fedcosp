"""单客户端的局部训练与评估。

一个客户端持有自己的模型副本、三份 DataLoader 和本轮超参数：

* :meth:`train_round` 先从服务器下发的共享状态起步，跑 ``local_epochs`` 个本地 epoch，
  返回本轮结束后的状态与训练统计；聚合由服务器负责，客户端不感知其它客户端；
* :meth:`evaluate` 只用自己当前模型评估一个 split，返回指标字典。

``federated.local_max_batches`` 只用于代码门槛自检（限制每个 epoch 的批次数），
正式实验必须保持 0。
"""

import random

import numpy as np
import torch
import torch.nn as nn

from federated.aggregation import fedprox_penalty, get_trainable_state, load_trainable_state
from federated.metrics import binary_metrics, multiclass_metrics
from federated.model_io import forward_classification


def _client_index(client_id):
    digits = "".join(ch for ch in str(client_id) if ch.isdigit())
    return int(digits) if digits else 0


class FederatedClient(object):
    def __init__(self, client_id, model, loaders, cfg, device):
        self.client_id = client_id
        self.model = model
        self.loaders = loaders
        self.cfg = cfg
        self.device = device

        federated = cfg.get("federated", {})
        self.algorithm = str(federated.get("algorithm", "fedavg")).lower()
        self.local_epochs = int(federated.get("local_epochs", 1))
        self.optimizer_name = str(federated.get("optimizer", "radam")).lower()
        self.learning_rate = float(federated.get("learning_rate", 0.001))
        self.weight_decay = float(federated.get("weight_decay", 0.0))
        self.prox_mu = float(federated.get("fedprox_mu", 0.0))
        self.local_max_batches = int(federated.get("local_max_batches", 0))
        self.seed = cfg.get("seed")

        # 任务口径：shared = 共享语义二分类（normal/fault，用 semantic_y）；
        # local = 本客户端自己的 4/5 类私有诊断头（用 local_y，指标为多分类）。
        self.target = str(cfg.get("task", {}).get("target", "shared")).lower()
        if self.target not in ("shared", "local"):
            raise ValueError("不支持的 task.target %r，可选 shared / local" % self.target)

        self.criterion = nn.CrossEntropyLoss()
        self.num_examples = len(loaders["train"].dataset)
        self.model.to(device)

    # ------------------------------------------------------------------ 任务口径
    def _target_tensor(self, batch):
        """按任务口径取标签：多分类用 local_y，共享任务用 semantic_y。"""
        _x, local_y, semantic_y, _mask = batch
        raw = local_y if self.target == "local" else semantic_y
        return raw.squeeze(1).long()

    def _metrics(self, labels, probabilities):
        """按任务口径算指标。``probabilities`` 多分类时为 ``[N, C]``，二分类时为 ``[N]``。"""
        if self.target == "local":
            dataset = self.loaders["train"].dataset
            return multiclass_metrics(labels, probabilities, class_names=dataset.class_names)
        return binary_metrics(labels, probabilities)

    # ------------------------------------------------------------------ 训练
    def _seed_local(self, round_idx):
        if self.seed is None:
            return
        seed = int(self.seed) + 1000 * int(round_idx) + _client_index(self.client_id)
        random.seed(seed)
        np.random.seed(seed % (2 ** 32))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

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
            return torch.optim.SGD(parameters, lr=self.learning_rate,
                                   momentum=0.9, weight_decay=self.weight_decay)
        raise ValueError("不支持的优化器：%s" % self.optimizer_name)

    def train_round(self, shared_state, round_idx):
        """本地训练一轮，返回 ``{client_id, num_examples, state, train_loss, ...}``。

        ``shared_state`` 为 ``None`` 表示**不重置**权重、接着自己上一轮的结果继续训练
        （``local_only`` 的第 2 轮起）；否则先把共享状态写回模型再训练。
        """
        self._seed_local(round_idx)
        if shared_state is not None:
            load_trainable_state(self.model, shared_state)
        self.model.train()
        optimizer = self._make_optimizer()

        total_loss = 0.0
        total_samples = 0
        batches = 0
        for _epoch in range(self.local_epochs):
            for step, batch in enumerate(self.loaders["train"]):
                if self.local_max_batches and step >= self.local_max_batches:
                    break
                x, _local_y, _semantic_y, padding_mask = batch
                x = x.to(self.device, non_blocking=True)
                padding_mask = padding_mask.to(self.device, non_blocking=True)
                target = self._target_tensor(batch).to(self.device)

                optimizer.zero_grad()
                logits = forward_classification(self.model, x, padding_mask)
                loss = self.criterion(logits, target)

                # FedProx 近端项只在 fedprox 下生效：配置里留了非零 fedprox_mu
                # 但 algorithm=fedavg 时，不能悄悄把 FedAvg 变成 FedProx。
                if self.algorithm == "fedprox" and shared_state is not None:
                    penalty = fedprox_penalty(self.model, shared_state, self.prox_mu)
                    if penalty is not None:
                        loss = loss + penalty

                loss.backward()
                optimizer.step()

                total_loss += float(loss.detach().item()) * int(target.shape[0])
                total_samples += int(target.shape[0])
                batches += 1

        if total_samples == 0:
            raise RuntimeError("%s 本轮没有训练样本" % self.client_id)
        return {
            "client_id": self.client_id,
            "round": int(round_idx),
            "algorithm": self.algorithm,
            "num_examples": int(self.num_examples),
            "trained_samples": int(total_samples),
            "batches": int(batches),
            "train_loss": total_loss / float(total_samples),
            "state": get_trainable_state(self.model),
        }

    # ------------------------------------------------------------------ 评估
    def evaluate(self, split):
        """在 ``train`` / ``val`` / ``test`` 之一上评估当前模型。"""
        if split not in self.loaders:
            raise ValueError("未知 split：%s" % split)
        self.model.eval()
        labels = []
        probabilities = []
        total_loss = 0.0
        total_samples = 0
        with torch.no_grad():
            for batch in self.loaders[split]:
                x, _local_y, _semantic_y, padding_mask = batch
                x = x.to(self.device, non_blocking=True)
                padding_mask = padding_mask.to(self.device, non_blocking=True)
                target = self._target_tensor(batch).to(self.device)

                logits = forward_classification(self.model, x, padding_mask)
                loss = self.criterion(logits, target)
                total_loss += float(loss.item()) * int(target.shape[0])
                total_samples += int(target.shape[0])

                probabilities_tensor = torch.softmax(logits, dim=1)
                if self.target == "local":
                    probabilities.append(probabilities_tensor.detach().cpu().numpy())
                else:
                    probabilities.append(
                        probabilities_tensor[:, 1].detach().cpu().numpy())
                labels.append(target.detach().cpu().numpy())

        if total_samples == 0:
            raise RuntimeError("%s 的 %s 没有样本" % (self.client_id, split))
        metrics = self._metrics(np.concatenate(labels), np.concatenate(probabilities))
        metrics["loss"] = total_loss / float(total_samples)
        return {"client_id": self.client_id, "split": split, "metrics": metrics}
