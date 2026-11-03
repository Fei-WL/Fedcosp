"""联邦服务器：广播、轮次调度、聚合与 checkpoint。

轮次流程（``run_round``）：

1. 按 ``federated.participation`` 选出本轮参与的客户端（1.0 表示全部参与；
   小于 1 时用 ``seed + round`` 做可复现的抽样）；
2. 把当前共享状态下发给参与客户端，各自跑 :meth:`FederatedClient.train_round`；
3. ``fedavg`` / ``fedprox`` 按 TRAIN 样本数加权聚合，并把新状态下发给**全部**客户端
   （未参与的客户端也拿到同一个全局模型）；``local_only`` 不做聚合，各客户端继续本地训练；
4. 在 VAL 上评估全部客户端，按 ``evaluation.selection_metric``（默认客户端宏平均
   macro-F1）决定是否更新最佳 checkpoint；
5. TEST 只在 :meth:`fit` 的最后、用最佳状态评估一次。

checkpoint 里的共享状态是 CPU 张量字典，保存路径由调用方给出。
"""

import json
import os
import random

import torch

from federated.aggregation import fedavg, get_trainable_state, load_trainable_state
from federated.metrics import aggregate_client_metrics, per_client_key

SUPPORTED_ALGORITHMS = ("local_only", "fedavg", "fedprox")


class FederatedServer(object):
    def __init__(self, initial_state, clients, cfg):
        """``initial_state`` 是可聚合参数的 CPU 状态字典，服务器**不持有模型实例**：
        训练、聚合、checkpoint 全都只用状态字典，多留一个完整模型（例如 MOMENT 骨干）
        只会白占一份显存。
        """
        self.clients = clients
        self.cfg = cfg

        federated = cfg.get("federated", {})
        self.algorithm = str(federated.get("algorithm", "fedavg")).lower()
        if self.algorithm not in SUPPORTED_ALGORITHMS:
            raise ValueError("不支持的算法 %r，可选：%s" % (self.algorithm, SUPPORTED_ALGORITHMS))
        self.rounds = int(federated.get("rounds", 0))
        self.participation = float(federated.get("participation", 1.0))
        if self.rounds <= 0:
            raise ValueError("federated.rounds 必须为正整数，当前为 %s" % federated.get("rounds"))
        if not 0.0 < self.participation <= 1.0:
            raise ValueError("federated.participation 必须落在 (0, 1]，当前为 %s" % self.participation)

        evaluation = cfg.get("evaluation", {})
        self.selection_metric = str(evaluation.get("selection_metric", "client_macro_f1"))
        self.selection_greater_is_better = bool(evaluation.get("greater_is_better", True))
        # 判停指标默认与选择指标一致。可以对不平衡任务单独指定阈值无关的指标（如
        # client_macro_roc_auc）：阈值化指标（macro-F1 / balanced-acc）在"排序已在改善、
        # 偏置还没跨过判定阈值"的阶段会连续多轮一个数都不变，早停会把它误判成收敛。
        self.stop_metric = str(evaluation.get("stop_metric") or self.selection_metric)
        # 早停：rounds 是上限预算，连续 patience 轮判停指标没有提升就停（0 = 不早停）
        self.patience = int(evaluation.get("patience", 0) or 0)
        self.min_rounds = max(1, int(evaluation.get("min_rounds", 1) or 1))
        self.per_client_metric = per_client_key(self.selection_metric)
        self.per_client_stop_metric = per_client_key(self.stop_metric)
        self.output_dir = cfg.get("output_dir")
        self.seed = cfg.get("seed")

        self.global_state = initial_state
        self.history = []
        self.best = None
        self.client_best = {}           # local_only：每个客户端在 selection_metric 上的最佳轮次
        self.client_stop_best = {}      # local_only：每个客户端在 stop_metric 上的最好值
        self.client_stale_rounds = {}   # local_only：每个客户端连续多少轮判停指标没提升
        self.rounds_run = 0
        # 断点续跑（4090 上长任务会被外部 SIGKILL，每 30 分钟一次）
        self.resume_path = None
        self.resume_round = -1
        self.checkpoint_every = 5
        self.rounds_without_improvement = 0        # selection_metric，用于选 checkpoint
        self.rounds_without_stop_improvement = 0   # stop_metric，用于判停
        self.stop_best_value = None
        self.stopped_early = False
        self.log_lines = []

        if self.algorithm != "fedprox" and float(federated.get("fedprox_mu", 0.0) or 0.0) > 0:
            self.log("注意：algorithm=%s，配置里的 fedprox_mu=%.4g 不会生效（只有 fedprox 会用）"
                     % (self.algorithm, float(federated.get("fedprox_mu", 0.0))))

        if self.algorithm in ("fedavg", "fedprox") and initial_state is None:
            raise ValueError(
                "算法 %s 需要一份所有客户端共享的初始状态，但当前各客户端的头形状不一致"
                "（每客户端私有类别数不同）。这种配置只能跑 local_only：多分类的联邦聚合"
                "要先确定共享类空间，方案 §7 的设计是“共享语义头 + 客户端私有 4/5 类头”，"
                "共享–私有模块尚未实现。" % self.algorithm)

        # 所有客户端都从同一个初始状态起步（local_only 也依赖这一步保证起点一致）；
        # 私有头形状不同时没有共同状态（initial_state 为 None），跳过下发。
        if initial_state is not None:
            self._broadcast(self.global_state)

    # ------------------------------------------------------------------ 工具
    def log(self, message):
        print(message, flush=True)
        self.log_lines.append(message)

    def _broadcast(self, state):
        for client in self.clients.values():
            load_trainable_state(client.model, state)

    def participants(self, round_idx):
        """选出本轮参与的客户端；参与率小于 1 时用 ``seed + round`` 做可复现抽样。"""
        client_ids = sorted(self.clients)
        count = int(round(self.participation * len(client_ids)))
        count = max(1, min(len(client_ids), count))
        if count == len(client_ids):
            return client_ids
        rng = random.Random((int(self.seed) if self.seed is not None else 0) + int(round_idx))
        return sorted(rng.sample(client_ids, count))

    def evaluate_clients(self, split):
        """评估全部客户端，返回 ``(per_client_metrics, summary)``。"""
        per_client = {}
        for client_id in sorted(self.clients):
            result = self.clients[client_id].evaluate(split)
            per_client[client_id] = result["metrics"]
        return per_client, aggregate_client_metrics(per_client)

    def _is_better(self, value, reference):
        """NaN 永不入选：否则第一轮一旦拿到 NaN，后面所有轮次都会因为
        ``value > nan`` 恒为假而永远选不出最佳 checkpoint。"""
        if isinstance(value, float) and value != value:
            return False
        if reference is None:
            return True
        return value > reference if self.selection_greater_is_better else value < reference

    # ------------------------------------------------------------------ 断点续跑
    def save_resume_state(self, path):
        """保存可继续训练的完整状态（进程被杀后从这里恢复）。"""
        directory = os.path.dirname(os.path.abspath(path))
        if directory and not os.path.isdir(directory):
            os.makedirs(directory)
        payload = {
            "kind": "fed_resume",
            "algorithm": self.algorithm,
            "round": self.rounds_run - 1,
            "global_state": self.global_state,
            "client_states": dict((client_id, get_trainable_state(client.model))
                                  for client_id, client in sorted(self.clients.items())),
            "client_best": self.client_best,
            "client_stop_best": self.client_stop_best,
            "client_stale_rounds": self.client_stale_rounds,
            "history": self.history,
            "best": self.best,
            "rounds_without_improvement": self.rounds_without_improvement,
            "rounds_without_stop_improvement": self.rounds_without_stop_improvement,
            "stop_best_value": self.stop_best_value,
        }
        torch.save(payload, path)
        self.log("[checkpoint] 已写断点 %s（第 %d 轮）" % (path, self.rounds_run - 1))
        return path

    def load_resume_state(self, path):
        """从断点恢复：全局/逐客户端可训练状态、历史、最佳快照与早停计数。"""
        payload = torch.load(path, map_location="cpu")
        if payload.get("kind") != "fed_resume":
            raise ValueError("%s 不是基础路径断点（kind=%r）" % (path, payload.get("kind")))
        if payload["algorithm"] != self.algorithm:
            raise ValueError("断点算法 %r 与当前 %r 不一致"
                             % (payload["algorithm"], self.algorithm))
        self.global_state = payload.get("global_state")
        if self.global_state is not None:
            self._broadcast(self.global_state)
        for client_id, state in (payload.get("client_states") or {}).items():
            load_trainable_state(self.clients[client_id].model, state)
        self.client_best = payload.get("client_best") or {}
        self.client_stop_best = payload.get("client_stop_best") or {}
        self.client_stale_rounds = payload.get("client_stale_rounds") or {}
        self.history = payload.get("history") or []
        self.best = payload.get("best")
        self.rounds_without_improvement = payload.get("rounds_without_improvement", 0)
        self.rounds_without_stop_improvement = payload.get("rounds_without_stop_improvement", 0)
        self.stop_best_value = payload.get("stop_best_value")
        self.rounds_run = int(payload["round"]) + 1
        self.resume_round = int(payload["round"])
        return self.resume_round

    def _snapshot(self):
        """当前“最佳模型”的快照。

        * ``fedavg`` / ``fedprox``：一份全局状态；
        * ``local_only``：每个客户端**自己最好那一轮**的状态（等价于单机 early stopping），
          内容取自 ``self.client_best``，因此在 ``fit()`` 结尾会再刷新一次。
        """
        if self.algorithm == "local_only":
            return {"client_states": dict((client_id, entry["state"])
                                          for client_id, entry in self.client_best.items())}
        return {"global_state": self.global_state}

    def _update_client_best(self, per_client, round_idx):
        """``local_only`` 专用：按 ``selection_metric`` 记录每个客户端的最佳轮次与当时状态。"""
        for client_id, metrics in per_client.items():
            value = metrics.get(self.per_client_metric)
            if value is None or (isinstance(value, float) and value != value):
                continue
            current = self.client_best.get(client_id)
            if current is None or self._is_better(value, current["metric"]):
                self.client_best[client_id] = {
                    "metric": float(value),
                    "round": int(round_idx),
                    "state": get_trainable_state(self.clients[client_id].model),
                }

    def _update_client_staleness(self, per_client):
        """``local_only`` 专用：按 ``stop_metric`` 统计每个客户端连续多少轮没有提升。"""
        for client_id, metrics in per_client.items():
            value = metrics.get(self.per_client_stop_metric)
            if value is None or (isinstance(value, float) and value != value):
                continue
            previous = self.client_stop_best.get(client_id)
            if previous is None or self._is_better(value, previous):
                self.client_stop_best[client_id] = float(value)
                self.client_stale_rounds[client_id] = 0
            else:
                self.client_stale_rounds[client_id] = \
                    self.client_stale_rounds.get(client_id, 0) + 1

    def should_stop(self):
        """是否满足早停条件（``patience <= 0`` 表示不早停，跑满 ``rounds``）。

        判据随"模型归谁"而变，但都用 ``stop_metric``：

        * ``fedavg`` / ``fedprox``：只有一个共享模型，用聚合指标判停；
        * ``local_only``：每个客户端一个模型、各自保留最佳轮次，因此要求**所有**客户端都
          连续 ``patience`` 轮没有提升才停。用聚合平均判停会误伤——某些客户端还在涨、
          另一些在跌，平均可能已经走平，提前停会把后者的后期收益丢掉。
        """
        if self.patience <= 0 or self.rounds_run < self.min_rounds:
            return False
        if self.algorithm == "local_only":
            if not self.client_stale_rounds:
                return False
            return min(self.client_stale_rounds.values()) >= self.patience
        return self.rounds_without_stop_improvement >= self.patience

    def _restore(self, snapshot):
        if "client_states" in snapshot:
            for client_id, state in snapshot["client_states"].items():
                load_trainable_state(self.clients[client_id].model, state)
        else:
            self.global_state = snapshot["global_state"]
            self._broadcast(self.global_state)

    # ------------------------------------------------------------------ 训练
    def run_round(self, round_idx):
        """跑一轮联邦训练并返回该轮的记录（可 JSON 序列化）。"""
        selected = self.participants(round_idx)
        # 聚合类算法每轮都从全局状态起步；local_only 只有第 0 轮（__init__ 的广播）重置，
        # 之后各客户端必须接着自己的权重继续训练，否则本地基线每轮都会被打回原点。
        broadcast_state = self.global_state if self.algorithm in ("fedavg", "fedprox") else None
        results = []
        for client_id in selected:
            result = self.clients[client_id].train_round(broadcast_state, round_idx)
            results.append(result)

        trained_samples = sum(item["trained_samples"] for item in results)
        train_loss = sum(item["train_loss"] * item["trained_samples"] for item in results)
        train_loss = train_loss / float(trained_samples) if trained_samples else float("nan")

        if self.algorithm in ("fedavg", "fedprox"):
            states = [item["state"] for item in results]
            weights = [item["num_examples"] for item in results]
            self.global_state = fedavg(states, weights)
            self._broadcast(self.global_state)
        # local_only：不聚合，各客户端保留自己的参数

        per_client, summary = self.evaluate_clients("val")
        metric = summary.get(self.selection_metric)
        if metric is None:
            raise KeyError("VAL 汇总里没有选择指标 %r，可用键：%s"
                           % (self.selection_metric, sorted(summary)))
        stop_value = summary.get(self.stop_metric)
        if stop_value is None:
            raise KeyError("VAL 汇总里没有判停指标 %r，可用键：%s"
                           % (self.stop_metric, sorted(summary)))

        improved = self._is_better(metric, self.best["metric"] if self.best else None)
        if improved:
            self.best = {"round": int(round_idx), "metric": float(metric),
                         "snapshot": self._snapshot()}
            self.rounds_without_improvement = 0
        else:
            self.rounds_without_improvement += 1

        if self._is_better(stop_value, self.stop_best_value):
            self.stop_best_value = float(stop_value)
            self.rounds_without_stop_improvement = 0
        else:
            self.rounds_without_stop_improvement += 1

        self.rounds_run += 1
        if self.algorithm == "local_only":
            self._update_client_best(per_client, round_idx)
            self._update_client_staleness(per_client)

        record = {
            "round": int(round_idx),
            "algorithm": self.algorithm,
            "participants": selected,
            "num_participants": len(selected),
            "trained_samples": int(trained_samples),
            "train_loss": float(train_loss),
            "val": summary,
            "val_per_client": per_client,
            "selection_metric": self.selection_metric,
            "selection_value": float(metric),
            "is_best": bool(improved),
            "stop_metric": self.stop_metric,
            "stop_value": float(stop_value),
            "rounds_without_improvement": int(self.rounds_without_improvement),
            "rounds_without_stop_improvement": int(self.rounds_without_stop_improvement),
        }
        self.history.append(record)

        self.log("[round %d] 参与者 %d/%d  训练样本 %d  train_loss %.4f  %s %.4f%s%s"
                 % (round_idx, len(selected), len(self.clients), trained_samples, train_loss,
                    self.selection_metric, metric, "  <- best" if improved else "",
                    "   [判停指标 %s %.4f，连续 %d 轮未提升]"
                    % (self.stop_metric, stop_value, self.rounds_without_stop_improvement)
                    if self.stop_metric != self.selection_metric else ""))
        self.log("           各客户端 VAL macro-F1: %s"
                 % ", ".join("%s=%.4f" % (client_id, per_client[client_id]["macro_f1"])
                             for client_id in sorted(per_client)))
        return record

    def fit(self):
        """跑到 ``federated.rounds`` 上限，期间按 ``evaluation.patience`` 早停，
        最后用最佳状态评估 TEST。"""
        self.log("算法 %s，轮次上限 %d，参与率 %.2f，客户端 %d 个，选择指标 %s%s"
                 % (self.algorithm, self.rounds, self.participation, len(self.clients),
                    self.selection_metric,
                    "，早停 patience=%d（min_rounds=%d，判停指标 %s）"
                    % (self.patience, self.min_rounds, self.stop_metric)
                    if self.patience > 0 else "，不早停"))
        start_round = self.resume_round + 1 if self.resume_path else 0
        if self.resume_path and self.resume_round >= 0:
            self.log("[resume] 从 %s 继续，已完成 %d 轮，从第 %d 轮接着跑"
                     % (self.resume_path, self.resume_round + 1, start_round))
        for round_idx in range(start_round, self.rounds):
            self.run_round(round_idx)
            if self.resume_path and (round_idx + 1) % self.checkpoint_every == 0:
                self.save_resume_state(self.resume_path)
            if self.should_stop():
                self.stopped_early = True
                if self.algorithm == "local_only":
                    self.log("[early-stop] 第 %d 轮后停止：全部 %d 个客户端的 %s 都连续 %d 轮"
                             "没有提升（各自最佳轮次见下，已跑 %d/%d 轮）"
                             % (round_idx, len(self.client_stale_rounds),
                                self.per_client_stop_metric, self.patience,
                                self.rounds_run, self.rounds))
                    self.log("           各客户端最佳轮次（按 %s）：%s"
                             % (self.per_client_metric,
                                ", ".join("%s@r%d" % (client_id, entry["round"])
                                          for client_id, entry in sorted(self.client_best.items()))))
                else:
                    self.log("[early-stop] 第 %d 轮后停止：%s 连续 %d 轮没有提升"
                             "（判停最好值 %.4f，已跑 %d/%d 轮；选择指标 %s 当前最佳 %.4f @ 第 %d 轮）"
                             % (round_idx, self.stop_metric,
                                self.rounds_without_stop_improvement, self.stop_best_value,
                                self.rounds_run, self.rounds,
                                self.selection_metric, self.best["metric"], self.best["round"]))
                break

        if self.resume_path:
            self.save_resume_state(self.resume_path)
        if self.best is None:
            raise RuntimeError("没有产生任何最佳 checkpoint，检查选择指标 %s" % self.selection_metric)
        if self.algorithm == "local_only":
            # 每客户端最佳可能在最后一次“整体提升”之后仍有更新，这里用最新值覆盖快照
            self.best["snapshot"] = self._snapshot()
        self._restore(self.best["snapshot"])

        test_per_client, test_summary = self.evaluate_clients("test")
        if self.algorithm == "local_only":
            self.log("[final] 用各客户端自己的最佳轮次评估 TEST（%s）：%s"
                     % (self.per_client_metric,
                        ", ".join("%s@r%d" % (client_id, entry["round"])
                                  for client_id, entry in sorted(self.client_best.items()))))
        else:
            self.log("[final] 用第 %d 轮的最佳状态评估 TEST：%s %.4f，worst client %.4f"
                     % (self.best["round"], self.selection_metric, self.best["metric"],
                        test_summary.get("worst_client_f1", float("nan"))))

        return {
            "algorithm": self.algorithm,
            "rounds": self.rounds,
            "rounds_run": self.rounds_run,
            "stopped_early": self.stopped_early,
            "patience": self.patience,
            "min_rounds": self.min_rounds,
            "participation": self.participation,
            "num_clients": len(self.clients),
            "selection_metric": self.selection_metric,
            "stop_metric": self.stop_metric,
            "best": {"round": self.best["round"], "val_%s" % self.selection_metric:
                     self.best["metric"]},
            "client_best_rounds": dict((client_id, entry["round"])
                                       for client_id, entry in self.client_best.items()) or None,
            "val_scores": [{"round": item["round"],
                            "value": item["selection_value"],
                            "is_best": item["is_best"]} for item in self.history],
            "val_per_client_at_best": self.history[self.best["round"]]["val_per_client"],
            "test_per_client": test_per_client,
            "test_summary": test_summary,
            "train_loss_per_round": [{"round": item["round"], "train_loss": item["train_loss"]}
                                     for item in self.history],
        }

    # -------------------------------------------------------------- 持久化
    def save_checkpoint(self, path, extra=None):
        """保存最佳共享状态；``*.pt`` 已被 .gitignore 排除，不会进仓库。"""
        directory = os.path.dirname(os.path.abspath(path))
        if directory and not os.path.isdir(directory):
            os.makedirs(directory)
        payload = {
            "algorithm": self.algorithm,
            "round": self.best["round"] if self.best else None,
            "selection_metric": self.selection_metric,
            "selection_value": self.best["metric"] if self.best else None,
        }
        payload.update(self.best["snapshot"] if self.best else {})
        if extra:
            payload.update(extra)
        torch.save(payload, path)
        return path

    def save_history(self, path):
        directory = os.path.dirname(os.path.abspath(path))
        if directory and not os.path.isdir(directory):
            os.makedirs(directory)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.history, handle, ensure_ascii=False, indent=2)
        return path
