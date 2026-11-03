"""FedCoSP 服务器：只聚合共享状态、维护公共原型库（spec §5）。

与基础 :class:`federated.server.FederatedServer` 的区别：

* 每轮下发**共享状态**（共享投影 + coarse head，形状在所有客户端一致，因此 $K_i$ 不同也能
  聚合）与公共原型库；
* 上行只有 (共享状态, 固定形状统计量)；私有 adapter / fine head 从不离开客户端；
* 聚合用基础 :func:`federated.aggregation.fedavg`，服务器用
  :meth:`models.fedcosp_modules.PrototypeBank.update_from_stats` 更新原型库；
* checkpoint 保存 ``shared_state + prototypes + 每个客户端的 private_state``——私有状态只
  存在本地产物里，不参与任何上行；
* VAL 选择与早停用 **fine 的 client_macro_f1**，TEST 在最佳状态上只评估一次。
"""

import copy
import json
import os
import random

import torch

from federated.aggregation import fedavg
from federated.metrics import aggregate_client_metrics, per_client_key
from federated.state_partition import describe as partition_description
from federated.state_partition import (load_private_state, load_shared_state, private_state,
                                       shared_state)
from models.fedcosp_modules import (_finite_scalar, _require_number, PrototypeBank,
                                    make_public_summary)

SUPPORTED_ALGORITHMS = ("local_only", "fedavg", "fedprox")


class FedCoSPServer(object):
    def __init__(self, clients, cfg, bank, projections, initial_shared=None):
        self.clients = clients
        self.cfg = cfg
        self.bank = bank
        self.projections = projections

        federated = cfg.get("federated", {})
        self.algorithm = str(federated.get("algorithm", "fedavg")).lower()
        if self.algorithm not in SUPPORTED_ALGORITHMS:
            raise ValueError("不支持的算法 %r，可选：%s" % (self.algorithm, SUPPORTED_ALGORITHMS))
        self.rounds = int(federated.get("rounds", 0))
        if self.rounds <= 0:
            raise ValueError("federated.rounds 必须为正整数，当前为 %s" % federated.get("rounds"))
        self.participation = float(federated.get("participation", 1.0))
        if not 0.0 < self.participation <= 1.0:
            raise ValueError("federated.participation 必须落在 (0, 1]，当前为 %s"
                             % self.participation)

        evaluation = cfg.get("evaluation", {})
        self.selection_metric = str(evaluation.get("selection_metric", "client_macro_f1"))
        self.stop_metric = str(evaluation.get("stop_metric") or self.selection_metric)
        self.patience = int(evaluation.get("patience", 0) or 0)
        self.min_rounds = max(1, int(evaluation.get("min_rounds", 1) or 1))
        self.per_client_metric = per_client_key(self.selection_metric)
        self.per_client_stop_metric = per_client_key(self.stop_metric)
        self.seed = cfg.get("seed")

        # 原型库的两条预声明规则（见 FEDCOSP_HYPERPARAMETER_PLAN.md §1.2）
        fedcosp = cfg.get("fedcosp", {})
        self.prototype_warmup_rounds = int(_require_number(
            fedcosp.get("prototype_warmup_rounds", 0), "fedcosp.prototype_warmup_rounds"))
        if self.prototype_warmup_rounds < 0:
            raise ValueError("prototype_warmup_rounds 不能为负")
        self.prototype_update_guard = bool(fedcosp.get("prototype_update_guard", False))
        self.prototype_collapse_threshold = None
        if self.prototype_update_guard:
            self.prototype_collapse_threshold = _finite_scalar(
                _require_number(fedcosp.get("prototype_collapse_threshold"),
                                "fedcosp.prototype_collapse_threshold"),
                "fedcosp.prototype_collapse_threshold", minimum=-1.0, maximum=1.0)

        first = clients[sorted(clients)[0]].model
        self.partition = partition_description(first)
        self.shared_keys = self.partition["shared_keys"]
        self.global_shared = initial_shared
        self.history = []
        self.best = None
        # local_only：每个客户端在 selection_metric 上自己最好那一轮的状态（与基础路径同口径）
        self.client_best = {}
        # 断点续跑：resume_path 指向 latest.pt；进程被杀后重启可接着跑
        self.resume_path = None
        self.resume_round = -1
        self.checkpoint_every = 5
        self.rounds_run = 0
        self.rounds_without_improvement = 0
        self.rounds_without_stop_improvement = 0
        self.stop_best_value = None
        self.stopped_early = False
        self.log_lines = []

        # 所有客户端从同一份共享状态起步（私有状态各自保留）
        if self.global_shared is not None:
            self._broadcast_shared(self.global_shared)

    # ------------------------------------------------------------------ 工具
    def log(self, message):
        print(message, flush=True)
        self.log_lines.append(message)

    def _broadcast_shared(self, state):
        for client in self.clients.values():
            load_shared_state(client.model, state)

    def participants(self, round_idx):
        client_ids = sorted(self.clients)
        count = int(round(self.participation * len(client_ids)))
        count = max(1, min(len(client_ids), count))
        if count == len(client_ids):
            return client_ids
        rng = random.Random((int(self.seed) if self.seed is not None else 0) + int(round_idx))
        return sorted(rng.sample(client_ids, count))

    def _is_better(self, value, reference):
        if isinstance(value, float) and value != value:
            return False
        if reference is None:
            return True
        return value > reference

    def evaluate_clients(self, split):
        per_client = {}
        coarse_per_client = {}
        for client_id in sorted(self.clients):
            result = self.clients[client_id].evaluate(split)
            per_client[client_id] = result["metrics"]
            coarse_per_client[client_id] = result["coarse"]
        return per_client, aggregate_client_metrics(per_client), coarse_per_client

    # ------------------------------------------------------------------ 训练
    def run_round(self, round_idx):
        selected = self.participants(round_idx)
        shared = self.global_shared if self.algorithm in ("fedavg", "fedprox") else None
        results = []
        for client_id in selected:
            results.append(self.clients[client_id].train_round(shared, round_idx))

        trained_samples = sum(item["trained_samples"] for item in results)
        train_loss = sum(item["train_loss"] * item["trained_samples"] for item in results)
        train_loss = train_loss / float(trained_samples) if trained_samples else float("nan")

        bank_update = None
        if self.algorithm in ("fedavg", "fedprox"):
            states = [item["shared_state"] for item in results]
            weights = [item["num_examples"] for item in results]
            self.global_shared = fedavg(states, weights)
            self._broadcast_shared(self.global_shared)
        # local_only：不聚合共享状态，各客户端继续训练自己的共享+私有参数

        # 原型库更新只由**本轮参与客户端**的统计量驱动（空 slot 保留旧值）。
        # 两条预先声明的规则（FEDCOSP_HYPERPARAMETER_PLAN.md §1.2）：
        #   1) warm-up：前 N 轮不更新，让表征先靠 L_fine+L_coarse 把故障类分开；
        #   2) collapse guard：候选库若退化（最大两两余弦超过阈值）就保留旧库并记录，
        #      绝不把坍塌统计写进去。阈值必须显式配置，没有隐式默认值。
        bank_update = self._update_bank(results, round_idx)

        per_client, summary, coarse = self.evaluate_clients("val")
        if self.algorithm == "local_only":
            self._record_client_best(per_client, round_idx)
            if not self.client_best:
                raise RuntimeError(
                    "local_only 在第 %d 轮没有记录到任何客户端最佳轮次：逐客户端指标名 %r "
                    "在 per_client 里不存在（selection_metric=%r）"
                    % (round_idx, self.per_client_metric, self.selection_metric))
        metric = summary.get(self.selection_metric)
        if metric is None:
            raise KeyError("VAL 汇总里没有选择指标 %r" % self.selection_metric)
        stop_value = summary.get(self.stop_metric)
        if stop_value is None:
            raise KeyError("VAL 汇总里没有判停指标 %r" % self.stop_metric)

        improved = self._is_better(metric, self.best["metric"] if self.best else None)
        if improved:
            self.best = {"round": int(round_idx), "metric": float(metric),
                         "shared": dict((key, value.clone())
                                        for key, value in (self.global_shared or {}).items())
                         if self.global_shared is not None else None,
                         "bank": self._bank_snapshot(),
                         "private": self._private_snapshot()}
            self.rounds_without_improvement = 0
        else:
            self.rounds_without_improvement += 1
        if self._is_better(stop_value, self.stop_best_value):
            self.stop_best_value = float(stop_value)
            self.rounds_without_stop_improvement = 0
        else:
            self.rounds_without_stop_improvement += 1
        self.rounds_run += 1

        record = {
            "round": int(round_idx),
            "algorithm": self.algorithm,
            "participants": selected,
            "num_participants": len(selected),
            "trained_samples": int(trained_samples),
            "train_loss": float(train_loss),
            "loss_parts": dict((key, sum(item["loss_parts"][key] for item in results)
                                / float(len(results))) for key in results[0]["loss_parts"]),
            "val": summary,
            "val_per_client": per_client,
            "val_coarse_per_client": coarse,
            "bank": {"updated": bank_update,
                     "diagnostics": self.bank.diagnostics()},
            "selection_metric": self.selection_metric,
            "selection_value": float(metric),
            "is_best": bool(improved),
            "stop_metric": self.stop_metric,
            "stop_value": float(stop_value),
            "rounds_without_stop_improvement": int(self.rounds_without_stop_improvement),
        }
        self.history.append(record)
        self.log("[round %d] 参与者 %d/%d  训练样本 %d  train_loss %.4f  %s %.4f%s"
                 % (round_idx, len(selected), len(self.clients), trained_samples, train_loss,
                    self.selection_metric, metric, "  <- best" if improved else ""))
        self.log("           各客户端 VAL fine macro-F1: %s"
                 % ", ".join("%s=%.4f" % (client_id, per_client[client_id]["macro_f1"])
                             for client_id in sorted(per_client)))
        slots = bank_update.get("fault_slots")
        skipped = bank_update.get("skipped")
        self.log("           原型库：已初始化 slot %d  %s  最大两两余弦 %s  slot_share %s"
                 % (self.bank.initialized_slots(),
                    ("本轮跳过（%s）" % skipped) if skipped else ("非空 slot %s" % slots),
                    "%.4f" % self.bank.max_pairwise_cosine()
                    if self.bank.max_pairwise_cosine() is not None else "n/a",
                    "%.3f" % bank_update["slot_share"]
                    if bank_update.get("slot_share") is not None else "n/a"))
        if round_idx == 0:
            infos = [(cid, client.topology_info) for cid, client in sorted(self.clients.items())
                     if getattr(client, "topology_info", None)]
            if infos:
                self.log("           拓扑锚点（本地 warm-up %s epoch，仅 TRAIN）：%s"
                         % (infos[0][1].get("warmup_epochs"),
                            ", ".join("%s K=%d 缺失类=%s"
                                      % (cid, info["num_classes"], info["missing_classes"])
                                      for cid, info in infos)))
        return record

    def _update_bank(self, results, round_idx):
        """按预声明规则更新原型库，返回可记录的更新报告。"""
        stats_list = [item["stats"] for item in results]
        if round_idx < self.prototype_warmup_rounds:
            return {"skipped": "warmup",
                    "warmup_rounds": self.prototype_warmup_rounds,
                    "max_pairwise_cosine": self.bank.max_pairwise_cosine(),
                    "slot_share": self.bank.diagnostics()["slot_share"]}

        # 先在副本上试更新，检查是否会坍塌；只有通过才写回同一个 bank 对象
        # （客户端持有 bank 的引用，必须原地更新，不能替换对象）
        probe = copy.deepcopy(self.bank)
        candidate = probe.update_from_stats(stats_list)
        max_cosine = probe.max_pairwise_cosine()
        if (self.prototype_update_guard and self.prototype_collapse_threshold is not None
                and max_cosine is not None
                and max_cosine > self.prototype_collapse_threshold):
            return {"skipped": "collapse_guard",
                    "candidate_max_pairwise_cosine": max_cosine,
                    "threshold": self.prototype_collapse_threshold,
                    "fault_slots": candidate["fault_slots"],
                    "max_pairwise_cosine": self.bank.max_pairwise_cosine(),
                    "slot_share": self.bank.diagnostics()["slot_share"]}

        self.bank.load_state_dict(probe.state_dict())
        candidate["max_pairwise_cosine"] = self.bank.max_pairwise_cosine()
        candidate["slot_share"] = self.bank.diagnostics()["slot_share"]
        return candidate

    # ------------------------------------------------------------------ 断点续跑
    def save_resume_state(self, path):
        """把"能继续训练"的完整状态落盘（进程被杀后从这里恢复）。"""
        directory = os.path.dirname(os.path.abspath(path))
        if directory and not os.path.isdir(directory):
            os.makedirs(directory)
        payload = {
            "kind": "fedcosp_resume",
            "algorithm": self.algorithm,
            "round": self.rounds_run - 1,
            "global_shared": self.global_shared,
            "shared_states": (dict((client_id, shared_state(client.model))
                                   for client_id, client in sorted(self.clients.items()))
                              if self.algorithm == "local_only" else None),
            "private_states": self._private_snapshot(),
            "bank_state": self.bank.state_dict(),
            "history": self.history,
            "best": self.best,
            "client_best": (dict((client_id, {"round": entry["round"],
                                              "metric": entry["metric"],
                                              "shared": entry["shared"],
                                              "private": entry["private"]})
                                 for client_id, entry in self.client_best.items())
                            if self.algorithm == "local_only" else None),
            "stop_best_value": self.stop_best_value,
            "rounds_without_improvement": self.rounds_without_improvement,
            "rounds_without_stop_improvement": self.rounds_without_stop_improvement,
        }
        torch.save(payload, path)
        self.log("[checkpoint] 已写断点 %s（第 %d 轮）" % (path, self.rounds_run - 1))
        return path

    def load_resume_state(self, path):
        """从断点恢复：含每客户端共享/私有状态、原型库、历史与早停计数。"""
        payload = torch.load(path, map_location="cpu")
        if payload.get("kind") != "fedcosp_resume":
            raise ValueError("%s 不是断点文件（kind=%r）" % (path, payload.get("kind")))
        if payload["algorithm"] != self.algorithm:
            raise ValueError("断点算法 %r 与当前 %r 不一致"
                             % (payload["algorithm"], self.algorithm))
        if payload.get("shared_states"):
            for client_id, state in payload["shared_states"].items():
                load_shared_state(self.clients[client_id].model, state)
        elif payload.get("global_shared"):
            self.global_shared = payload["global_shared"]
            self._broadcast_shared(self.global_shared)
        for client_id, state in (payload.get("private_states") or {}).items():
            load_private_state(self.clients[client_id].model, state)
        if payload.get("bank_state"):
            self.bank.load_state_dict(payload["bank_state"])
        self.history = payload.get("history") or []
        self.best = payload.get("best")
        self.client_best = payload.get("client_best") or {}
        self.stop_best_value = payload.get("stop_best_value")
        self.rounds_without_improvement = payload.get("rounds_without_improvement", 0)
        self.rounds_without_stop_improvement = payload.get("rounds_without_stop_improvement", 0)
        self.rounds_run = int(payload["round"]) + 1
        self.resume_round = int(payload["round"])
        return self.resume_round

    def _bank_snapshot(self):
        return {
            "normal_prototype": self.bank.normal_prototype.detach().cpu().clone(),
            "fault_prototypes": self.bank.fault_prototypes.detach().cpu().clone(),
            "normal_filled": self.bank.normal_filled.detach().cpu().clone(),
            "fault_filled": self.bank.fault_filled.detach().cpu().clone(),
            "normal_weight": self.bank.normal_weight.detach().cpu().clone(),
            "fault_weights": self.bank.fault_weights.detach().cpu().clone(),
        }

    def _record_client_best(self, per_client, round_idx):
        """local_only：逐客户端记录 selection_metric 最好那一轮的状态。

        与基础路径 ``federated/server.py`` 同口径：local_only 下各客户端是独立模型，
        用"全局同一轮"做选择会让所有客户端被绑在同一个轮次上，与 F0a 的逐客户端早停不可比。
        这里同时保存共享与私有状态——local_only 的共享投影是各客户端自己训练的，
        不存在唯一的 global_shared，因此**不能**用 ``self.best["shared"]`` 恢复。
        """
        for client_id, metrics in per_client.items():
            value = metrics.get(self.per_client_metric)
            if value is None:
                continue
            entry = self.client_best.get(client_id)
            if entry is not None and not self._is_better(float(value), entry["metric"]):
                continue
            client = self.clients[client_id]
            self.client_best[client_id] = {
                "round": int(round_idx),
                "metric": float(value),
                "shared": shared_state(client.model),
                "private": private_state(client.model),
            }

    def _private_snapshot(self):
        """私有状态快照（只在本地 checkpoint 里；不上行）。"""
        return dict((client_id, private_state(client.model))
                    for client_id, client in sorted(self.clients.items()))

    def should_stop(self):
        if self.patience <= 0 or self.rounds_run < self.min_rounds:
            return False
        return self.rounds_without_stop_improvement >= self.patience

    def fit(self):
        self.log("=" * 72)
        self.log("FedCoSP：算法 %s，轮次上限 %d，参与率 %.2f，客户端 %d 个"
                 % (self.algorithm, self.rounds, self.participation, len(self.clients)))
        self.log("共享参数 %d 个（%s），私有参数 %d 个（逐客户端保留）"
                 % (self.partition["shared_params"], self.shared_keys,
                    self.partition["private_params"]))
        self.log("选择指标 %s%s" % (self.selection_metric,
                                   "，早停 patience=%d（min_rounds=%d，判停指标 %s）"
                                   % (self.patience, self.min_rounds, self.stop_metric)
                                   if self.patience > 0 else "，不早停"))
        start_round = self.resume_round + 1 if self.resume_path else 0
        if self.resume_path:
            self.log("[resume] 从 %s 继续，已完成 %d 轮，从第 %d 轮接着跑"
                     % (self.resume_path, self.resume_round + 1, start_round))
        for round_idx in range(start_round, self.rounds):
            self.run_round(round_idx)
            if self.resume_path and (round_idx + 1) % self.checkpoint_every == 0:
                self.save_resume_state(self.resume_path)
            if self.should_stop():
                self.stopped_early = True
                self.log("[early-stop] 第 %d 轮后停止：%s 连续 %d 轮没有提升"
                         % (round_idx, self.stop_metric, self.rounds_without_stop_improvement))
                break
        if self.resume_path:
            self.save_resume_state(self.resume_path)

        if self.best is None:
            raise RuntimeError("没有产生任何最佳 checkpoint，检查选择指标 %s"
                               % self.selection_metric)
        self._restore_best()

        per_client, summary, coarse = self.evaluate_clients("test")
        coarse_summary = aggregate_client_metrics(coarse)
        if self.algorithm == "local_only":
            rounds_used = sorted(entry["round"] for entry in self.client_best.values())
            self.log("[final] local_only：各客户端用自己最佳那一轮评估 TEST"
                     "（轮次 %d–%d，中位 %d）；fine %s 客户端宏平均 %.4f，coarse macro-F1 %.4f"
                     % (rounds_used[0], rounds_used[-1], rounds_used[len(rounds_used) // 2],
                        self.selection_metric, summary["client_macro_f1"],
                        coarse_summary["client_macro_f1"]))
        else:
            self.log("[final] 用第 %d 轮的最佳状态评估 TEST：fine %s %.4f，coarse macro-F1 %.4f"
                     % (self.best["round"], self.selection_metric, self.best["metric"],
                        coarse_summary["client_macro_f1"]))

        return {
            "algorithm": self.algorithm,
            "method": "fedcosp",
            "rounds": self.rounds,
            "rounds_run": self.rounds_run,
            "stopped_early": self.stopped_early,
            "patience": self.patience,
            "min_rounds": self.min_rounds,
            "participation": self.participation,
            "num_clients": len(self.clients),
            "selection_metric": self.selection_metric,
            "stop_metric": self.stop_metric,
            "partition": self.partition,
            "best": {"round": self.best["round"],
                     "val_%s" % self.selection_metric: self.best["metric"]},
            "client_best_rounds": dict((client_id, entry["round"])
                                       for client_id, entry in sorted(self.client_best.items())),
            "val_scores": [{"round": item["round"], "value": item["selection_value"],
                            "is_best": item["is_best"]} for item in self.history],
            "test_per_client": per_client,
            "test_summary": summary,
            "test_coarse_per_client": coarse,
            "test_coarse_summary": coarse_summary,
            "prototypes": make_public_summary(self.bank),
            "train_loss_per_round": [{"round": item["round"], "train_loss": item["train_loss"]}
                                     for item in self.history],
        }

    def _restore_best(self):
        if self.algorithm == "local_only":
            # local_only：每个客户端恢复自己最好那一轮（共享+私有），与基础路径一致
            if not self.client_best:
                raise RuntimeError("local_only 没有记录任何客户端最佳轮次")
            for client_id, entry in sorted(self.client_best.items()):
                client = self.clients[client_id]
                load_shared_state(client.model, entry["shared"])
                load_private_state(client.model, entry["private"])
            missing = [cid for cid in sorted(self.clients) if cid not in self.client_best]
            if missing:
                raise RuntimeError("这些客户端没有最佳轮次记录：%s" % missing)
            return
        if self.best.get("shared") is not None:
            self.global_shared = self.best["shared"]
            self._broadcast_shared(self.global_shared)
        for client_id, state in (self.best.get("private") or {}).items():
            load_private_state(self.clients[client_id].model, state)
        snapshot = self.best.get("bank")
        if snapshot:
            with torch.no_grad():
                self.bank.normal_prototype.copy_(snapshot["normal_prototype"])
                self.bank.fault_prototypes.copy_(snapshot["fault_prototypes"])
                self.bank.normal_filled.copy_(snapshot["normal_filled"])
                self.bank.fault_filled.copy_(snapshot["fault_filled"])
                self.bank.normal_weight.copy_(snapshot["normal_weight"])
                self.bank.fault_weights.copy_(snapshot["fault_weights"])

    # -------------------------------------------------------------- 持久化
    def save_checkpoint(self, path, extra=None):
        """保存共享状态 + 公共原型库 + 逐客户端私有状态（私有部分只留在本地文件）。"""
        directory = os.path.dirname(os.path.abspath(path))
        if directory and not os.path.isdir(directory):
            os.makedirs(directory)
        payload = {
            "method": "fedcosp",
            "round": self.best["round"] if self.best else None,
            # local_only 下不存在唯一的 global_shared：每个客户端各自训练共享投影，
            # 因此额外保存逐客户端的共享状态（shared_states），shared_state 为 None。
            "shared_states": (dict((client_id, shared_state(client.model))
                                   for client_id, client in sorted(self.clients.items()))
                              if self.algorithm == "local_only" else None),
            "client_best_rounds": dict((client_id, entry["round"])
                                       for client_id, entry in sorted(self.client_best.items())),
            # local_only 没有唯一的共享状态（各客户端自己训练），只保存逐客户端副本
            "shared_state": None if self.algorithm == "local_only" else self.global_shared,
            "prototypes": self._bank_snapshot(),
            "private_states": self._private_snapshot(),
            "partition": self.partition,
            "bank_summary": make_public_summary(self.bank),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)
        return path

    def save_history(self, path):
        directory = os.path.dirname(os.path.abspath(path))
        if directory and not os.path.isdir(directory):
            os.makedirs(directory)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"rounds": self.history}, handle, ensure_ascii=False, indent=2)
        return path


def default_bank(cfg, embedding_dim):
    """按配置构造原型库（$M$ 与 $\\tau_p$ 是 spec 里明确标 TBD 的量，必须给定）。"""
    fedcosp = cfg.get("fedcosp", {})
    prototypes = fedcosp.get("fault_prototypes")
    temperature = fedcosp.get("prototype_temperature")
    for name, value in (("fault_prototypes", prototypes),
                        ("prototype_temperature", temperature)):
        if value is None or str(value).upper() == "TBD":
            raise ValueError("fedcosp.%s 仍未确定（TBD）：必须在实验前固定并记录选择依据"
                             % name)
    return PrototypeBank(int(embedding_dim), int(prototypes), float(temperature),
                         init_strategy=str(fedcosp.get("prototype_init",
                                                       "orthogonal_seeded")),
                         init_seed=int(fedcosp.get("prototype_init_seed", 0)))
