#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""第三阶段（通用联邦学习代码）验收脚本。

检查 IMPLEMENTATION_PLAN.md §4「第三步」的接口与约定：

  1. 接口齐全：``forward_classification`` / ``get_trainable_state`` / ``load_trainable_state`` /
     ``fedavg`` / ``FederatedClient.{train_round,evaluate}`` / ``FederatedServer.{run_round,fit}``；
  2. 聚合正确性：``fedavg`` 按样本数加权，结果与手算一致；状态提取-写回是恒等变换；
  3. 前向适配：直接返回 logits 与返回 tuple 的两类模型都能拿到 ``[B, K]``；
  4. FedProx 项：起点为 0，偏离后为正；
  5. 指标：与 sklearn 直接计算结果一致；
  6. 端到端：用极小配置（单客户端子集 + 限批次）跑完整流程，产物齐全、
     checkpoint 可加载、聚合确实改变了参数；
  7. 可复现：同一 seed 跑两次得到完全相同的聚合状态。

本脚本不下结论、不做实验；端到端部分只用于代码门槛自检。

用法::

    python tests/verify_phase3_federated.py --root E:/Code/RotateBearing --base-dir 00Base
    python tests/verify_phase3_federated.py                       # 服务器上用配置里的路径
"""

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import copy  # noqa: E402
import inspect  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data_provider.federated_data import load_config  # noqa: E402
from exp.exp_federated import build_experiment, run_federated  # noqa: E402
from federated.aggregation import (  # noqa: E402
    fedavg,
    fedprox_penalty,
    get_trainable_state,
    load_trainable_state,
    state_distance,
)
from federated.client import FederatedClient  # noqa: E402
from federated.metrics import (  # noqa: E402
    aggregate_client_metrics,
    binary_metrics,
    multiclass_metrics,
)
from federated.model_io import build_model, forward_classification  # noqa: E402
from federated.server import FederatedServer  # noqa: E402

CHECKS = []


def record(name, passed, detail=""):
    CHECKS.append({"name": name, "passed": bool(passed), "detail": detail})
    print("  [%s] %-42s %s" % ("PASS" if passed else "FAIL", name, detail))
    return passed


def tiny_model(name="CNNLSTM"):
    model, _configs, _unknown = build_model({"name": name, "params": {}}, 1024, 1, 2)
    return model


class _FakeDataset(object):
    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size


class _FakeLoader(object):
    """只提供 FederatedClient 需要的最小接口：可迭代 + dataset 长度。"""

    def __init__(self, batches, size):
        self.batches = batches
        self.dataset = _FakeDataset(size)

    def __iter__(self):
        return iter(self.batches)


def _client_with_batches(model, algorithm, mu, steps=2):
    """构造一个只用固定 batch 训练的客户端，用于比较不同算法下的更新结果。

    至少要有 2 个 step：FedProx 的近端项在第一步恒为 0（此时权重就等于全局状态），
    只有本地权重偏离之后才产生梯度。
    """
    x = torch.randn(4, 1024, 1)
    local_y = torch.zeros(4, 1, dtype=torch.int64)
    semantic_y = torch.tensor([[0], [1], [0], [1]], dtype=torch.int64)
    batch = (x, local_y, semantic_y, torch.ones(4, 1024, dtype=torch.bool))
    size = 4 * steps
    loaders = dict((split, _FakeLoader([batch] * steps, size))
                   for split in ("train", "val", "test"))
    cfg = {"federated": {"algorithm": algorithm, "local_epochs": 1, "local_max_batches": 0,
                         "fedprox_mu": mu, "optimizer": "sgd", "learning_rate": 0.1},
           "seed": 1}
    return FederatedClient("Client1", model, loaders, cfg, torch.device("cpu"))


# --------------------------------------------------------------- 1. 接口
def check_interfaces():
    print("\n1. 接口与签名")
    expectations = [
        (forward_classification, ["model", "x", "padding_mask"]),
        (get_trainable_state, ["model"]),
        (load_trainable_state, ["model", "state"]),
        (fedavg, ["states", "num_examples"]),
        (FederatedClient.__init__, ["self", "client_id", "model", "loaders", "cfg", "device"]),
        (FederatedClient.train_round, ["self", "shared_state", "round_idx"]),
        (FederatedClient.evaluate, ["self", "split"]),
        (FederatedServer.__init__, ["self", "initial_state", "clients", "cfg"]),
        (FederatedServer.run_round, ["self", "round_idx"]),
        (FederatedServer.fit, ["self"]),
    ]
    for function, expected in expectations:
        actual = list(inspect.signature(function).parameters)
        record("%s%s" % (getattr(function, "__qualname__", function), tuple(actual)),
               actual == expected,
               "" if actual == expected else "期望 %s" % (expected,))


# --------------------------------------------------------------- 2. 聚合
def check_aggregation():
    print("\n2. 聚合与状态提取")
    states = [{"w": torch.tensor([0.0, 2.0])}, {"w": torch.tensor([4.0, 0.0])}]
    averaged = fedavg(states, [1, 3])
    expected = torch.tensor([3.0, 0.5])
    record("fedavg 按样本数加权", torch.allclose(averaged["w"], expected, atol=1e-6),
           "得到 %s，期望 %s" % (averaged["w"].tolist(), expected.tolist()))

    try:
        fedavg(states, [0, 0])
        record("样本数全为 0 时报错", False, "没有报错")
    except ValueError as exc:
        record("样本数全为 0 时报错", True, str(exc))

    model = tiny_model()
    state = get_trainable_state(model)
    fresh = tiny_model()
    load_trainable_state(fresh, state)
    after = get_trainable_state(fresh)
    record("状态提取-写回是恒等变换", state_distance(state, after) == 0.0,
           "距离 %.3e" % state_distance(state, after))
    record("聚合对象只含浮点项",
           all(tensor.is_floating_point() for tensor in state.values()),
           "%d 个张量" % len(state))


# --------------------------------------------------------------- 3. 前向
def check_forward():
    print("\n3. 分类前向适配")

    class _TupleOutputModel(torch.nn.Module):
        """模拟上游返回 ``(logits, ...)`` 的分类模型，验证适配分支（不再依赖具体模型）。"""

        def __init__(self, num_class=2):
            super(_TupleOutputModel, self).__init__()
            self.linear = torch.nn.Linear(1024, num_class)

        def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None):
            features = x.transpose(1, 2).flatten(start_dim=1)      # [B, C*L]
            return self.linear(features), x

    x = torch.randn(4, 1024, 1)
    mask = torch.ones(4, 1024)
    cases = [("CNNLSTM", tiny_model("CNNLSTM").eval()),
             ("Transformer", tiny_model("Transformer").eval()),
             ("tuple 输出模型", _TupleOutputModel().eval())]
    for name, model in cases:
        with torch.no_grad():
            logits = forward_classification(model, x, mask)
        record("%s -> logits [4, 2]" % name, tuple(logits.shape) == (4, 2),
               "实际 %s" % (tuple(logits.shape),))


# --------------------------------------------------------------- 4. FedProx
def check_fedprox():
    print("\n4. FedProx 近端项")
    model = tiny_model()
    reference = get_trainable_state(model)
    record("起点为 0", float(fedprox_penalty(model, reference, 0.1)) == 0.0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.5)
    penalty = float(fedprox_penalty(model, reference, 0.1))
    record("偏离后为正", penalty > 0.0, "penalty=%.4f" % penalty)
    record("mu=0 时返回 None", fedprox_penalty(model, reference, 0.0) is None)

    # 行为层面的回归：algorithm=fedavg 时即使配置里留了非零 fedprox_mu 也不能生效。
    # 每次都要从**完全相同**的初始权重出发（梯度依赖当前权重），所以先固定初始化种子；
    # 训练过程中的随机性由 train_round 内部的固定 seed 覆盖。
    def update_once(algorithm, mu):
        torch.manual_seed(7)
        candidate = tiny_model()
        initial = get_trainable_state(candidate)
        client = _client_with_batches(candidate, algorithm, mu)
        final = client.train_round(initial, 0)["state"]
        return dict((key, final[key] - initial[key]) for key in initial)

    plain = update_once("fedavg", 0.0)
    with_mu = update_once("fedavg", 5.0)
    record("fedavg 不受非零 prox_mu 影响", state_distance(plain, with_mu) == 0.0,
           "更新量 L2 距离 %.3e" % state_distance(plain, with_mu))
    prox = update_once("fedprox", 5.0)
    record("fedprox 时 prox_mu 确实生效", state_distance(plain, prox) > 0.0,
           "更新量 L2 距离 %.4f" % state_distance(plain, prox))


# --------------------------------------------------------------- 5. 指标
def check_metrics():
    print("\n5. 指标计算")
    labels = np.array([0, 0, 1, 1, 1, 0])
    probabilities = np.array([0.1, 0.4, 0.35, 0.8, 0.9, 0.2])
    metrics = binary_metrics(labels, probabilities)

    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    predictions = (probabilities >= 0.5).astype(int)
    record("accuracy 与 sklearn 一致",
           abs(metrics["accuracy"] - accuracy_score(labels, predictions)) < 1e-12)
    record("macro-F1 与 sklearn 一致",
           abs(metrics["macro_f1"] - f1_score(labels, predictions, average="macro")) < 1e-12)
    record("ROC-AUC 与 sklearn 一致",
           abs(metrics["roc_auc"] - roc_auc_score(labels, probabilities)) < 1e-12)

    per_client = {
        "Client1": dict(metrics, macro_f1=0.8),
        "Client2": dict(metrics, macro_f1=0.6),
    }
    summary = aggregate_client_metrics(per_client)
    record("客户端宏平均 = 0.7", abs(summary["client_macro_f1"] - 0.7) < 1e-12,
           "得到 %.4f" % summary["client_macro_f1"])
    record("最差客户端 = Client2", summary["worst_client_id_f1"] == "Client2",
           str(summary["worst_client_id_f1"]))

    # NaN 客户端必须同时从宏平均、标准差和最差客户端里排除
    per_client_with_nan = dict(per_client)
    per_client_with_nan["Client3"] = dict(metrics, macro_f1=float("nan"))
    summary = aggregate_client_metrics(per_client_with_nan)
    record("NaN 客户端不参与宏平均", abs(summary["client_macro_f1"] - 0.7) < 1e-12,
           "得到 %.4f" % summary["client_macro_f1"])
    record("最差客户端同样忽略 NaN", summary["worst_client_id_f1"] == "Client2",
           str(summary["worst_client_id_f1"]))

    single = binary_metrics(np.array([1, 1, 1]), np.array([0.6, 0.7, 0.8]))
    record("单类 split 的 AUC 为 nan", single["roc_auc"] != single["roc_auc"])


# --------------------------------------------------------- 6. 参与率抽样
def check_participation():
    print("\n6. 参与率抽样")
    global_model = tiny_model()

    class _FakeClient(object):
        def __init__(self, model):
            self.model = model

    clients = dict(("Client%d" % index, _FakeClient(copy.deepcopy(global_model)))
                   for index in range(1, 6))
    cfg = {"federated": {"algorithm": "fedavg", "rounds": 1, "participation": 0.4}, "seed": 7}
    server = FederatedServer(get_trainable_state(global_model), clients, cfg)
    first = server.participants(0)
    second = server.participants(0)
    draws = [tuple(server.participants(round_idx)) for round_idx in range(5)]
    record("0.4 x 5 选出 2 个客户端", len(first) == 2, str(first))
    record("同一轮可复现", first == second)
    record("不同轮会重新抽样", len(set(draws)) > 1, "5 轮抽到 %d 种组合" % len(set(draws)))


class _StubClient(object):
    """只实现 FederatedServer 需要的方法。

    ``schedule`` 给出 ``{轮次: VAL macro-F1}``，``auc_schedule`` 给出 ``{轮次: VAL ROC-AUC}``，
    用来分别驱动"选择指标"和"判停指标"；每轮训练给参数加 0.01，便于事后用 state_distance
    反推"保留的是第几轮的状态"。
    """

    def __init__(self, model, schedule=None, auc_schedule=None):
        self.model = model
        self.schedule = dict(schedule or {})
        self.auc_schedule = dict(auc_schedule or {})
        self.received_none = []
        self.round = 0

    def train_round(self, shared_state, round_idx):
        self.received_none.append(shared_state is None)
        self.round = round_idx
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.add_(0.01)
        return {"client_id": "stub", "round": round_idx, "num_examples": 10,
                "trained_samples": 10, "train_loss": 0.5,
                "state": get_trainable_state(self.model)}

    def evaluate(self, split):
        value = float(self.schedule.get(self.round, 0.5))
        auc = float(self.auc_schedule.get(self.round, value))
        return {"client_id": "stub", "split": split, "metrics": {
            "samples": 10, "normal_support": 5, "fault_support": 5, "accuracy": 0.5,
            "macro_f1": value, "balanced_accuracy": 0.5, "fault_f1": 0.5,
            "fault_precision": 0.5, "fault_recall": 0.5, "roc_auc": auc, "loss": 0.5}}


def _stub_server(algorithm, schedules=None, rounds=2, patience=0, min_rounds=1, model=None,
                 stop_metric=None, auc_schedules=None):
    """构造一个只含桩客户端的 server。

    ``schedules`` 是 ``{client_id: {轮次: macro_f1}}``，``auc_schedules`` 是
    ``{client_id: {轮次: roc_auc}}``；``stop_metric`` 为空时判停指标与选择指标相同。
    """
    model = model or tiny_model()
    schedules = schedules or {"Client1": {}}
    auc_schedules = auc_schedules or {}
    stubs = {}
    for offset, client_id in enumerate(sorted(schedules)):
        stubs[client_id] = _StubClient(model if offset == 0 else tiny_model(),
                                       schedules[client_id], auc_schedules.get(client_id))
    evaluation = {"patience": patience, "min_rounds": min_rounds}
    if stop_metric:
        evaluation["stop_metric"] = stop_metric
    cfg = {"federated": {"algorithm": algorithm, "rounds": rounds, "participation": 1.0},
           "evaluation": evaluation, "seed": 1}
    return FederatedServer(get_trainable_state(model), stubs, cfg), stubs


# ------------------------------------------------ 7. 算法与共享状态下发
def check_state_flow():
    print("\n7. 算法与共享状态下发")
    # 初始共享状态在 FederatedServer.__init__ 里已经广播过一次：
    # * fedavg / fedprox 每轮都重新下发全局状态（会覆盖上一轮结果）；
    # * local_only 之后不再下发，各客户端必须接着自己的权重继续训练，
    #   否则每轮都会被打回初始状态，本地基线退化成“只跑了一轮”。
    for algorithm, expected in (("fedavg", [False, False]), ("local_only", [True, True])):
        server, stubs = _stub_server(algorithm)
        stub = stubs["Client1"]
        server.run_round(0)
        server.run_round(1)
        record("%s 每轮是否重置为共享状态" % algorithm, stub.received_none == expected,
               "收到 None 的轮次 = %s（期望 %s）" % (stub.received_none, expected))

    # local_only 的权重必须在两轮之间持续累积（桩客户端每轮给参数加 0.01）
    server, stubs = _stub_server("local_only")
    stub = stubs["Client1"]
    initial = get_trainable_state(stub.model)
    server.run_round(0)
    after_first = state_distance(initial, get_trainable_state(stub.model))
    server.run_round(1)
    after_second = state_distance(initial, get_trainable_state(stub.model))
    record("local_only 的偏移在两轮间继续累积", after_second > after_first * 1.5,
           "第一轮后 %.4f → 第二轮后 %.4f" % (after_first, after_second))

    server, _stubs = _stub_server("fedavg")
    record("NaN 指标不会被选为最佳", not server._is_better(float("nan"), None))
    record("NaN 不会覆盖已有最佳", not server._is_better(float("nan"), 0.5))
    record("正常指标可以入选", bool(server._is_better(0.5, None)))


# ------------------------------------------------ 8. 早停与每客户端最佳轮次
def check_early_stopping():
    print("\n8. 早停与每客户端最佳轮次")
    plateau = {0: 0.50, 1: 0.60, 2: 0.60, 3: 0.60, 4: 0.60, 5: 0.60, 6: 0.60}

    # patience=2：第 1 轮提升，第 2、3 轮没有提升 → 第 3 轮后停
    server, _stubs = _stub_server("fedavg", {"Client1": plateau}, rounds=10, patience=2,
                                  min_rounds=1)
    summary = server.fit()
    record("patience=2 在第 3 轮后早停", summary["stopped_early"] and summary["rounds_run"] == 4,
           "跑了 %d 轮，stopped_early=%s" % (summary["rounds_run"], summary["stopped_early"]))
    record("最佳轮次记录为第 1 轮", summary["best"]["round"] == 1,
           "best.round=%s" % summary["best"]["round"])

    # min_rounds 保护：还没到 min_rounds 不允许停
    server, _stubs = _stub_server("fedavg", {"Client1": {0: 0.50, 1: 0.40, 2: 0.40, 3: 0.40}},
                                  rounds=4, patience=1, min_rounds=2)
    summary = server.fit()
    record("min_rounds=2 时至少跑满 2 轮", summary["rounds_run"] >= 2,
           "跑了 %d 轮" % summary["rounds_run"])

    # patience=0 表示不早停，跑满预算
    server, _stubs = _stub_server("fedavg", {"Client1": plateau}, rounds=4, patience=0)
    summary = server.fit()
    record("patience=0 跑满预算", summary["rounds_run"] == 4 and not summary["stopped_early"],
           "跑了 %d/4 轮" % summary["rounds_run"])

    # local_only 的判停必须"所有客户端都停滞"才触发：
    # Client1 第 0 轮见顶、Client2 一直涨到第 1 轮；聚合平均在第 1 轮就走平，
    # 若按聚合判停会在第 2 轮就停，按"全体停滞"判停则要等到第 3 轮后。
    schedules = {"Client1": {0: 0.90, 1: 0.50, 2: 0.50, 3: 0.50, 4: 0.50, 5: 0.50},
                 "Client2": {0: 0.30, 1: 0.70, 2: 0.70, 3: 0.70, 4: 0.70, 5: 0.70}}
    server, _stubs = _stub_server("local_only", schedules, rounds=10, patience=2, min_rounds=1)
    summary = server.fit()
    record("local_only 按“全体停滞”判停（不会被平均走平误伤）",
           summary["stopped_early"] and summary["rounds_run"] == 4,
           "跑了 %d 轮（按聚合判停会在第 2 轮就停）" % summary["rounds_run"])

    # local_only：两个客户端最佳轮次不同，必须各自保留自己的那一轮
    schedules = {"Client1": {0: 0.70, 1: 0.55, 2: 0.50},
                 "Client2": {0: 0.45, 1: 0.65, 2: 0.60}}
    server, stubs = _stub_server("local_only", schedules, rounds=3, patience=0)
    initial = dict((client_id, get_trainable_state(stub.model))
                   for client_id, stub in stubs.items())
    summary = server.fit()
    record("local_only 各客户端保留各自最佳轮次",
           summary["client_best_rounds"] == {"Client1": 0, "Client2": 1},
           str(summary["client_best_rounds"]))

    # 桩客户端每轮给参数加 0.01，所以恢复到第 0 轮 = 偏移 0.01，第 1 轮 = 偏移 0.02
    first = state_distance(initial["Client1"], get_trainable_state(stubs["Client1"].model))
    second = state_distance(initial["Client2"], get_trainable_state(stubs["Client2"].model))
    ratio = second / first if first else float("inf")
    record("恢复的确实是各自最佳轮次的状态", abs(ratio - 2.0) < 1e-6,
           "Client1(第0轮)偏移 %.4f，Client2(第1轮)偏移 %.4f，比值 %.6f" % (first, second, ratio))


# ------------------------------- 8b. 判停指标与选择指标分离（真实踩到的坑）
def check_stop_metric():
    print("\n8b. 判停指标与选择指标分离")
    # 复现 FedAvg 实际遇到的情况：预测全是 fault，于是阈值化指标（macro-F1）连续多轮
    # 一个数都不动，但排序一直在改善（AUC 持续上升）。用 macro-F1 判停会误停，
    # 换成阈值无关的 AUC 判停则会继续训练。
    frozen = dict((round_idx, 0.4410) for round_idx in range(12))
    rising = dict((round_idx, 0.43 + 0.03 * round_idx) for round_idx in range(12))
    auc_schedules = {"Client1": rising}

    server, _stubs = _stub_server("fedavg", {"Client1": frozen}, rounds=12, patience=3,
                                  min_rounds=1, auc_schedules=auc_schedules)
    summary = server.fit()
    record("阈值化指标冻结时 macro-F1 判停会误停",
           summary["stopped_early"] and summary["rounds_run"] == 4,
           "跑了 %d/12 轮（stopped_early=%s）" % (summary["rounds_run"], summary["stopped_early"]))

    server, _stubs = _stub_server("fedavg", {"Client1": frozen}, rounds=12, patience=3,
                                  min_rounds=1, stop_metric="client_macro_roc_auc",
                                  auc_schedules=auc_schedules)
    summary = server.fit()
    record("改用 AUC 判停后不再误停",
           (not summary["stopped_early"]) and summary["rounds_run"] == 12,
           "跑了 %d/12 轮（stopped_early=%s）" % (summary["rounds_run"], summary["stopped_early"]))
    record("判停指标不会改变 checkpoint 的选择口径",
           summary["selection_metric"] == "client_macro_f1"
           and summary["stop_metric"] == "client_macro_roc_auc"
           and summary["best"]["round"] == 0,
           "selection=%s stop=%s best.round=%d" % (
               summary["selection_metric"], summary["stop_metric"], summary["best"]["round"]))

    # local_only 的"全体停滞"判据同样要跟着 stop_metric 走
    stale_f1 = dict((round_idx, 0.60) for round_idx in range(8))
    server, _stubs = _stub_server("local_only", {"Client1": stale_f1}, rounds=8, patience=2,
                                  min_rounds=1, stop_metric="client_macro_roc_auc",
                                  auc_schedules={"Client1": rising})
    summary = server.fit()
    record("local_only 的停滞判据也用 stop_metric",
           (not summary["stopped_early"]) and summary["rounds_run"] == 8,
           "跑了 %d/8 轮（stopped_early=%s）" % (summary["rounds_run"], summary["stopped_early"]))


# ------------------------------------------------------------- 9. 端到端
def check_end_to_end(cfg, root, base_dir, setting, device, workdir):
    print("\n9. 端到端（单客户端子集 + 限批次，仅代码门槛）")
    overrides = {
        "federated": {"rounds": 1, "local_epochs": 1, "participation": 1.0,
                      "local_max_batches": 2},
        "model": {"name": "CNNLSTM"},
        "dataloader": {"batch_size": 32},
    }
    clients = ["Client1", "Client2"]
    summary, meta = run_federated(cfg, root=root, base_dir=base_dir, setting=setting,
                                  device_spec=device, clients=clients, overrides=overrides,
                                  output_dir=workdir)

    files = dict((name, os.path.join(workdir, name))
                 for name in ("summary.json", "rounds.json", "run.log", "best.pt",
                              "config_effective.json"))
    record("产物齐全", all(os.path.exists(path) for path in files.values()),
           ", ".join("%s=%s" % (name, os.path.exists(path)) for name, path in files.items()))

    checkpoint = torch.load(files["best.pt"], map_location="cpu")
    record("checkpoint 含 global_state", "global_state" in checkpoint,
           "键：%s" % sorted(checkpoint))
    record("checkpoint 轮次为 0", checkpoint.get("round") == 0, str(checkpoint.get("round")))

    reference = get_trainable_state(tiny_model())
    distance = state_distance(reference, checkpoint["global_state"])
    record("聚合改变了参数", distance > 0.0, "L2 距离 %.4f" % distance)

    record("history 记录 1 轮", len(summary["val_scores"]) == 1, str(summary["val_scores"]))
    record("TEST 只评估一次且含全部客户端",
           sorted(summary["test_per_client"]) == sorted(clients),
           str(sorted(summary["test_per_client"])))
    record("meta 记录了设备与提交",
           bool(meta["device"]) and "git_commit" in meta["environment"],
           "device=%s commit=%s" % (meta["device"], meta["environment"]["git_commit"]))

    # 可复现：同一 seed 再跑一次，聚合结果应完全相同
    second_dir = workdir + "_repeat"
    run_federated(cfg, root=root, base_dir=base_dir, setting=setting, device_spec=device,
                  clients=clients, overrides=overrides, output_dir=second_dir)
    repeat = torch.load(os.path.join(second_dir, "best.pt"), map_location="cpu")
    record("同 seed 两次结果一致",
           state_distance(checkpoint["global_state"], repeat["global_state"]) == 0.0)
    shutil.rmtree(second_dir, ignore_errors=True)


# ------------------------------------------------- 10. 多分类指标与私有头
def check_multiclass_metrics():
    print("\n10. 多分类指标（每客户端自己的类空间）")
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 4, size=200)
    logits = rng.normal(size=(200, 4)) + np.eye(4)[labels] * 1.1
    probabilities = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    names = ["Normal", "Ball", "InnerRace", "OuterRace"]
    metrics = multiclass_metrics(labels, probabilities, class_names=names)
    predictions = probabilities.argmax(axis=1)

    record("多分类 accuracy 与 sklearn 一致",
           abs(metrics["accuracy"] - accuracy_score(labels, predictions)) < 1e-12)
    record("多分类 macro-F1 与 sklearn 一致",
           abs(metrics["macro_f1"] - f1_score(labels, predictions, average="macro",
                                              zero_division=0)) < 1e-12)
    record("多分类 balanced accuracy 与 sklearn 一致",
           abs(metrics["balanced_accuracy"] - balanced_accuracy_score(labels, predictions)) < 1e-12)
    record("多分类 OvR AUC 与 sklearn 一致",
           abs(metrics["roc_auc"] - roc_auc_score(labels, probabilities, multi_class="ovr",
                                                  average="macro")) < 1e-12)
    record("混淆矩阵与 sklearn 一致",
           metrics["confusion_matrix"] == confusion_matrix(labels, predictions,
                                                           labels=[0, 1, 2, 3]).tolist())
    record("逐类 F1 用类名作键",
           sorted(metrics["per_class_f1"]) == sorted(names), str(sorted(metrics["per_class_f1"])))
    record("最差类带类名",
           metrics["worst_class_name_f1"] in names and 0.0 <= metrics["worst_class_f1"] <= 1.0,
           "%s=%.4f" % (metrics["worst_class_name_f1"], metrics["worst_class_f1"]))

    # 缺类退化：只有一个类时 AUC 返回 nan 而不是抛异常
    single = multiclass_metrics(np.zeros(10, dtype=int), np.ones((10, 4)) / 4.0,
                               class_names=names)
    record("缺类时多分类 AUC 为 nan", single["roc_auc"] != single["roc_auc"])

    summary = aggregate_client_metrics({"Client1": metrics, "Client2": metrics})
    record("多分类也可做客户端宏平均",
           abs(summary["client_macro_f1"] - metrics["macro_f1"]) < 1e-12,
           "client_macro_f1=%.4f" % summary["client_macro_f1"])
    record("逐类支持数按类名合并",
           summary["class_support"]["Normal"] == 2 * metrics["class_support"]["Normal"],
           str(summary["class_support"]))
    record("混用口径时二分类支持数留空而不是算一半",
           summary["normal_support"] is None and summary["fault_support"] is None,
           "normal=%s fault=%s" % (summary["normal_support"], summary["fault_support"]))


# ------------------------------------- 11. 每客户端私有头（多分类 local 口径）
def check_private_heads(cfg, root, base_dir, setting, device, workdir):
    print("\n11. 每客户端私有头（task.target=local）")
    overrides = {
        "federated": {"algorithm": "local_only", "rounds": 1, "local_epochs": 1,
                      "participation": 1.0, "local_max_batches": 2},
        "model": {"name": "CNNLSTM"},
        "dataloader": {"batch_size": 32},
        "task": {"target": "local"},
    }
    # Client1 = CWRU 4 类，Client3 = PU 5 类：类别数不同，必须各自一份私有头
    clients = ["Client1", "Client3"]
    summary, meta = run_federated(cfg, root=root, base_dir=base_dir, setting=setting,
                                  device_spec=device, clients=clients, overrides=overrides,
                                  output_dir=workdir)
    record("任务口径记录为 local", meta["task_target"] == "local", str(meta["task_target"]))
    record("每客户端类别数分别取自 desc.json",
           meta["client_num_class"] == {"Client1": 4, "Client3": 5},
           str(meta["client_num_class"]))
    record("异构私有头时没有共同初始状态", meta["shared_initial_state"] is False)

    per_client = summary["test_per_client"]
    record("Client1 的指标是 4 类口径",
           len(per_client["Client1"]["per_class_f1"]) == 4
           and per_client["Client1"]["class_support"]["Normal"] >= 0,
           str(sorted(per_client["Client1"]["per_class_f1"])))
    record("Client3 的指标是 5 类口径",
           len(per_client["Client3"]["per_class_f1"]) == 5
           and "ART_IR" in per_client["Client3"]["per_class_f1"],
           str(sorted(per_client["Client3"]["per_class_f1"])))
    record("多分类结果里没有二分类专属键",
           "fault_f1" not in per_client["Client1"], str(sorted(per_client["Client1"])))

    checkpoint = torch.load(os.path.join(workdir, "best.pt"), map_location="cpu")
    # 取每个客户端状态里输出维度等于其类别数的那个二维权重（CNNLSTM 是 classifier.2.weight，
    # 换成别的模型时名字会变，所以按形状找而不是写死键名）
    shapes = {}
    for client_id, state in checkpoint["client_states"].items():
        num = meta["client_num_class"][client_id]
        found = [tuple(value.shape) for value in state.values()
                 if value.ndim == 2 and int(value.shape[0]) == num]
        shapes[client_id] = found
    record("checkpoint 里两个客户端的分类头形状不同",
           len(set(str(value) for value in shapes.values())) == 2, str(shapes))

    # 异构私有头不能聚合：必须明确报错，不能悄悄退化成 local_only
    try:
        run_federated(cfg, root=root, base_dir=base_dir, setting=setting, device_spec=device,
                      clients=clients,
                      overrides=dict(overrides, federated=dict(overrides["federated"],
                                                              algorithm="fedavg")),
                      output_dir=workdir + "_fedavg")
        raised = False
    except ValueError as exc:
        raised = "共享的初始状态" in str(exc)
    record("异构私有头 + fedavg 被明确拒绝", raised,
           "抛出 ValueError 且提示需要共享初始状态" if raised else "没有报错")
    shutil.rmtree(workdir + "_fedavg", ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="FedCoSP 第三阶段联邦学习验收")
    parser.add_argument("--config", default=os.path.join(ROOT, "configs", "fedcosp",
                                                         "server_validation_setting1.json"))
    parser.add_argument("--root", default=None)
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--setting", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workdir", default=None,
                        help="端到端自检的临时产物目录，默认建在 outputs/ 下并在结束时删除")
    parser.add_argument("--skip-end-to-end", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    print("=" * 72)
    print("第三阶段联邦学习代码验收")
    print("=" * 72)
    print("config :", args.config)
    print("device :", args.device)

    check_interfaces()
    check_aggregation()
    check_forward()
    check_fedprox()
    check_metrics()
    check_participation()
    check_state_flow()
    check_early_stopping()
    check_stop_metric()
    check_multiclass_metrics()

    if not args.skip_end_to_end:
        # 显式建在 outputs/ 下：某些机器（例如 /tmp 写满的 A6000）Python 的临时目录会退回
        # 当前工作目录，直接用 mkdtemp() 会把临时产物丢进仓库根目录。
        base = args.workdir or os.path.join(ROOT, "outputs")
        if not os.path.isdir(base):
            os.makedirs(base)
        workdir = tempfile.mkdtemp(prefix=".phase3_tmp_", dir=base)
        try:
            check_end_to_end(cfg, args.root, args.base_dir, args.setting, args.device, workdir)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        multiclass_dir = tempfile.mkdtemp(prefix=".phase3_mc_tmp_", dir=base)
        try:
            check_private_heads(cfg, args.root, args.base_dir, args.setting, args.device,
                                multiclass_dir)
        finally:
            shutil.rmtree(multiclass_dir, ignore_errors=True)

    failed = [item for item in CHECKS if not item["passed"]]
    print("\n" + "=" * 72)
    print("结论：%d 项检查，%d 项通过，%d 项失败"
          % (len(CHECKS), len(CHECKS) - len(failed), len(failed)))
    for item in failed:
        print("  !! %s %s" % (item["name"], item["detail"]))
    print("VERDICT:", "FAIL" if failed else "PASS")
    print("（工程自检，不是实验结果）")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
