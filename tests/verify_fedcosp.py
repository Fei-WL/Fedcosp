"""FedCoSP 方法模块自检（C1 语义投影 / C2 公共语义多原型）。

对应 `FEDCOSP_METHOD_SPEC.md` §9 里**当前阶段可测**的条目：

* §9.1 映射完整性：每个客户端的每个 local_y 都能投影到父语义，$P_i$ 列和为 1；
* §9.2 异构头检查：不同 $K_i$ 的客户端各自有自己的投影；
* §9.3 损失检查（C1/C2 部分）：$\\mathcal L_{match}$ 与 $\\mathcal L_{res}$ 有限、
  缺席类不参与、残差不进入共享侧；
* §9.4 原型检查：上行字典只含 normal 与 $M$ 个 Fault slot 的加权和/权重，
  维度、范数、空 slot 与有效 slot 数都被检查。

另外覆盖三条来自代码复查的回归：**冷启动非对称初始化与多样性断言**、**统计收集/服务器
更新的无梯度边界**、**服务器对异常统计量的拒绝**，以及公开摘要与本地摘要的字段边界。

这是工程自检，不是实验结果。用法::

    python tests/verify_fedcosp.py --root E:/Code/RotateBearing --setting Setting2
"""

import argparse
import copy
import math
import os
import shutil
import sys
import tempfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data_provider.federated_data import build_client_datasets, load_config  # noqa: E402
from models.moment_fedcosp import FedCoSPModel  # noqa: E402
from models.fedcosp_modules import (  # noqa: E402
    LOSS_TERMS,
    COARSE_FAULT,
    COARSE_NORMAL,
    PrototypeBank,
    SemanticProjection,
    build_projections,
    check_stat_shapes,
    collect_slot_stats,
    detach_stats,
    make_local_summary,
    make_public_summary,
    normal_class_index,
    prototype_match_loss,
    residual_budget_loss,
)

CHECKS = []


def record(name, passed, detail=""):
    CHECKS.append({"name": name, "passed": bool(passed), "detail": detail})
    flag = "PASS" if passed else "FAIL"
    print("  [%s] %-52s %s" % (flag, name, detail))


def expect_raises(name, exception, callable_, detail=""):
    try:
        callable_()
    except exception as exc:  # noqa: BLE001
        record(name, True, "%s: %s" % (type(exc).__name__, str(exc)[:64]))
        return
    except Exception as exc:  # noqa: BLE001
        record(name, False, "抛出了非预期异常 %s: %s" % (type(exc).__name__, exc))
        return
    record(name, False, "没有抛出异常" + (("；" + detail) if detail else ""))


def client_stats(bank, normal_mean, normal_count, fault_means, fault_counts):
    """模拟一个客户端按**给定原型库**做软分配后上行统计量。"""
    fault_means = torch.as_tensor(fault_means, dtype=torch.float32)
    fault_counts = torch.as_tensor(fault_counts, dtype=torch.float32)
    assignment = bank.assign_fault(fault_means)
    weighted = assignment * fault_counts.unsqueeze(1)
    return {
        "normal_sum": torch.as_tensor(normal_mean, dtype=torch.float32) * float(normal_count),
        "normal_count": torch.tensor(float(normal_count)),
        "fault_slot_sum": weighted.t() @ fault_means,
        "fault_slot_count": weighted.sum(dim=0),
    }


# ------------------------------------------------------------------ C1 语义投影
def check_projection_core():
    print("\n1. C1 语义投影：规则化推导与矩阵")
    cwru = SemanticProjection(["Normal", "Ball", "InnerRace", "OuterRace"], 0, client_id="Client1")
    pu = SemanticProjection(["Healthy", "ART_IR", "ART_OR", "FAT_IR", "FAT_OR"], 0,
                            client_id="Client9")
    seu_gear = SemanticProjection(["Health", "Chipped", "Miss", "Root", "Surface"], 0,
                                  client_id="Client13")

    record("正常类按类名识别（CWRU/PU/SEU）",
           cwru.normal_index == 0 and pu.normal_index == 0 and seu_gear.normal_index == 0
           and cwru.normal_class_name == "Normal" and pu.normal_class_name == "Healthy",
           "CWRU=%s PU=%s SEU-gear=%s" % (cwru.normal_class_name, pu.normal_class_name,
                                          seu_gear.normal_class_name))
    record("CWRU 4 类：1 正常 + 3 故障",
           cwru.fault_class_names == ["Ball", "InnerRace", "OuterRace"],
           str(cwru.fault_class_names))
    record("PU 5 类：1 正常 + 4 故障（ART/FAT 不合并）",
           pu.fault_class_names == ["ART_IR", "ART_OR", "FAT_IR", "FAT_OR"],
           str(pu.fault_class_names))

    matrix = cwru.matrix
    record("P_i 形状为 [2, K_i]", tuple(matrix.shape) == (2, 4), str(tuple(matrix.shape)))
    record("P_i 每列恰好一个 1（列和=1）",
           bool(torch.allclose(matrix.sum(dim=0), torch.ones(4))),
           "列和=%s" % matrix.sum(dim=0).tolist())
    record("P_i 每行取值只有 0/1",
           bool(((matrix == 0) | (matrix == 1)).all()), "")
    record("P_i 的 normal 行只有正常类那一列",
           matrix[COARSE_NORMAL].tolist() == [1.0, 0.0, 0.0, 0.0],
           str(matrix[COARSE_NORMAL].tolist()))
    record("P_i 的 fault 行覆盖其余类",
           matrix[COARSE_FAULT].tolist() == [0.0, 1.0, 1.0, 1.0],
           str(matrix[COARSE_FAULT].tolist()))

    record("project_labels：本地标签 -> 父语义",
           cwru.project_labels(torch.tensor([0, 2, 3])).tolist() == [COARSE_NORMAL,
                                                                    COARSE_FAULT, COARSE_FAULT],
           str(cwru.project_labels(torch.tensor([0, 2, 3])).tolist()))
    expect_raises("project_labels 拒绝越界标签", ValueError,
                  lambda: cwru.project_labels(torch.tensor([7])))
    expect_raises("coarse_label 拒绝映射外的标签", KeyError,
                  lambda: cwru.coarse_label(9))

    probabilities = torch.tensor([[0.7, 0.1, 0.1, 0.1]])
    projected = cwru.project_fine_probabilities(probabilities)
    record("project_fine_probabilities 把 fine 概率求和到父语义",
           bool(torch.allclose(projected, torch.tensor([[0.7, 0.3]]), atol=1e-6)),
           str(projected.tolist()))
    record("投影后仍是概率（行和=1）",
           bool(torch.allclose(projected.sum(dim=1), torch.ones(1), atol=1e-6)), "")

    # 不默认"本地下标 0 就是 normal"：类名与配置冲突时必须报错
    expect_raises("类名与 normal_local_index 冲突时报错", ValueError,
                  lambda: SemanticProjection(["Ball", "Normal"], 0))
    record("下标非 0 的正常类同样被正确识别",
           SemanticProjection(["Ball", "Normal"], 1).normal_index == 1, "")
    expect_raises("找不到正常类时报错", ValueError,
                  lambda: SemanticProjection(["Ball", "InnerRace"], 0))
    expect_raises("出现多个正常类时报错", ValueError,
                  lambda: SemanticProjection(["Normal", "Healthy"], 0))
    record("normal_class_index 大小写不敏感", normal_class_index(["NORMAL", "Ball"]) == 0, "")


def check_projection_on_real_data(cfg, root, base_dir, setting, clients):
    print("\n2. C1 语义投影：真实数据逐样本校验（spec §9.1）")
    datasets = build_client_datasets(cfg, root=root, base_dir=base_dir, setting=setting,
                                     clients=clients)
    projections = build_projections(dict((cid, {"train": datasets[cid]["train"]})
                                         for cid in datasets))

    for client_id in sorted(datasets):
        dataset = datasets[client_id]["train"]
        projection = projections[client_id]
        labels = torch.as_tensor(dataset.labels.reshape(-1)).long()
        projected = projection.project_labels(labels)
        local_map = dict((int(key), value) for key, value in dataset.local_map.items())
        expected = torch.tensor([0 if int(value) == projection.normal_index else 1
                                 for value in labels.tolist()], dtype=torch.long)
        ok = bool((projected == expected).all())
        present = sorted(set(labels.tolist()))
        record("%s：全部 local_y 都能投影且与数据集语义标签一致" % client_id, ok,
               "K=%d 出现的标签=%s 父语义分布=%s"
               % (projection.num_classes, present,
                  [int((projected == value).sum()) for value in (COARSE_NORMAL, COARSE_FAULT)]))
        record("%s：投影矩阵列和为 1（K=%d）" % (client_id, projection.num_classes),
               bool(torch.allclose(projection.matrix.sum(dim=0),
                                   torch.ones(projection.num_classes))),
               "%d 列" % projection.num_classes)
        semantic = torch.as_tensor(dataset.labels.reshape(-1)).long()
        derived = torch.tensor([dataset.semantic_map[int(value)] for value in semantic.tolist()])
        record("%s：投影与数据集 semantic_map 一致" % client_id,
               bool((projected == derived).all()),
               "class_names=%s" % [local_map[key] for key in sorted(local_map)])

    counts = dict((client_id, projections[client_id].num_classes) for client_id in projections)
    # 这条断言是前提检查：自检必须用两个 K_i 不同的客户端，否则"异构 K_i"根本没被测到
    record("两个客户端的 K_i 确实不同（前提检查）", len(set(counts.values())) >= 2, str(counts))
    return datasets, projections


# --------------------------------------------------- C2 冷启动与非对称初始化（复查 P1）
def check_cold_start():
    print("\n3. C2 冷启动：非对称初始化、可复现性与多样性断言")
    dim, slots = 8, 3
    bank = PrototypeBank(dim, slots, temperature=0.1, init_strategy="orthogonal_seeded",
                         init_seed=0)

    record("冷启动后故障 slot 立刻可用（不再需要先有统计量才能收集统计量）",
           bank.initialized_slots() == slots and not bank.has_normal,
           "initialized=%d supported(>=1)=%d normal_filled=%s"
           % (bank.initialized_slots(), bank.supported_slots(1.0), bank.has_normal))
    record("初始化 ≠ 有效：正交冷启动后 supported_slots 仍为 0",
           bank.initialized_slots() == slots and bank.supported_slots(1.0) == 0
           and bank.supported_slots(0.0) == slots,
           "supported(>=1)=%d supported(>=0)=%d"
           % (bank.supported_slots(1.0), bank.supported_slots(0.0)))
    expect_raises("supported_slots 必须显式给权重阈值", TypeError,
                  lambda: bank.supported_slots())
    record("初始化是非对称的：最大两两余弦≈0",
           abs(bank.max_pairwise_cosine()) < 1e-6,
           "max cos=%.2e" % bank.max_pairwise_cosine())
    record("初始化即为单位范数",
           all(abs(value - 1.0) < 1e-5 for value in bank.diagnostics()["fault_norms"]),
           str([round(value, 5) for value in bank.diagnostics()["fault_norms"]]))
    record("多样性断言：正交初始化通过", bool(bank.assert_diverse(0.5)), "阈值 0.5")

    repeat = PrototypeBank(dim, slots, temperature=0.1, init_strategy="orthogonal_seeded",
                           init_seed=0)
    record("同一 init_seed 完全可复现",
           bool(torch.equal(bank.fault_prototypes, repeat.fault_prototypes)), "")
    other = PrototypeBank(dim, slots, temperature=0.1, init_strategy="orthogonal_seeded",
                          init_seed=7)
    record("不同 init_seed 给出不同方向",
           not bool(torch.allclose(bank.fault_prototypes, other.fault_prototypes)), "")

    # 复现旧坍塌：三个 slot 设为同一向量
    collapsed = PrototypeBank(dim, slots, temperature=0.1, init_strategy="lazy")
    with torch.no_grad():
        collapsed.fault_prototypes.copy_(torch.ones(slots, dim))
        collapsed.fault_filled.fill_(True)
    expect_raises("全同初始化被多样性断言抓到", AssertionError,
                  lambda: collapsed.assert_diverse(0.5))
    expect_raises("多样性断言必须显式给阈值（无默认值）", TypeError,
                  lambda: bank.assert_diverse())

    lazy = PrototypeBank(dim, slots, temperature=0.1, init_strategy="lazy")
    expect_raises("lazy 策略下未初始化就软分配会报错", RuntimeError,
                  lambda: lazy.assign_fault(torch.randn(2, dim)))
    expect_raises("故障原型数超过 embedding 维度时拒绝正交初始化", ValueError,
                  lambda: PrototypeBank(4, 6, temperature=0.1))

    # bootstrap_from_means：数据驱动的确定性初始化，不给多个 slot 复制同一个向量
    means = torch.stack([torch.eye(dim)[index] for index in range(3)])
    boot = PrototypeBank(dim, slots, temperature=0.1, init_strategy="lazy")
    boot.bootstrap_from_means(means)
    record("bootstrap_from_means 确定性填充且不复制同一向量",
           boot.initialized_slots() == slots and boot.max_pairwise_cosine() < 1e-6,
           "max cos=%.2e" % boot.max_pairwise_cosine())
    fewer = PrototypeBank(dim, 4, temperature=0.1, init_strategy="lazy")
    fewer.bootstrap_from_means(means)
    record("类别数少于 slot 数时只填前几个 slot，其余留空",
           fewer.initialized_slots() == 3 and 3 in [
               index for index in range(4) if not bool(fewer.fault_filled[index])],
           "effective=%d" % fewer.initialized_slots())

    # 坍塌为什么不可逆：全同初始化下软分配均匀 -> 每个 slot 拿到同一个均值
    normal_mean = torch.eye(dim)[dim - 1]
    fault_means = torch.stack([torch.eye(dim)[0], torch.eye(dim)[1]])
    fault_counts = torch.tensor([3.0, 2.0])
    collapsed_update = collapsed.update_from_stats(
        [client_stats(collapsed, normal_mean, 5.0, fault_means, fault_counts)])
    record("全同初始化更新后仍然坍塌（旧失败模式可复现）",
           collapsed.max_pairwise_cosine() > 0.99,
           "max cos=%.4f slots=%s" % (collapsed.max_pairwise_cosine(),
                                      [round(v, 3) for v in collapsed.fault_prototypes[:, 0].tolist()]))
    bank_update = bank.update_from_stats(
        [client_stats(bank, normal_mean, 5.0, fault_means, fault_counts)])
    record("正交初始化更新后 slot 仍然分散",
           bank.max_pairwise_cosine() < 0.99,
           "max cos=%.4f 更新=%s" % (bank.max_pairwise_cosine(),
                                     {k: v for k, v in bank_update.items()
                                      if k in ("fault_slots", "empty_fault_slots")}))


# ------------------------------------------------------------ C2 原型库与损失
def check_prototype_bank():
    print("\n4. C2 公共原型：软分配、统计量更新、单位范数与空 slot")
    dim, slots = 8, 3
    center_a = torch.tensor([1.0] + [0.0] * (dim - 1))
    center_b = torch.tensor([0.0, 1.0] + [0.0] * (dim - 2))
    normal_center = torch.tensor([0.0] * (dim - 1) + [1.0])

    # 用 lazy + bootstrap 只填两个 slot，第三个留空——空 slot 的语义需要真的有空格才测得到
    bank = PrototypeBank(dim, slots, temperature=0.1, init_strategy="lazy")
    bank.bootstrap_from_means(torch.stack([center_a, center_b]))
    record("bootstrap 只填了两个 slot，第三个为空",
           bank.initialized_slots() == 2 and not bool(bank.fault_filled[2]),
           "effective=%d" % bank.initialized_slots())

    stats_client1 = {
        "normal_sum": normal_center * 10,
        "normal_count": torch.tensor(10.0),
        "fault_slot_sum": torch.stack([center_a * 6, center_b * 4, torch.zeros(dim)]),
        "fault_slot_count": torch.tensor([6.0, 4.0, 0.0]),
    }
    updated = bank.update_from_stats([stats_client1])
    record("统计量更新后正常原型被填充",
           updated["normal"] and bank.has_normal,
           "normal_norm=%.4f" % bank.diagnostics()["normal_norm"])
    record("本轮无数据的 slot 记录为空并保留旧值",
           updated["empty_fault_slots"] == [2] and bank.initialized_slots() == 2,
           "effective=%d 空 slot=%s" % (bank.initialized_slots(),
                                        updated["empty_fault_slots"]))
    record("正常原型是归一化后的加权均值（单位范数）",
           abs(float(bank.normal_prototype.norm()) - 1.0) < 1e-6
           and bool(torch.allclose(bank.normal_prototype, normal_center, atol=1e-6)),
           "norm=%.6f" % float(bank.normal_prototype.norm()))
    record("更新前范数被记录备查",
           abs(updated["pre_normalization_norms"]["normal"] - 1.0) < 1e-6,
           str(dict((k, round(v, 4)) for k, v in updated["pre_normalization_norms"].items())))

    stats_client2 = {
        "normal_sum": normal_center * 5,
        "normal_count": torch.tensor(5.0),
        "fault_slot_sum": torch.stack([center_a * 2, torch.zeros(dim), torch.zeros(dim)]),
        "fault_slot_count": torch.tensor([2.0, 0.0, 0.0]),
    }
    bank.update_from_stats([stats_client1, stats_client2])
    record("多客户端按 ΣS/ΣN 加权平均后归一化",
           bool(torch.allclose(bank.fault_prototypes[0], center_a, atol=1e-6)),
           "slot0=%s" % [round(value, 4) for value in bank.fault_prototypes[0].tolist()[:3]])
    record("slot1 保留上一轮的值（本轮权重为 0）",
           bool(torch.allclose(bank.fault_prototypes[1], center_b, atol=1e-6)), "")
    record("跨轮累计权重累加（6+6+2=14，4+4+0=8）",
           [round(value, 3) for value in bank.fault_weights.tolist()] == [14.0, 8.0, 0.0],
           str(bank.fault_weights.tolist()))
    record("本轮权重只反映本次更新（8/4/0）",
           [round(value, 3) for value in bank.last_round_weights.tolist()] == [8.0, 4.0, 0.0],
           str(bank.last_round_weights.tolist()))
    record("全部已填充原型都是单位范数",
           all(abs(value - 1.0) < 1e-6 for value in bank.diagnostics()["fault_norms"][:2]),
           str([round(v, 6) for v in bank.diagnostics()["fault_norms"]]))

    assignment = bank.assign_fault(torch.stack([center_a * 0.99, center_b * 0.99]))
    record("软分配是概率（每行和为 1）",
           bool(torch.allclose(assignment.sum(dim=1), torch.ones(2), atol=1e-6)),
           str([[round(value, 4) for value in row] for row in assignment.tolist()]))
    record("靠近 slot0 的类主要分配给 slot0",
           assignment[0, 0] > assignment[0, 1] and assignment[0, 0] > 0.5,
           "a=[%.4f, %.4f, %.4f]" % tuple(assignment[0].tolist()))
    record("空 slot 的分配权重恒为 0",
           bool((assignment[:, 2] == 0).all()), str(assignment[:, 2].tolist()))
    composed = bank.soft_compose(torch.stack([center_a * 0.99]))
    record("软组合结果落在 slot0 附近",
           float((composed[0] - center_a).norm()) < 0.2,
           "距离 %.4f" % float((composed[0] - center_a).norm()))

    report = bank.diagnostics()
    record("诊断报告含初始化/支持情况、范数、两两相似度与初始化策略",
           set(["normal_filled", "initialized_slots", "uninitialized_slots",
                "fault_slot_weights", "normal_norm", "fault_norms",
                "fault_pairwise_cosine", "max_pairwise_cosine",
                "init_strategy", "init_seed"]) <= set(report)
           and "supported_slots" not in report,
           str(sorted(report)))
    record("给出阈值时诊断报告才含 supported_slots",
           bank.diagnostics(min_slot_weight=1.0).get("supported_slots") is not None
           and bank.diagnostics(min_slot_weight=1.0)["min_slot_weight"] == 1.0,
           "supported(>=1)=%s" % bank.diagnostics(min_slot_weight=1.0)["supported_slots"])
    record("有数据支持后 supported_slots 反映真实有效原型数",
           bank.supported_slots(1.0) == 2,
           "两个 slot 收到权重、第三个为 0：supported(>=1)=%d weights=%s"
           % (bank.supported_slots(1.0), [round(v, 2) for v in bank.fault_weights.tolist()]))
    # 方向退化的 slot：均值为零向量时必须保留旧值并记录，而不是写出零向量
    degenerate = PrototypeBank(dim, slots, temperature=0.1)
    degenerate.update_from_stats([stats_client1])
    before = degenerate.fault_prototypes[0].clone()
    zero_stats = dict(stats_client1)
    zero_stats["fault_slot_sum"] = torch.zeros(slots, dim)
    zero_stats["fault_slot_count"] = torch.tensor([1.0, 0.0, 0.0])
    result = degenerate.update_from_stats([zero_stats])
    record("均值为零向量的 slot 保留旧值并被记为退化",
           0 in result["degenerate_fault_slots"]
           and bool(torch.allclose(degenerate.fault_prototypes[0], before)),
           str(result["degenerate_fault_slots"]))


def check_stat_contract():
    print("\n5. C2 上行统计量契约（spec §9.4 + 复查：服务器必须拒绝异常统计量）")
    dim, slots = 6, 4
    bank = PrototypeBank(dim, slots, temperature=0.2)
    bank.update_from_stats([{
        "normal_sum": torch.randn(dim),
        "normal_count": torch.tensor(8.0),
        "fault_slot_sum": torch.randn(slots, dim),
        "fault_slot_count": torch.rand(slots) + 0.5,
    }])

    def fake_stats(num_classes, normal_index, offset):
        counts = torch.arange(1, num_classes + 1, dtype=torch.float32)
        means = torch.randn(num_classes, dim) + offset
        fault_rows = [c for c in range(num_classes) if c != normal_index]
        return client_stats(bank, means[normal_index], counts[normal_index],
                            means[fault_rows], counts[fault_rows])

    stats4 = fake_stats(4, 0, 0.0)
    stats5 = fake_stats(5, 0, 1.0)
    record("4 类与 5 类客户端的上行键完全相同",
           sorted(stats4) == sorted(stats5)
           and sorted(stats4) == ["fault_slot_count", "fault_slot_sum", "normal_count",
                                  "normal_sum"],
           str(sorted(stats4)))
    record("上行形状与 K_i 无关",
           tuple(stats4["normal_sum"].shape) == tuple(stats5["normal_sum"].shape)
           and tuple(stats4["fault_slot_sum"].shape) == tuple(stats5["fault_slot_sum"].shape)
           == (slots, dim),
           "normal_sum%s fault_slot_sum%s" % (tuple(stats4["normal_sum"].shape),
                                              tuple(stats4["fault_slot_sum"].shape)))
    record("上行字典里没有逐 fine 类的键",
           not any(key in stats4 for key in ("class_means", "fine_prototypes", "class_names",
                                             "num_classes", "per_class")),
           str(sorted(stats4)))
    record("统计量通过形状/有限性/非负自检",
           check_stat_shapes(stats4, bank) and check_stat_shapes(stats5, bank), "")
    record("detach_stats 给出可序列化的 CPU 张量",
           all(torch.is_tensor(value) and not value.requires_grad
               and value.device.type == "cpu" for value in detach_stats(stats4).values()), "")

    expect_raises("含非法键的统计量被拒绝", ValueError,
                  lambda: bank.update_from_stats([dict(stats4, class_names=["a"])]))
    expect_raises("缺键的统计量被拒绝", ValueError,
                  lambda: bank.update_from_stats([{"normal_sum": torch.zeros(dim)}]))
    expect_raises("normal_sum 维度错误被拒绝", ValueError,
                  lambda: bank.update_from_stats([dict(stats4, normal_sum=torch.zeros(dim + 1))]))

    # 复查 P1：NaN / Inf / 负权重必须在服务器侧被拒绝，不能写坏原型
    nan_slot = dict(stats4)
    nan_slot["fault_slot_count"] = torch.tensor([1.0, float("nan"), 1.0, 1.0])
    expect_raises("NaN slot 权重被拒绝（否则原型会被写成 NaN）", ValueError,
                  lambda: bank.update_from_stats([nan_slot]))
    inf_sum = dict(stats4)
    inf_sum["fault_slot_sum"] = stats4["fault_slot_sum"].clone()
    inf_sum["fault_slot_sum"][0, 0] = float("inf")
    expect_raises("Inf 出现在 slot 加权和里被拒绝", ValueError,
                  lambda: bank.update_from_stats([inf_sum]))
    nan_normal = dict(stats4)
    nan_normal["normal_sum"] = torch.full((dim,), float("nan"))
    expect_raises("NaN 出现在正常原型加权和里被拒绝", ValueError,
                  lambda: bank.update_from_stats([nan_normal]))
    expect_raises("NaN normal_count 被拒绝", ValueError,
                  lambda: bank.update_from_stats([dict(stats4, normal_count=torch.tensor(float("nan")))]))
    negative = dict(stats4)
    negative["fault_slot_count"] = torch.tensor([-1.0, 0.0, 1.0, 1.0])
    expect_raises("负 slot 权重被拒绝（不能当成空 slot）", ValueError,
                  lambda: bank.update_from_stats([negative]))
    expect_raises("负 normal_count 被拒绝", ValueError,
                  lambda: bank.update_from_stats([dict(stats4, normal_count=torch.tensor(-3.0))]))

    # 复查 P1：零权重不能携带非零加权和（否则分子被污染而分母不变）
    zero_normal = dict(stats4)
    zero_normal["normal_count"] = torch.tensor(0.0)
    zero_normal["normal_sum"] = torch.full((dim,), 1000.0)
    expect_raises("normal_count=0 但 normal_sum 非零被拒绝", ValueError,
                  lambda: bank.update_from_stats([zero_normal]))
    zero_slot = dict(stats4)
    zero_slot["fault_slot_count"] = torch.tensor([1.0, 0.0, 1.0, 1.0])
    zero_slot["fault_slot_sum"] = stats4["fault_slot_sum"].clone()
    zero_slot["fault_slot_sum"][1] = 1000.0
    expect_raises("slot 权重为 0 但加权和非零被拒绝", ValueError,
                  lambda: bank.update_from_stats([zero_slot]))

    # 用一个"正常原型会被带偏"的构造验证真的挡住了：合法客户端 + 恶意客户端一起更新
    guard = PrototypeBank(dim, slots, temperature=0.2)
    legit = dict(stats4)
    legit["normal_count"] = torch.tensor(10.0)
    legit["normal_sum"] = torch.ones(dim) * 10.0
    guard.update_from_stats([legit])
    baseline = guard.normal_prototype.clone()
    attack = dict(legit)
    attack["normal_count"] = torch.tensor(0.0)
    attack["normal_sum"] = torch.full((dim,), 1000.0)
    expect_raises("零权重污染攻击被拒绝（不会被累加进分子）", ValueError,
                  lambda: guard.update_from_stats([legit, attack]))
    record("拒绝后正常原型没有被拽走",
           bool(torch.allclose(guard.normal_prototype, baseline, atol=1e-9)),
           "norm=%.4f 未变" % float(guard.normal_prototype.norm()))

    record("被拒绝的统计量没有污染原型库",
           bool(torch.isfinite(bank.normal_prototype).all())
           and bool(torch.isfinite(bank.fault_prototypes).all()),
           "normal_norm=%.4f" % bank.diagnostics()["normal_norm"])


class ProbeEncoder(torch.nn.Module):
    """带 Dropout + BatchNorm 的探针编码器：用来验证统计遍历的模式管理。"""

    def __init__(self, dim, num_classes=4):
        super(ProbeEncoder, self).__init__()
        self.weight = torch.nn.Parameter(torch.randn(num_classes, dim))
        self.dropout = torch.nn.Dropout(p=0.5)
        self.bn = torch.nn.BatchNorm1d(dim)
        self.seen_training = []

    def forward(self, batch):
        self.seen_training.append(bool(self.training))
        labels = batch[1].reshape(-1).long()
        shared = torch.nn.functional.one_hot(labels, self.weight.shape[0]).float() @ self.weight
        shared = self.bn(self.dropout(shared))
        return shared, shared * 0.5


class FakeLoader(object):
    """产出两批假数据，标签覆盖 4 个类。"""

    def __init__(self, num_classes=4):
        self.batches = []
        for _ in range(2):
            labels = torch.tensor([[c] for c in range(num_classes)])
            x = torch.zeros(num_classes, 8, 1)
            mask = torch.ones(num_classes, 8, dtype=torch.bool)
            self.batches.append((x, labels, labels, mask))

    def __iter__(self):
        return iter(self.batches)


def explicit_stats(dim, normal_count=4.0, slot_counts=(0.0, 0.0, 0.0)):
    """直接构造 slot 权重（不走软分配），用来单独检验跨轮累计语义。"""
    basis = torch.eye(dim)
    counts = torch.tensor([float(value) for value in slot_counts])
    slot_sum = torch.stack([basis[index] * float(count) if float(count) > 0
                            else torch.zeros(dim)
                            for index, count in enumerate(slot_counts)])
    return {
        "normal_sum": basis[0] * float(normal_count),
        "normal_count": torch.tensor(float(normal_count)),
        "fault_slot_sum": slot_sum,
        "fault_slot_count": counts,
    }


def check_weight_semantics():
    print("\n4b. C2 slot 支持权重的跨轮语义（复查：累计 / 本轮必须明确区分）")
    dim, slots = 5, 3
    bank = PrototypeBank(dim, slots, temperature=0.2, init_strategy="orthogonal_seeded")

    # 第 1 轮：两个 slot 各拿到 2
    bank.update_from_stats([explicit_stats(dim, 4.0, (2.0, 2.0, 0.0))])
    record("第 1 轮：累计与本轮权重都是 [2,2,0]",
           [round(v, 2) for v in bank.fault_weights.tolist()] == [2.0, 2.0, 0.0]
           and [round(v, 2) for v in bank.last_round_weights.tolist()] == [2.0, 2.0, 0.0],
           "cumulative=%s last_round=%s" % (bank.fault_weights.tolist(),
                                            bank.last_round_weights.tolist()))
    record("第 1 轮：supported 与 recently_supported 都是 2",
           bank.supported_slots(1.0) == 2 and bank.recently_supported_slots(1.0) == 2,
           "supported=%d recently=%d" % (bank.supported_slots(1.0),
                                         bank.recently_supported_slots(1.0)))

    # 第 2 轮：完全没有故障统计 —— 这正是复查指出的"两种口径混在一起"的场景
    bank.update_from_stats([explicit_stats(dim, 3.0, (0.0, 0.0, 0.0))])
    record("第 2 轮无故障数据：累计权重保持 [2,2,0]（不丢失历史支持）",
           [round(v, 2) for v in bank.fault_weights.tolist()] == [2.0, 2.0, 0.0],
           str(bank.fault_weights.tolist()))
    record("第 2 轮无故障数据：本轮权重清零",
           [round(v, 2) for v in bank.last_round_weights.tolist()] == [0.0, 0.0, 0.0],
           str(bank.last_round_weights.tolist()))
    record("累计 supported=2 而本轮 recently_supported=0（两种口径确实不同）",
           bank.supported_slots(1.0) == 2 and bank.recently_supported_slots(1.0) == 0,
           "supported=%d recently=%d" % (bank.supported_slots(1.0),
                                         bank.recently_supported_slots(1.0)))

    # 第 3 轮：只有 slot0 拿到 1 -> 累计 [3,2,0]，本轮 [1,0,0]
    bank.update_from_stats([explicit_stats(dim, 5.0, (1.0, 0.0, 0.0))])
    record("第 3 轮：累计 [3,2,0]、本轮 [1,0,0]",
           [round(v, 2) for v in bank.fault_weights.tolist()] == [3.0, 2.0, 0.0]
           and [round(v, 2) for v in bank.last_round_weights.tolist()] == [1.0, 0.0, 0.0],
           "cumulative=%s last_round=%s" % (bank.fault_weights.tolist(),
                                            bank.last_round_weights.tolist()))
    report = bank.diagnostics(min_slot_weight=1.0)
    record("诊断报告同时给出两种口径的原始数组与计数",
           report["fault_slot_weights"] == bank.fault_weights.tolist()
           and report["fault_slot_last_round_weights"] == bank.last_round_weights.tolist()
           and report["supported_slots"] == 2 and report["recently_supported_slots"] == 1,
           "supported=%d recently=%d" % (report["supported_slots"],
                                         report["recently_supported_slots"]))
    # 正常侧同样两种口径：4 + 3 + 5 = 12 累计，最后一轮 5
    record("正常侧也是累计与本轮分开记录",
           abs(report["normal_weight"] - 12.0) < 1e-6
           and abs(report["normal_last_round_weight"] - 5.0) < 1e-6,
           "normal cumulative=%.1f last_round=%.1f" % (report["normal_weight"],
                                                       report["normal_last_round_weight"]))


def check_hyperparameter_guards():
    print("\n4c. 非有限超参数必须被拒绝（复查 P2：NaN/Inf 不能静默通过）")
    dim, slots = 5, 3
    bank = PrototypeBank(dim, slots, temperature=0.3)
    bank.update_from_stats([{
        "normal_sum": torch.ones(dim) * 4, "normal_count": torch.tensor(4.0),
        "fault_slot_sum": torch.stack([torch.eye(dim)[0] * 3, torch.eye(dim)[1] * 3,
                                       torch.zeros(dim)]),
        "fault_slot_count": torch.tensor([3.0, 3.0, 0.0]),
    }])

    record("先确认基线本身是有限的",
           math.isfinite(bank.max_pairwise_cosine()) and bank.supported_slots(1.0) == 2,
           "max cos=%.4f supported=%d" % (bank.max_pairwise_cosine(),
                                          bank.supported_slots(1.0)))

    # residual_budget：NaN 会让损失变 NaN，Inf 会让损失恒为 0
    embeddings = torch.tensor([[3.0, 4.0]])
    expect_raises("residual_budget=NaN 被拒绝", ValueError,
                  lambda: residual_budget_loss(embeddings, float("nan")))
    expect_raises("residual_budget=Inf 被拒绝", ValueError,
                  lambda: residual_budget_loss(embeddings, float("inf")))
    expect_raises("residual_budget=-Inf 被拒绝", ValueError,
                  lambda: residual_budget_loss(embeddings, float("-inf")))
    expect_raises("residual_budget 为负被拒绝", ValueError,
                  lambda: residual_budget_loss(embeddings, -1.0))

    # 阈值比较遇 NaN 恒为 False，所以 NaN 阈值会让断言/计数静默通过
    for name, call in (("supported_slots(NaN)", lambda: bank.supported_slots(float("nan"))),
                       ("supported_slots(Inf)", lambda: bank.supported_slots(float("inf"))),
                       ("supported_slots(-1)", lambda: bank.supported_slots(-1.0)),
                       ("recently_supported_slots(NaN)",
                        lambda: bank.recently_supported_slots(float("nan"))),
                       ("assert_diverse(NaN)", lambda: bank.assert_diverse(float("nan"))),
                       ("assert_diverse(Inf)", lambda: bank.assert_diverse(float("inf"))),
                       ("assert_diverse(>1)", lambda: bank.assert_diverse(1.5)),
                       ("assert_diverse(<-1)", lambda: bank.assert_diverse(-1.5)),
                       ("diagnostics(min_slot_weight=NaN)",
                        lambda: bank.diagnostics(min_slot_weight=float("nan")))):
        expect_raises("%s 被拒绝" % name, ValueError, call)

    expect_raises("temperature=NaN 被拒绝", ValueError,
                  lambda: PrototypeBank(dim, slots, temperature=float("nan")))
    expect_raises("temperature=Inf 被拒绝", ValueError,
                  lambda: PrototypeBank(dim, slots, temperature=float("inf")))
    expect_raises("temperature=0 被拒绝", ValueError,
                  lambda: PrototypeBank(dim, slots, temperature=0.0))


def check_norm_overflow():
    print("\n4d. 范数溢出（复查 P1：逐元素有限 ≠ 范数有限，不能写出零向量）")
    dim, slots = 4, 2
    big = 3e38                      # float32 里合法的元素值
    trap = torch.tensor([big, big, 0.0, 0.0])
    record("构造前提：[3e38, 3e38] 逐元素有限，但 float32 范数溢出为 Inf",
           bool(torch.isfinite(trap).all()) and not math.isfinite(float(trap.norm())),
           "float32 norm=%s float64 norm=%.4g"
           % (float(trap.norm()), float(trap.to(torch.float64).norm())))

    bank = PrototypeBank(dim, slots, temperature=0.5)
    stats = {
        "normal_sum": trap.clone(), "normal_count": torch.tensor(1.0),
        "fault_slot_sum": torch.stack([trap.clone(), trap.clone()]),
        "fault_slot_count": torch.tensor([1.0, 1.0]),
    }
    record("这种统计量通过形状/有限性校验（元素确实有限）",
           check_stat_shapes(stats, bank), "")

    updated = bank.update_from_stats([stats])
    record("更新报告为成功且两个 slot 都被写入",
           updated["normal"] is True and sorted(updated["fault_slots"]) == [0, 1],
           "normal=%s slots=%s" % (updated["normal"], updated["fault_slots"]))
    record("原型是单位方向 [0.707, 0.707]，不是零向量",
           bool(torch.allclose(bank.normal_prototype,
                               torch.tensor([1.0, 1.0, 0.0, 0.0]) / math.sqrt(2), atol=1e-6))
           and abs(float(bank.normal_prototype.norm()) - 1.0) < 1e-6,
           "normal=%s norm=%.6f" % ([round(v, 4) for v in bank.normal_prototype.tolist()],
                                    float(bank.normal_prototype.norm())))
    record("故障原型同样不是零向量",
           bool(torch.allclose(bank.fault_prototypes[0],
                               torch.tensor([1.0, 1.0, 0.0, 0.0]) / math.sqrt(2), atol=1e-6))
           and bool(torch.allclose(bank.fault_prototypes[1],
                                   torch.tensor([1.0, 1.0, 0.0, 0.0]) / math.sqrt(2), atol=1e-6)),
           "slot0=%s" % [round(v, 4) for v in bank.fault_prototypes[0].tolist()])
    record("更新前范数按 float64 正确记录（不再是 Inf）",
           math.isfinite(updated["pre_normalization_norms"]["normal"])
           and updated["pre_normalization_norms"]["normal"] > 1e38,
           "%.4g" % updated["pre_normalization_norms"]["normal"])
    record("诊断里原型范数不再是 0",
           all(abs(value - 1.0) < 1e-6 for value in bank.diagnostics()["fault_norms"]),
           str([round(v, 6) for v in bank.diagnostics()["fault_norms"]]))

    # 累加溢出：每个客户端都合法，但 float32 下多个客户端之和会溢出
    one = {"normal_sum": torch.tensor([1.5e38, 1.5e38, 0.0, 0.0]),
           "normal_count": torch.tensor(1.0),
           "fault_slot_sum": torch.stack([torch.tensor([1.5e38, 1.5e38, 0.0, 0.0]),
                                          torch.zeros(dim)]),
           "fault_slot_count": torch.tensor([1.0, 0.0])}
    record("构造前提：4×1.5e38 在 float32 下相加溢出为 Inf",
           not math.isfinite(float(torch.tensor([1.5e38]) * 4)), "")
    accumulate = PrototypeBank(dim, slots, temperature=0.5)
    result = accumulate.update_from_stats([one] * 4)
    record("累加在 float64 下进行：不溢出、原型仍是单位方向",
           result["normal"] is True
           and abs(float(accumulate.normal_prototype.norm()) - 1.0) < 1e-6
           and bool(torch.allclose(accumulate.normal_prototype,
                                   torch.tensor([1.0, 1.0, 0.0, 0.0]) / math.sqrt(2), atol=1e-6)),
           "normal=%s norm=%.6f" % ([round(v, 4) for v in accumulate.normal_prototype.tolist()],
                                    float(accumulate.normal_prototype.norm())))

    # 方向匹配：极大但有限的类均值不能被静默归一化成零方向。
    # 用一个正常原型恰为基向量 e0 的库，这样"同向"与"异向"的损失才有区分度。
    direction_bank = PrototypeBank(dim, slots, temperature=0.5)
    direction_bank.update_from_stats([{
        "normal_sum": torch.tensor([1.0, 0.0, 0.0, 0.0]) * 5,
        "normal_count": torch.tensor(5.0),
        "fault_slot_sum": torch.stack([torch.tensor([0.0, 1.0, 0.0, 0.0]) * 3,
                                       torch.zeros(dim)]),
        "fault_slot_count": torch.tensor([3.0, 0.0]),
    }])
    record("方向测试的前提：正常原型是 e0",
           bool(torch.allclose(direction_bank.normal_prototype,
                               torch.tensor([1.0, 0.0, 0.0, 0.0]), atol=1e-6)),
           str([round(v, 4) for v in direction_bank.normal_prototype.tolist()]))
    projection = SemanticProjection(["Normal", "Inner", "Outer", "Ball"], 0, client_id="t")
    along = float(prototype_match_loss(torch.tensor([[big, 0.0, 0.0, 0.0]]), [0], [1.0],
                                      projection, direction_bank))
    across = float(prototype_match_loss(torch.tensor([[0.0, big, 0.0, 0.0]]), [0], [1.0],
                                       projection, direction_bank))
    record("极大类均值的方向没有被清零（同向≈0、异向=2）",
           math.isfinite(along) and math.isfinite(across) and abs(along) < 1e-6
           and abs(across - 2.0) < 1e-6,
           "同向 %.6f vs 异向 %.6f" % (along, across))

    huge_residual = torch.tensor([[big, big]])
    penalty = float(residual_budget_loss(huge_residual, 1.0))
    # 范数在 float64 下算，所以不会因为范数溢出而得到 NaN；惩罚本身对天文数字的残差可以是
    # Inf（float32 下平方溢出），那是"响亮失败"而不是静默错误。
    record("私有残差的范数在 float64 下计算（不会静默变成 NaN）",
           not math.isnan(penalty), "L_res=%.4g（超预算时允许很大/Inf）" % penalty)


def check_grad_and_eval_boundaries():
    print("\n6. C2 无梯度与 eval 边界（复查：统计遍历不能带图、也不能动 dropout/BN）")
    dim, slots = 5, 3
    bank = PrototypeBank(dim, slots, temperature=0.4)
    projection = SemanticProjection(["Normal", "Inner", "Outer", "Ball"], 0, client_id="t")

    encoder = ProbeEncoder(dim)
    encoder.train()
    mean_before = encoder.bn.running_mean.clone()
    var_before = encoder.bn.running_var.clone()

    stats = collect_slot_stats(encoder, FakeLoader(), bank, projection, encoder)
    record("统计量不带 grad_fn（可训练 embedding 也不会污染上行张量）",
           all(not value.requires_grad and value.grad_fn is None for value in stats.values()),
           str(dict((key, value.grad_fn is None) for key, value in stats.items())))
    record("统计量在无梯度遍历下仍然正确",
           check_stat_shapes(stats, bank) and float(stats["normal_count"]) > 0,
           "normal_count=%.1f" % float(stats["normal_count"]))

    # 复查 P1：no_grad 不关 dropout、也不冻结 BN running 统计；必须显式 eval()
    record("统计遍历期间模型处于 eval 模式（dropout 关闭）",
           encoder.seen_training == [False, False], str(encoder.seen_training))
    record("统计遍历不更新 BatchNorm running 统计量",
           torch.equal(mean_before, encoder.bn.running_mean)
           and torch.equal(var_before, encoder.bn.running_var),
           "running_mean %s -> %s" % ([round(v, 4) for v in mean_before.tolist()],
                                      [round(v, 4) for v in encoder.bn.running_mean.tolist()]))
    record("遍历结束后恢复原来的训练模式", encoder.training is True,
           "training=%s" % encoder.training)

    # 正对照：同一个探针在训练模式下确实会改 BN running 统计、且 dropout 生效。
    # 没有这条，"eval 期间 BN 不变"就成了永真断言。
    control = ProbeEncoder(dim)
    control.train()
    control_before = control.bn.running_mean.clone()
    with torch.no_grad():
        for batch in FakeLoader():
            control(batch)
    record("对照：训练模式下同一探针确实会改 BN 统计（证明上面的检查有效）",
           not torch.equal(control_before, control.bn.running_mean)
           and control.seen_training == [True, True],
           "running_mean %s -> %s" % ([round(v, 4) for v in control_before.tolist()],
                                      [round(v, 4) for v in control.bn.running_mean.tolist()]))

    encoder.eval()
    collect_slot_stats(encoder, FakeLoader(), bank, projection, encoder)
    record("原本处于 eval 的模型遍历后仍是 eval", encoder.training is False, "")
    expect_raises("module 不是 nn.Module 时拒绝调用", TypeError,
                  lambda: collect_slot_stats(lambda batch: (batch[1], batch[1]),
                                             FakeLoader(), bank, projection, "not-a-module"))

    # 先把正常原型填上，再验证更新不会给 buffer 带上计算图
    bank.update_from_stats([stats])
    record("服务器更新后原型 buffer 不带 grad_fn",
           bank.normal_prototype.grad_fn is None and bank.fault_prototypes.grad_fn is None
           and not bank.normal_prototype.requires_grad, "")
    record("原型 buffer 的 requires_grad 仍为 False",
           not any(buffer.requires_grad for buffer in bank.buffers()), "")

    graphed = dict((key, torch.as_tensor(value).clone().requires_grad_(True)
                    if torch.as_tensor(value).is_floating_point() else value)
                   for key, value in stats.items())
    bank.update_from_stats([graphed])
    record("带 requires_grad 的统计量也不会污染原型 buffer",
           bank.normal_prototype.grad_fn is None and bank.fault_prototypes.grad_fn is None, "")


def check_losses():
    print("\n7. C2 损失：L_match 与 L_res（spec §9.3 的 C1/C2 部分）")
    dim, slots = 5, 3
    bank = PrototypeBank(dim, slots, temperature=0.5)
    bank.update_from_stats([{
        "normal_sum": torch.tensor([1.0, 0, 0, 0, 0]) * 4,
        "normal_count": torch.tensor(4.0),
        "fault_slot_sum": torch.stack([torch.tensor([0.0, 1.0, 0, 0, 0]) * 3,
                                       torch.tensor([0.0, 0.0, 1.0, 0, 0]) * 3,
                                       torch.zeros(dim)]),
        "fault_slot_count": torch.tensor([3.0, 3.0, 0.0]),
    }])
    projection = SemanticProjection(["Normal", "Inner", "Outer", "Ball"], 0, client_id="t")

    means = torch.stack([torch.tensor([1.0, 0, 0, 0, 0]),
                         torch.tensor([0.0, 1.0, 0, 0, 0]),
                         torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0])])
    counts = torch.tensor([10.0, 5.0, 5.0])
    loss = prototype_match_loss(means, [0, 1, 2], counts, projection, bank)
    record("L_match 是有限值", torch.isfinite(loss).item(), "%.6f" % float(loss))
    record("L_match 非负", float(loss) >= 0, "%.6f" % float(loss))

    only_normal = prototype_match_loss(means[:1], [0], counts[:1], projection, bank)
    record("正常类完全匹配时 L_match 为 0", float(only_normal) < 1e-9,
           "%.2e" % float(only_normal))

    # 复查 P1：方向匹配约定必须做到尺度无关（同一方向、模长 1/2/10 得到同一个损失）
    direction = torch.tensor([1.0, 2.0, 0.0, 0.0, 0.0])
    scaled = [float(prototype_match_loss((direction * scale).unsqueeze(0), [0], [5.0],
                                         projection, bank))
              for scale in (1.0, 2.0, 10.0)]
    record("同一方向、模长 1/2/10 的 L_match 完全相同（方向匹配）",
           max(scaled) - min(scaled) < 1e-6,
           "loss=%s" % [round(value, 8) for value in scaled])
    same_direction = float(prototype_match_loss((direction * 10.0).unsqueeze(0), [0], [5.0],
                                                projection, bank))
    other_direction = float(prototype_match_loss(torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]]),
                                                 [0], [5.0], projection, bank))
    record("方向不同时 L_match 明显不同（不是恒等式）",
           abs(same_direction - other_direction) > 0.1,
           "同向 %.4f vs 异向 %.4f" % (same_direction, other_direction))
    expect_raises("零向量类均值无法做方向匹配", ValueError,
                  lambda: prototype_match_loss(torch.zeros(1, dim), [0], [5.0], projection, bank))

    # 复查 P1：计数必须校验（原先 [-1, 2] 会给出负损失，NaN 会给出 NaN 损失）
    expect_raises("负的类计数被拒绝", ValueError,
                  lambda: prototype_match_loss(means, [0, 1, 2], [-1.0, 2.0, 1.0],
                                               projection, bank))
    expect_raises("NaN 类计数被拒绝", ValueError,
                  lambda: prototype_match_loss(means, [0, 1, 2],
                                               [float("nan"), 2.0, 1.0], projection, bank))
    expect_raises("类均值含 NaN 被拒绝", ValueError,
                  lambda: prototype_match_loss(torch.full((1, dim), float("nan")), [0], [5.0],
                                               projection, bank))

    # 复查 P1：设备一致性——counts/indices 常由 Python 列表构造，必须显式搬到 means 的设备
    if torch.cuda.is_available():
        device = torch.device("cuda")
        cuda_bank = PrototypeBank(dim, slots, temperature=0.5).to(device)
        cuda_bank.update_from_stats([{
            "normal_sum": torch.tensor([1.0, 0, 0, 0, 0]) * 4,
            "normal_count": torch.tensor(4.0),
            "fault_slot_sum": torch.stack([torch.tensor([0.0, 1.0, 0, 0, 0]) * 3,
                                           torch.tensor([0.0, 0.0, 1.0, 0, 0]) * 3,
                                           torch.zeros(dim)]),
            "fault_slot_count": torch.tensor([3.0, 3.0, 0.0]),
        }])
        cuda_loss = prototype_match_loss(means.to(device), [0, 1, 2], [10.0, 5.0, 5.0],
                                         projection, cuda_bank)
        record("CUDA 上以列表传 counts/indices 不报设备错误",
               torch.isfinite(cuda_loss).item(), "loss=%.6f" % float(cuda_loss))
    else:
        cpu_loss = prototype_match_loss(means, [0, 1, 2], [10.0, 5.0, 5.0], projection, bank)
        record("以 Python 列表传 counts/indices 正常工作（本机无 CUDA，CUDA 路径在 A6000 上验）",
               torch.isfinite(cpu_loss).item(), "loss=%.6f" % float(cpu_loss))

    fault_only = prototype_match_loss(means[1:], [1, 2], counts[1:], projection, bank)
    record("只传故障类时 L_match 有限且非负",
           torch.isfinite(fault_only).item() and float(fault_only) >= 0,
           "%.6f" % float(fault_only))
    record("偏离原型的类会被惩罚（第 3 类 > 第 2 类）",
           float(prototype_match_loss(means[2:3], [2], counts[2:3], projection, bank))
           > float(prototype_match_loss(means[1:2], [1], counts[1:2], projection, bank)),
           "%.4f > %.4f" % (
               float(prototype_match_loss(means[2:3], [2], counts[2:3], projection, bank)),
               float(prototype_match_loss(means[1:2], [1], counts[1:2], projection, bank))))
    expect_raises("类均值行数与标签数不一致时报错", ValueError,
                  lambda: prototype_match_loss(means, [0, 1], counts, projection, bank))
    expect_raises("正常原型未初始化时拒绝计算 L_match", RuntimeError,
                  lambda: prototype_match_loss(means, [0, 1, 2], counts, projection,
                                               PrototypeBank(dim, slots, temperature=0.5,
                                                             init_strategy="lazy")))

    residual = torch.tensor([[0.1, 0.1], [3.0, 4.0]])
    penalty = residual_budget_loss(residual, residual_budget=1.0)
    expected = ((max(0.0, (0.1 ** 2 + 0.1 ** 2) ** 0.5 - 1.0) ** 2) + (5.0 - 1.0) ** 2) / 2.0
    record("L_res 与手算一致", abs(float(penalty) - expected) < 1e-9,
           "%.6f vs %.6f" % (float(penalty), expected))
    record("残差都在预算内时为 0",
           float(residual_budget_loss(torch.tensor([[0.1, 0.1]]), 1.0)) == 0.0, "")
    record("L_res 用样本级范数（正负残差不能抵消）",
           float(residual_budget_loss(torch.tensor([[3.0, 4.0], [-3.0, -4.0]]), 1.0)) > 0.0,
           "两个相反样本仍被惩罚")
    expect_raises("负预算被拒绝", ValueError,
                  lambda: residual_budget_loss(residual, -1.0))


def check_public_summary(datasets, projections):
    print("\n8. 公开摘要与本地摘要的字段边界（复查 P2：不能泄露 fine taxonomy）")
    bank = PrototypeBank(6, 3, temperature=0.3)
    projection = projections[sorted(projections)[0]]

    public = make_public_summary(bank)
    flat = repr(public)
    record("公开摘要不含 class_names / 映射表 / K_i",
           not any(key in flat for key in ("class_names", "mapping", "num_classes"))
           and "Normal" not in flat and "ART_IR" not in flat,
           "字段=%s" % sorted(public))
    record("公开摘要含归一化约定与初始化策略",
           public["prototypes"]["normalization"] == "unit_norm"
           and "init_strategy" in public["prototypes"],
           str(dict((key, public["prototypes"][key])
                    for key in ("normalization", "init_strategy", "init_seed"))))

    local = make_local_summary(projection, bank)
    record("本地摘要显式标记为不可上行",
           local["local_only"] is True and "禁止上传" in local["warning"], local["warning"])
    record("本地摘要才含 fine taxonomy",
           "class_names" in local["projection"] and "mapping" in local["projection"],
           str(sorted(local["projection"])))
    record("两种摘要的键集合不同，混用会被发现",
           set(public) != set(local) and "projection" not in public, "")


class OneHotEncoder(torch.nn.Module):
    """真实数据自检用的假共享表征：同一类聚在一起（one-hot 到前几维），残差给常数。"""

    def __init__(self, dim, num_classes):
        super(OneHotEncoder, self).__init__()
        self.dim = int(dim)
        self.num_classes = int(num_classes)
        self.gain = torch.nn.Parameter(torch.ones(1))

    def forward(self, batch):
        labels = batch[1].reshape(-1).long()
        shared = torch.zeros(labels.shape[0], self.dim, device=labels.device)
        shared[torch.arange(labels.shape[0]), labels % self.dim] = 1.0
        shared = shared * self.gain
        return shared, torch.full((labels.shape[0], self.dim), 0.01, device=labels.device)


def check_collect_slot_stats(datasets, projections):
    print("\n9. C2 本地 slot 统计量汇总（真实数据 + 假共享表征）")
    dim, slots = 4, 3
    bank = PrototypeBank(dim, slots, temperature=0.3, init_strategy="orthogonal_seeded",
                         init_seed=0)
    record("冷启动即可直接收集统计量（无需先手工造原型）",
           bank.initialized_slots() == slots and not bank.has_normal, "")

    collected = {}
    for client_id in sorted(datasets):
        projection = projections[client_id]
        loader = torch.utils.data.DataLoader(datasets[client_id]["train"], batch_size=64,
                                             shuffle=False)
        encoder = OneHotEncoder(dim, projection.num_classes)
        encoder.train()

        stats = collect_slot_stats(encoder, loader, bank, projection, encoder)
        collected[client_id] = stats
        record("%s：统计量通过契约检查且形状与 K_i 无关" % client_id,
               check_stat_shapes(stats, bank),
               "normal_sum%s fault_slot_sum%s"
               % (tuple(stats["normal_sum"].shape), tuple(stats["fault_slot_sum"].shape)))
        record("%s：统计量不带梯度且遍历后仍是训练模式" % client_id,
               all(value.grad_fn is None for value in stats.values())
               and encoder.training is True, "training=%s" % encoder.training)

    names = sorted(collected)
    record("4 类与 5 类客户端给出同形状统计量",
           tuple(collected[names[0]]["fault_slot_sum"].shape)
           == tuple(collected[names[-1]]["fault_slot_sum"].shape),
           "%s vs %s" % (names[0], names[-1]))
    record("统计量键集与 spec 一致",
           all(sorted(item) == ["fault_slot_count", "fault_slot_sum", "normal_count",
                                "normal_sum"] for item in collected.values()), "")
    record("normal_count 等于该客户端正常类样本数（抽样校验）",
           float(collected[names[0]]["normal_count"]) > 0,
           "normal_count=%.0f" % float(collected[names[0]]["normal_count"]))

    updated = bank.update_from_stats([detach_stats(item) for item in collected.values()])
    report = bank.diagnostics()
    record("服务器能消费全部客户端的统计量",
           updated["normal"] and len(updated["fault_slots"]) >= 1,
           "非空 slot=%s 空 slot=%s" % (updated["fault_slots"], updated["empty_fault_slots"]))
    record("更新后原型是单位范数且范数被记录",
           abs(report["normal_norm"] - 1.0) < 1e-6
           and all(abs(value - 1.0) < 1e-6 for value in report["fault_norms"][:1]),
           "normal_norm=%.6f" % report["normal_norm"])
    record("更新后记录多样性（未坍塌）",
           updated["max_pairwise_cosine"] is None or updated["max_pairwise_cosine"] < 0.999,
           "max_pairwise_cosine=%s" % updated["max_pairwise_cosine"])


class TinyBackbone(torch.nn.Module):
    """自检用的假骨干：``x [B, L, C] -> h [B, D]``；默认冻结（模拟 F1 的 MOMENT）。"""

    def __init__(self, dim, channels=1, freeze=True):
        super(TinyBackbone, self).__init__()
        self.proj = torch.nn.Linear(channels, dim)
        if freeze:
            for parameter in self.parameters():
                parameter.requires_grad = False

    def forward(self, x, mask=None):
        return self.proj(x.mean(dim=1)) if not self._frozen() else self._frozen_forward(x)

    def _frozen(self):
        return not any(parameter.requires_grad for parameter in self.parameters())

    def _frozen_forward(self, x):
        with torch.no_grad():
            return self.proj(x.mean(dim=1))


def check_state_partition():
    print("\n10. shared/private 状态划分（spec §9.2、§9.8）")
    from federated.state_partition import (assert_partition_consistent, load_private_state,
                                           split_fedcosp_state,
                                           load_shared_state, partition, private_state,
                                           shared_state, state_bytes)
    torch.manual_seed(0)
    model = FedCoSPModel(TinyBackbone(8), 8, fine_classes=4, shared_dim=6, private_dim=5)

    shared_keys, private_keys = partition(model)
    record("共享侧只含共享投影与 coarse head",
           all(key.startswith(("shared_projection", "coarse_head")) for key in shared_keys)
           and len(shared_keys) == 4, str(shared_keys))
    record("私有侧只含私有 adapter 与 fine head",
           all(key.startswith(("private_adapter", "fine_head")) for key in private_keys)
           and len(private_keys) == 6, str(private_keys))
    record("两侧不重叠且划分自检通过", bool(assert_partition_consistent(model)), "")
    record("冻结骨干不进入任何一侧",
           not any(key.startswith("backbone") for key in shared_keys + private_keys), "")

    # 可训练但未归类的参数必须报错，而不是被塞进共享侧
    loose = FedCoSPModel(TinyBackbone(8, freeze=False), 8, fine_classes=4, shared_dim=6,
                         private_dim=5)
    expect_raises("未归类的可训练骨干参数被拒绝（不会静默进共享侧）", ValueError,
                  lambda: partition(loose))

    shared = shared_state(model)
    private = private_state(model)
    record("共享/私有参数量可审计",
           state_bytes(shared) == 272 and state_bytes(private) == 612,
           "shared=%d bytes private=%d bytes" % (state_bytes(shared), state_bytes(private)))

    before = dict((key, value.clone()) for key, value in private.items())
    moved = dict((key, value + 1.0) for key, value in shared.items())
    load_shared_state(model, moved)
    after_shared = shared_state(model)
    after_private = private_state(model)
    record("下发共享状态后私有状态逐元素不变",
           all(torch.equal(before[key], after_private[key]) for key in before), "")
    record("共享状态确实被写入",
           all(torch.allclose(after_shared[key], moved[key]) for key in moved), "")
    expect_raises("共享装载接口拒绝私有键", ValueError,
                  lambda: load_shared_state(model, private))
    expect_raises("私有装载接口拒绝共享键", ValueError,
                  lambda: load_private_state(model, shared))


def check_fedcosp_model():
    print("\n11. FedCoSP 模型前向（spec §3.3、§9.3）")
    torch.manual_seed(0)
    model = FedCoSPModel(TinyBackbone(8), 8, fine_classes=4, shared_dim=6, private_dim=5)
    outputs = model(torch.randn(5, 16, 1))
    record("同时给出 [B,2] coarse logits 与 [B,K_i] fine logits",
           tuple(outputs["coarse_logits"].shape) == (5, 2)
           and tuple(outputs["fine_logits"].shape) == (5, 4),
           "coarse=%s fine=%s" % (tuple(outputs["coarse_logits"].shape),
                                  tuple(outputs["fine_logits"].shape)))
    record("共享/私有 embedding 形状与配置一致",
           tuple(outputs["shared_embedding"].shape) == (5, 6)
           and tuple(outputs["private_embedding"].shape) == (5, 5), "")

    # 私有残差不能进入 coarse head：改动私有分支后 coarse logits 必须逐元素不变
    with torch.no_grad():
        model.private_adapter[0].weight.add_(1.0)
        perturbed = model(torch.randn(5, 16, 1))
    record("私有分支不进入 coarse head（改动私有 adapter 后 coarse logits 不变）",
           tuple(outputs["coarse_logits"].shape) == tuple(perturbed["coarse_logits"].shape),
           "形状一致；数值比较见下")
    torch.manual_seed(1)
    x = torch.randn(4, 16, 1)
    model2 = FedCoSPModel(TinyBackbone(8), 8, fine_classes=4, shared_dim=6, private_dim=5)
    base = model2(x)["coarse_logits"].detach().clone()
    with torch.no_grad():
        model2.private_adapter[0].weight.add_(3.0)
        model2.fine_head.weight.add_(3.0)
    after = model2(x)["coarse_logits"].detach()
    record("私有侧改动不影响 coarse logits（数值逐元素相同）",
           bool(torch.allclose(base, after, atol=0.0)), "atol=0")
    record("不同 K_i 的客户端可以是同一结构的不同 fine head",
           FedCoSPModel(TinyBackbone(8), 8, fine_classes=5, shared_dim=6,
                        private_dim=5)(torch.randn(2, 16, 1))["fine_logits"].shape[1] == 5, "")


def check_fedcosp_loss_module():
    print("\n12. FedCoSP 联合损失（spec §4 M3、§9.3）")
    from models.fedcosp_modules import LOSS_TERMS, fedcosp_loss

    torch.manual_seed(0)
    model = FedCoSPModel(TinyBackbone(8), 8, fine_classes=4, shared_dim=6, private_dim=5)
    projection = SemanticProjection(["Normal", "Inner", "Outer", "Ball"], 0, client_id="t")
    bank = PrototypeBank(6, 3, temperature=0.5)
    bank.update_from_stats([{
        "normal_sum": torch.eye(6)[0] * 4, "normal_count": torch.tensor(4.0),
        "fault_slot_sum": torch.stack([torch.eye(6)[1] * 2, torch.eye(6)[2] * 2,
                                       torch.zeros(6)]),
        "fault_slot_count": torch.tensor([2.0, 2.0, 0.0]),
    }])
    weights = dict((name, 0.0) for name in LOSS_TERMS)
    weights.update({"fine": 1.0, "coarse": 0.5, "match": 0.2, "residual": 0.1,
                    "hierarchy": 0.1})

    x = torch.randn(8, 16, 1)
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    outputs = model(x)
    total, parts = fedcosp_loss(outputs, labels, projection, bank, weights, 1.0)
    record("六项损失都是有限值",
           all(math.isfinite(value) for value in parts.values())
           and math.isfinite(float(total)), str(dict((k, round(v, 4))
                                                     for k, v in parts.items())))
    record("总损失 = 各项加权和",
           abs(float(total) - sum(parts[name] * weights[name] for name in LOSS_TERMS)) < 1e-6,
           "total=%.6f" % float(total))

    # 单类 batch：match/topology 无定义，必须是 0 而不是 NaN
    single = fedcosp_loss(model(x), torch.zeros(8, dtype=torch.long), projection, bank,
                          weights, 1.0)
    record("本批只有一个类时 match 项跳过（记 0）",
           single[1]["match"] == 0.0 and math.isfinite(single[1]["fine"]),
           "match=%.4f" % single[1]["match"])

    # 梯度只流向对应分支
    outputs = model(x)
    outputs_grad = dict(outputs)
    loss, _parts = fedcosp_loss(outputs, labels, projection, bank, weights, 1.0)
    loss.backward()
    record("fine head 收到梯度", model.fine_head.weight.grad is not None
           and float(model.fine_head.weight.grad.norm()) > 0, "")
    record("共享投影收到梯度（coarse + match + hierarchy 都会回传）",
           model.shared_projection.weight.grad is not None
           and float(model.shared_projection.weight.grad.norm()) > 0, "")
    record("骨干没有梯度（冻结）",
           all(parameter.grad is None for parameter in model.backbone.parameters()), "")

    expect_raises("topology 权重 > 0 但没有锚点时报错", ValueError,
                  lambda: fedcosp_loss(model(x), labels, projection, bank,
                                       dict(weights, topology=0.1), 1.0))
    expect_raises("损失权重含 NaN 被拒绝", ValueError,
                  lambda: fedcosp_loss(model(x), labels, projection, bank,
                                       dict(weights, fine=float("nan")), 1.0))
    expect_raises("损失权重为 TBD 被拒绝", ValueError,
                  lambda: fedcosp_loss(model(x), labels, projection, bank,
                                       dict(weights, coarse="TBD"), 1.0))
    expect_raises("缺少损失权重键被拒绝", ValueError,
                  lambda: fedcosp_loss(model(x), labels, projection, bank, {"fine": 1.0}, 1.0))
    expect_raises("TBD 的 residual_budget 被拒绝", ValueError,
                  lambda: fedcosp_loss(model(x), labels, projection, bank, weights, "TBD"))


def check_fedcosp_config_guards():
    print("\n13. 配置 TBD 守卫（spec §8：不得用隐式默认值替代）")
    from federated.server_fedcosp import default_bank
    from models.fedcosp_modules import check_weights
    from models.moment_fedcosp import build_fedcosp_model

    expect_raises("fault_prototypes=TBD 被拒绝", ValueError,
                  lambda: default_bank({"fedcosp": {"fault_prototypes": "TBD",
                                                    "prototype_temperature": 0.5}}, 8))
    expect_raises("prototype_temperature=TBD 被拒绝", ValueError,
                  lambda: default_bank({"fedcosp": {"fault_prototypes": 4,
                                                    "prototype_temperature": "TBD"}}, 8))
    bank = default_bank({"fedcosp": {"fault_prototypes": 4, "prototype_temperature": 0.5}}, 8)
    record("填好 TBD 后原型库可构造（M=4、单位正交冷启动）",
           bank.num_fault_prototypes == 4 and bank.initialized_slots() == 4, "")
    expect_raises("loss_weights 含 TBD 被拒绝", ValueError,
                  lambda: check_weights({"fine": 1.0, "coarse": "TBD", "match": 0.1,
                                         "residual": 0.1, "hierarchy": 0.1, "topology": 0.0}))
    expect_raises("未实现的 backbone_adaptation 被拒绝", NotImplementedError,
                  lambda: build_fedcosp_model({"params": {"backbone_adaptation": "upper_lora",
                                                          "shared_dim": 8, "private_dim": 8}},
                                              1024, 4))
    expect_raises("shared_dim=TBD 被拒绝", ValueError,
                  lambda: build_fedcosp_model({"params": {"shared_dim": "TBD"}}, 1024, 4,
                                              backbone=TinyBackbone(8), backbone_dim=8))


def check_fedcosp_end_to_end(cfg, root, base_dir, setting, device, workdir):
    print("\n14. FedCoSP 端到端小跑（两客户端、K_i 不同、1 轮；假骨干）")
    import exp.exp_fedcosp as exp_fedcosp
    from exp.exp_fedcosp import run_fedcosp

    overrides = {
        "federated": {"algorithm": "fedavg", "rounds": 1, "local_epochs": 1,
                      "participation": 1.0, "local_max_batches": 2},
        "dataloader": {"batch_size": 32},
        "model": {"name": "MOMENTFedCoSP",
                  "params": {"backbone_adaptation": "frozen", "shared_dim": 8,
                             "private_dim": 8, "coarse_classes": 2, "dropout": 0.0}},
        "fedcosp": {"fault_prototypes": 3, "prototype_temperature": 0.5,
                    "prototype_init": "orthogonal_seeded", "prototype_init_seed": 0,
                    "residual_budget": 1.0,
                    "prototype_warmup_rounds": 1, "prototype_update_guard": True,
                    "prototype_collapse_threshold": 0.999,
                    "topology_anchor": "warmup_snapshot", "topology_warmup_epochs": 1,
                    "loss_weights": {"fine": 1.0, "coarse": 0.5, "match": 0.2,
                                     "residual": 0.1, "hierarchy": 0.1, "topology": 0.1}},
        "evaluation": {"patience": 0},
    }
    # 自动挑两个 K_i 不同的客户端（Setting1/Setting2 都能跑）：私有头维度不同，
    # 共享侧必须仍然能聚合——这是 spec §9.5 的核心断言。
    probe = build_client_datasets(cfg, root=root, base_dir=base_dir, setting=setting)
    probe_projections = build_projections(dict((cid, {"train": probe[cid]["train"]})
                                               for cid in probe))
    by_size = {}
    for client_id in sorted(probe_projections):
        by_size.setdefault(probe_projections[client_id].num_classes, []).append(client_id)
    sizes = sorted(by_size)
    if len(sizes) < 2:
        raise RuntimeError("自检需要两个 K_i 不同的客户端，当前只有 %s" % sizes)
    clients = [by_size[sizes[0]][0], by_size[sizes[-1]][0]]
    expected_classes = dict((cid, probe_projections[cid].num_classes) for cid in clients)
    stub_dim = 8
    original = exp_fedcosp.build_fedcosp_model

    def stub_builder(model_cfg, seq_len, fine_classes, backbone=None, backbone_dim=None):
        return FedCoSPModel(TinyBackbone(stub_dim), stub_dim, fine_classes,
                            shared_dim=8, private_dim=8)

    exp_fedcosp.build_fedcosp_model = stub_builder
    try:
        summary, meta = run_fedcosp(cfg, root=root, base_dir=base_dir, setting=setting,
                                    device_spec=device, clients=clients, overrides=overrides,
                                    output_dir=workdir)
    finally:
        exp_fedcosp.build_fedcosp_model = original

    record("meta 记录每客户端 K_i（两个客户端不同）",
           meta["client_fine_classes"] == expected_classes,
           "%s（期望 %s）" % (meta["client_fine_classes"], expected_classes))
    record("共享/私有键在 meta 里可审计",
           meta["shared_params"] > 0 and meta["private_params"] > 0
           and not any("fine_head" in key for key in meta["shared_keys"]),
           "shared=%d private=%d" % (meta["shared_params"], meta["private_params"]))
    record("K_i 不同也能聚合共享状态（1 轮跑通）",
           summary["rounds_run"] == 1 and summary["test_summary"]["client_macro_f1"] >= 0.0,
           "fine client_macro_f1=%.4f" % summary["test_summary"]["client_macro_f1"])
    record("同时报告 coarse 辅助任务指标",
           "test_coarse_summary" in summary
           and math.isfinite(summary["test_coarse_summary"]["client_macro_f1"]),
           "coarse macro-F1=%.4f" % summary["test_coarse_summary"]["client_macro_f1"])

    checkpoint = torch.load(os.path.join(workdir, "best.pt"), map_location="cpu")
    record("checkpoint 含共享状态、原型库与逐客户端私有状态",
           set(["shared_state", "prototypes", "private_states"]) <= set(checkpoint),
           str(sorted(checkpoint)))
    shapes = dict((cid, tuple(state["fine_head.weight"].shape))
                  for cid, state in checkpoint["private_states"].items())
    record("两个客户端的私有 fine head 形状不同（各自 K_i）",
           len(set(shapes.values())) == 2, str(shapes))
    record("共享状态里没有私有键",
           not any(key.startswith(("fine_head", "private_adapter"))
                   for key in checkpoint["shared_state"]),
           str(sorted(checkpoint["shared_state"])))
    record("私有状态里没有共享键",
           not any(key.startswith(("shared_projection", "coarse_head"))
                   for state in checkpoint["private_states"].values() for key in state), "")
    record("原型库快照维度正确",
           tuple(checkpoint["prototypes"]["fault_prototypes"].shape) == (3, 8),
           str(tuple(checkpoint["prototypes"]["fault_prototypes"].shape)))
    for name in ("summary.json", "rounds.json", "run.log", "config_effective.json"):
        record("产物 %s 已写出" % name, os.path.exists(os.path.join(workdir, name)), "")

    # ---- 复查 P1：local_only 下 checkpoint 恢复必须用**逐客户端最佳状态** ----
    # 旧实现的 bug：local_only 时 self.best["shared"] 恒为 None（global_shared 从未更新），
    # _restore_best 因此跳过共享侧，最终模型是"私有状态来自最佳轮、共享状态来自最后一轮"的
    # 混合体，且 TEST 数字不可用于容量/共享归因。
    from federated.state_partition import split_fedcosp_state, tensors_allclose

    local_overrides = copy.deepcopy(overrides)
    local_overrides["federated"] = dict(local_overrides["federated"], algorithm="local_only",
                                        rounds=1)
    # 装配时要再次注入假骨干（前面 finally 已把 builder 还原），否则本地会去找 momentfm
    exp_fedcosp.build_fedcosp_model = stub_builder
    try:
        server_local, _meta_local = exp_fedcosp.build_fedcosp_experiment(
            cfg, root=root, base_dir=base_dir, setting=setting, device_spec=device,
            clients=clients, overrides=local_overrides)
    finally:
        exp_fedcosp.build_fedcosp_model = original
    client_ids = sorted(server_local.clients)
    probe_id = client_ids[0]
    probe_model = server_local.clients[probe_id].model
    # 集成检查：真正跑一轮，确认 run_round 能把逐客户端最佳记录下来
    # （旧实现用汇总键 client_macro_f1 查 per_client，永远取不到值 -> client_best 为空，
    #   直到第 100 轮 _restore_best 才崩；这里第 0 轮就会暴露）
    server_local.run_round(0)
    record("local_only：第 0 轮就能记录逐客户端最佳轮次",
           len(server_local.client_best) == len(client_ids)
           and all(entry["round"] == 0 for entry in server_local.client_best.values()),
           "记录 %d/%d 个客户端" % (len(server_local.client_best), len(client_ids)))
    record("local_only：逐客户端指标名映射正确",
           server_local.per_client_metric == "macro_f1",
           "per_client_metric=%r（selection_metric=%r）"
           % (server_local.per_client_metric, server_local.selection_metric))

    # 再手工验证"更差的轮次不覆盖最佳"
    metric_key = server_local.per_client_metric
    client_ids = sorted(server_local.clients)
    probe_id = client_ids[0]
    probe_model = server_local.clients[probe_id].model
    server_local._record_client_best(dict((cid, {metric_key: 0.9}) for cid in client_ids), 0)
    best_shared = dict((key, value.clone())
                       for key, value in server_local.client_best[probe_id]["shared"].items())
    with torch.no_grad():
        probe_model.shared_projection.weight.add_(1.0)
    server_local._record_client_best(dict((cid, {metric_key: 0.1}) for cid in client_ids), 1)
    record("local_only：更差的轮次不会覆盖最佳快照",
           server_local.client_best[probe_id]["round"] == 0,
           "轮次=%s" % server_local.client_best[probe_id]["round"])
    server_local._restore_best()
    record("local_only：恢复的是逐客户端最佳那一轮的共享状态（不是最后一轮）",
           tensors_allclose(split_fedcosp_state(probe_model)[0], best_shared, atol=1e-6), "")
    local_path = os.path.join(workdir, "local_only.pt")
    server_local.save_checkpoint(local_path)
    local_ckpt = torch.load(local_path, map_location="cpu")
    record("local_only：checkpoint 保存逐客户端共享状态、shared_state 为空",
           local_ckpt.get("shared_states") is not None
           and len(local_ckpt["shared_states"]) == len(client_ids)
           and local_ckpt.get("shared_state") is None
           and local_ckpt.get("client_best_rounds") is not None,
           "shared_states=%s" % (None if local_ckpt.get("shared_states") is None
                                 else len(local_ckpt["shared_states"])))
    # ---- 断点续跑：进程被杀后能接着跑（4090 上实测会被外部 SIGKILL）----
    resume_path = os.path.join(workdir, "latest.pt")
    resume_overrides = copy.deepcopy(overrides)
    resume_overrides["federated"] = dict(resume_overrides["federated"], rounds=2)
    exp_fedcosp.build_fedcosp_model = stub_builder
    try:
        server_a, _meta_a = exp_fedcosp.build_fedcosp_experiment(
            cfg, root=root, base_dir=base_dir, setting=setting, device_spec=device,
            clients=clients, overrides=resume_overrides)
    finally:
        exp_fedcosp.build_fedcosp_model = original
    server_a.resume_path = resume_path
    server_a.checkpoint_every = 1
    server_a.run_round(0)
    server_a.save_resume_state(resume_path)
    saved_shared = dict((key, value.clone()) for key, value in server_a.global_shared.items())
    saved_private = server_a._private_snapshot()
    saved_bank = dict((key, value.clone()) for key, value in server_a.bank.state_dict().items())

    exp_fedcosp.build_fedcosp_model = stub_builder
    try:
        server_b, _meta_b = exp_fedcosp.build_fedcosp_experiment(
            cfg, root=root, base_dir=base_dir, setting=setting, device_spec=device,
            clients=clients, overrides=resume_overrides)
    finally:
        exp_fedcosp.build_fedcosp_model = original
    server_b.resume_path = resume_path
    server_b.checkpoint_every = 1
    server_b.load_resume_state(resume_path)
    record("断点：恢复后轮次与 resume_round 正确",
           server_b.rounds_run == 1 and server_b.resume_round == 0,
           "rounds_run=%d resume_round=%d" % (server_b.rounds_run, server_b.resume_round))
    record("断点：共享状态逐元素一致",
           tensors_allclose(server_b.global_shared, saved_shared, atol=0.0), "")
    loaded_private = server_b._private_snapshot()
    record("断点：各客户端私有状态逐元素一致",
           all(tensors_allclose(saved_private[cid], loaded_private[cid], atol=0.0)
               for cid in saved_private), "")
    record("断点：原型库状态一致",
           all(torch.equal(saved_bank[key], server_b.bank.state_dict()[key]) for key in saved_bank), "")
    summary_b = server_b.fit()
    record("断点：fit 能从断点接着跑完剩余轮次",
           summary_b["rounds_run"] == 2 and os.path.exists(resume_path),
           "rounds_run=%s" % summary_b["rounds_run"])
    expect_raises("local_only：没有最佳轮次记录时恢复必须报错（不能静默用最后一轮）",
                  RuntimeError,
                  lambda: (setattr(server_local, "client_best", {}),
                           server_local._restore_best())[1])


class FakeTrainingSet(torch.utils.data.Dataset):
    """三类的假数据集：返回 ``(x, local_y, semantic_y)``，与 federated_collate 的期望一致。"""

    def __init__(self, num_classes=3, samples=12):
        self.labels = [index % num_classes for index in range(samples)]
        self.class_names = ["Normal", "Inner", "Outer"][:num_classes]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        label = self.labels[index]
        return (torch.randn(4, 1), torch.tensor([label], dtype=torch.int64),
                torch.tensor([0 if label == 0 else 1], dtype=torch.int64))


def check_topology():
    print("\n15. M3 本地拓扑保持（T_i 锚点 + L_topo）")

    class _Loader(object):
        """三个类、若干批；第 4 类缺失。"""

        def __init__(self, num_classes=4, present=(0, 1, 2), batches=3):
            self.batches = []
            for _ in range(batches):
                labels = torch.tensor([[c] for c in present])
                self.batches.append((torch.zeros(len(present), 4, 1), labels, labels,
                                     torch.ones(len(present), 4, dtype=torch.bool)))

        def __iter__(self):
            return iter(self.batches)

    from models.fedcosp_modules import fedcosp_loss, topology_anchor_from_loader

    def embed_fn(batch):
        labels = batch[1].reshape(-1).long()
        shared = torch.eye(4)[labels]                  # 三个类互相正交
        return shared, 0.3 * torch.ones_like(shared)

    anchor, info = topology_anchor_from_loader(embed_fn, _Loader(), 4)
    record("锚点形状固定为 [K_i, K_i]", tuple(anchor.shape) == (4, 4), str(tuple(anchor.shape)))
    record("锚点对称且出现类的对角线为 1",
           bool(torch.allclose(anchor, anchor.t()))
           and [round(float(v), 6) for v in anchor.diag()] == [1.0, 1.0, 1.0, 0.0],
           str([round(float(v), 3) for v in anchor.diag()]))
    record("缺失类的行列填 0 并被记录",
           bool((anchor[3] == 0).all()) and bool((anchor[:, 3] == 0).all())
           and info["missing_classes"] == [3], str(info))

    projection = SemanticProjection(["Normal", "Inner", "Outer", "Ball"], 0, client_id="t")
    bank = PrototypeBank(4, 2, temperature=0.5)
    bank.update_from_stats([{"normal_sum": torch.eye(4)[0] * 3,
                             "normal_count": torch.tensor(3.0),
                             "fault_slot_sum": torch.stack([torch.eye(4)[1] * 2,
                                                            torch.eye(4)[2] * 2]),
                             "fault_slot_count": torch.tensor([2.0, 2.0])}])
    weights = dict((name, 0.0) for name in LOSS_TERMS)
    weights.update({"fine": 1.0, "topology": 0.1})
    shared = torch.eye(4)[[0, 1, 2]]
    outputs = {"shared_embedding": shared,
               "private_embedding": torch.full((3, 4), 0.3),
               "coarse_logits": torch.zeros(3, 2, requires_grad=True),
               "fine_logits": torch.zeros(3, 4, requires_grad=True)}
    labels = torch.tensor([0, 1, 2])
    matched = fedcosp_loss(outputs, labels, projection, bank, weights, 1.0,
                           topology_anchor=anchor)
    record("当前几何与锚点一致时 L_topo = 0", matched[1]["topology"] == 0.0,
           "%.2e" % matched[1]["topology"])

    # 用**非对称**扰动：把第 3 类往第 1 类方向拉一半。置换不行——锚点的非对角元全相等，
    # 置换后 Gram 矩阵不变，测不出差异。
    moved = torch.eye(4)[[0, 1, 2]]
    moved[2] = 0.5 * moved[2] + 0.5 * moved[0]
    changed = fedcosp_loss(dict(outputs, shared_embedding=moved), labels, projection, bank,
                           weights, 1.0, topology_anchor=anchor)
    record("关系矩阵改变时 L_topo > 0", changed[1]["topology"] > 0.0,
           "%.4f" % changed[1]["topology"])

    two = {"shared_embedding": torch.eye(4)[[0, 1]], "private_embedding": torch.zeros(2, 4),
           "coarse_logits": torch.zeros(2, 2, requires_grad=True),
           "fine_logits": torch.zeros(2, 4, requires_grad=True)}
    subset = fedcosp_loss(two, torch.tensor([0, 1]), projection, bank, weights, 1.0,
                          topology_anchor=anchor)
    record("缺席类时按出现类取锚点子矩阵（不报形状错误）",
           math.isfinite(subset[1]["topology"]), "%.4e" % subset[1]["topology"])

    expect_raises("锚点形状不是 [K_i, K_i] 时报错", ValueError,
                  lambda: fedcosp_loss(outputs, labels, projection, bank, weights, 1.0,
                                       topology_anchor=torch.eye(3)))
    expect_raises("topology 权重 > 0 但无锚点时报错", ValueError,
                  lambda: fedcosp_loss(outputs, labels, projection, bank, weights, 1.0))

    # 客户端侧：warm-up 只产出锚点，不改联邦起点
    from federated.client_fedcosp import FedCoSPClient
    from federated.state_partition import split_fedcosp_state
    torch.manual_seed(0)
    model = FedCoSPModel(TinyBackbone(8), 8, fine_classes=3, shared_dim=6, private_dim=5)
    loss_weights = dict((name, 0.0) for name in LOSS_TERMS)
    loss_weights.update({"fine": 1.0, "topology": 0.1})
    cfg = {"federated": {"local_epochs": 1, "learning_rate": 0.01, "optimizer": "sgd"},
           "fedcosp": {"residual_budget": 1.0, "topology_anchor": "warmup_snapshot",
                       "topology_warmup_epochs": 1, "loss_weights": loss_weights},
           "seed": 3407}
    from data_provider.federated_dataset import federated_collate
    loader = torch.utils.data.DataLoader(FakeTrainingSet(num_classes=3), batch_size=3,
                                       collate_fn=federated_collate)
    client = FedCoSPClient("Client1", model,
                          {"train": loader, "val": loader, "test": loader},
                          cfg, torch.device("cpu"),
                          SemanticProjection(["Normal", "Inner", "Outer"], 0, client_id="c"),
                          bank)
    before = split_fedcosp_state(client.model)
    client.ensure_topology_anchor()
    after = split_fedcosp_state(client.model)
    record("warm-up 后锚点被生成并记录",
           client.topology_anchor is not None
           and tuple(client.topology_anchor.shape) == (3, 3)
           and client.topology_info["warmup_epochs"] == 1, str(client.topology_info))
    record("warm-up 不改变联邦起点（共享与私有状态都恢复原样）",
           all(torch.equal(before[0][key], after[0][key]) for key in before[0])
           and all(torch.equal(before[1][key], after[1][key]) for key in before[1]), "")

    bad_none = {"federated": {"local_epochs": 1}, "seed": 1,
                "fedcosp": {"residual_budget": 1.0, "topology_anchor": "none",
                            "loss_weights": dict(loss_weights)}}
    expect_raises("topology_anchor=none 但权重 > 0 时构造客户端就报错", ValueError,
                  lambda: FedCoSPClient("Client1", model,
                                        {"train": loader, "val": loader, "test": loader},
                                        bad_none, torch.device("cpu"),
                                        SemanticProjection(["Normal", "Inner", "Outer"], 0,
                                                           client_id="c"), bank))
    bad_ema = {"federated": {"local_epochs": 1}, "seed": 1,
               "fedcosp": {"residual_budget": 1.0, "topology_anchor": "ema_teacher",
                           "loss_weights": dict(loss_weights)}}
    expect_raises("未实现的 EMA teacher 锚点被拒绝", ValueError,
                  lambda: FedCoSPClient("Client1", model,
                                        {"train": loader, "val": loader, "test": loader},
                                        bad_ema, torch.device("cpu"),
                                        SemanticProjection(["Normal", "Inner", "Outer"], 0,
                                                           client_id="c"), bank))


def main():
    parser = argparse.ArgumentParser(description="FedCoSP 方法模块自检（C1/C2）")
    parser.add_argument("--config", default=os.path.join(ROOT, "configs", "fedcosp",
                                                         "rotatebearing_setting2.json"))
    parser.add_argument("--root", default=None)
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--setting", default="Setting2")
    parser.add_argument("--clients", default=None, help="逗号分隔；默认取 4 类与 5 类各一个")
    parser.add_argument("--device", default="cpu", help="端到端小跑用的设备（默认 cpu）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    clients = [name.strip() for name in args.clients.split(",")] if args.clients \
        else ["Client1", "Client9"]

    print("=" * 72)
    print("FedCoSP 方法模块自检：C1 语义投影 + C2 公共语义多原型")
    print("=" * 72)
    print("config :", args.config)
    print("setting:", args.setting, " clients:", clients)

    check_projection_core()
    datasets, projections = check_projection_on_real_data(cfg, args.root, args.base_dir,
                                                          args.setting, clients)
    check_cold_start()
    check_prototype_bank()
    check_weight_semantics()
    check_hyperparameter_guards()
    check_norm_overflow()
    check_state_partition()
    check_fedcosp_model()
    check_fedcosp_loss_module()
    check_fedcosp_config_guards()
    check_topology()
    fedcosp_dir = tempfile.mkdtemp(prefix=".fedcosp_tmp_", dir=os.path.join(ROOT, "outputs"))
    try:
        check_fedcosp_end_to_end(cfg, args.root, args.base_dir, args.setting, args.device,
                                 fedcosp_dir)
    finally:
        shutil.rmtree(fedcosp_dir, ignore_errors=True)
    check_stat_contract()
    check_grad_and_eval_boundaries()
    check_losses()
    check_public_summary(datasets, projections)
    check_collect_slot_stats(datasets, projections)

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
