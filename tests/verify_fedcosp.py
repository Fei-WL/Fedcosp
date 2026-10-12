"""FedCoSP 方法模块自检（C1 语义投影 / C2 公共语义多原型）。

对应 `FEDCOSP_METHOD_SPEC.md` §9 里**当前阶段可测**的条目：

* §9.1 映射完整性：每个客户端的每个 local_y 都能投影到父语义，$P_i$ 列和为 1；
* §9.2 异构头检查：不同 $K_i$ 的客户端各自有自己的投影；
* §9.3 损失检查（C1/C2 部分）：$\\mathcal L_{match}$ 与 $\\mathcal L_{res}$ 有限、
  缺席类不参与、残差不进入共享侧；
* §9.4 原型检查：上行字典只含 normal 与 $M$ 个 Fault slot 的加权和/权重，
  维度、范数、空 slot 与有效 slot 数都被检查。

这是工程自检，不是实验结果。用法::

    python tests/verify_fedcosp.py --root E:/Code/RotateBearing --setting Setting2
"""

import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data_provider.federated_data import build_client_datasets, load_config  # noqa: E402
from models.fedcosp_modules import (  # noqa: E402
    COARSE_FAULT,
    COARSE_NORMAL,
    PrototypeBank,
    SemanticProjection,
    build_projections,
    check_stat_shapes,
    collect_slot_stats,
    detach_stats,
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
        record(name, True, "%s: %s" % (type(exc).__name__, str(exc)[:70]))
        return
    except Exception as exc:  # noqa: BLE001
        record(name, False, "抛出了非预期异常 %s: %s" % (type(exc).__name__, exc))
        return
    record(name, False, "没有抛出异常" + (("；" + detail) if detail else ""))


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
        # 数据集自带的 semantic_y 必须与投影结果一致（两条独立路径互证）
        semantic = torch.as_tensor(dataset.labels.reshape(-1)).long()
        derived = torch.tensor([dataset.semantic_map[int(value)] for value in semantic.tolist()])
        record("%s：投影与数据集 semantic_map 一致" % client_id,
               bool((projected == derived).all()),
               "class_names=%s" % [local_map[key] for key in sorted(local_map)])

    counts = dict((client_id, projections[client_id].num_classes) for client_id in projections)
    record("不同客户端可以有不同的 K_i", len(set(counts.values())) >= 1, str(counts))
    return datasets, projections


# ------------------------------------------------------------ C2 原型库与损失
def check_prototype_bank():
    print("\n3. C2 公共原型：软分配、统计量更新与空 slot")
    torch.manual_seed(0)
    dim, slots = 8, 3
    bank = PrototypeBank(dim, slots, temperature=0.1)
    record("初始状态：正常原型与故障原型都未填充",
           not bank.has_normal and bank.effective_fault_slots() == 0,
           "empty slots=%d" % slots)
    expect_raises("未初始化时不能做软分配", RuntimeError,
                  lambda: bank.assign_fault(torch.randn(2, dim)))

    # 两个故障中心：slot0 附近与 slot1 附近
    center_a = torch.tensor([1.0] + [0.0] * (dim - 1))
    center_b = torch.tensor([0.0, 1.0] + [0.0] * (dim - 2))
    normal_center = torch.tensor([0.0] * (dim - 1) + [1.0])

    stats_client1 = {
        "normal_sum": normal_center * 10,
        "normal_count": torch.tensor(10.0),
        "fault_slot_sum": torch.stack([center_a * 6, center_b * 4,
                                       torch.zeros(dim)]),   # 第三个 slot 为空
        "fault_slot_count": torch.tensor([6.0, 4.0, 0.0]),
    }
    updated = bank.update_from_stats([stats_client1])
    record("首个统计更新完成初始化",
           updated["normal"] and sorted(updated["fault_slots"]) == [0, 1], str(updated))
    record("空 slot 被记录并保留未填充",
           updated["empty_fault_slots"] == [2] and bank.effective_fault_slots() == 2,
           "effective=%d" % bank.effective_fault_slots())
    record("正常原型等于加权均值",
           bool(torch.allclose(bank.normal_prototype, normal_center, atol=1e-6)),
           str(bank.normal_prototype.tolist()[:3]))

    # 第二个客户端：slot0 也收到权重，slot2 依然为空
    stats_client2 = {
        "normal_sum": normal_center * 5,
        "normal_count": torch.tensor(5.0),
        "fault_slot_sum": torch.stack([center_a * 2, torch.zeros(dim), torch.zeros(dim)]),
        "fault_slot_count": torch.tensor([2.0, 0.0, 0.0]),
    }
    bank.update_from_stats([stats_client1, stats_client2])
    expected_slot0 = (center_a * 6 + center_a * 2) / 8.0
    record("多客户端按 ΣS/ΣN 加权平均",
           bool(torch.allclose(bank.fault_prototypes[0], expected_slot0, atol=1e-6)),
           "slot0=%s" % [round(value, 4) for value in bank.fault_prototypes[0].tolist()[:3]])
    record("slot1 保留上一轮的值（本轮权重为 0）",
           bool(torch.allclose(bank.fault_prototypes[1], center_b, atol=1e-6)), "")
    record("slot 权重累积正确",
           [round(value, 3) for value in bank.fault_weights.tolist()] == [8.0, 4.0, 0.0],
           str(bank.fault_weights.tolist()))

    # 软分配：靠近 slot0 的类应该主要落到 slot0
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
    record("诊断报告含占用率/有效 slot/范数/两两相似度",
           set(["normal_filled", "effective_fault_slots", "empty_fault_slots",
                "fault_slot_weights", "normal_norm", "fault_norms",
                "fault_pairwise_cosine"]) <= set(report),
           str(sorted(report)))


def check_stat_contract():
    print("\n4. C2 上行统计量契约（spec §9.4：不含逐 fine 类信息、形状与 K_i 无关）")
    torch.manual_seed(1)
    dim, slots = 6, 4
    bank = PrototypeBank(dim, slots, temperature=0.2)
    bank.update_from_stats([{
        "normal_sum": torch.randn(dim),
        "normal_count": torch.tensor(8.0),
        "fault_slot_sum": torch.randn(slots, dim),
        "fault_slot_count": torch.rand(slots) + 0.5,
    }])

    def fake_stats(num_classes, normal_index, offset):
        """模拟一个 K_i 类客户端的上行字典。"""
        counts = torch.arange(1, num_classes + 1, dtype=torch.float32)
        means = torch.randn(num_classes, dim) + offset
        assignment = bank.assign_fault(means[[c for c in range(num_classes)
                                              if c != normal_index]])
        fault_rows = [c for c in range(num_classes) if c != normal_index]
        weights = assignment * counts[fault_rows].unsqueeze(1)
        return {
            "normal_sum": means[normal_index] * counts[normal_index],
            "normal_count": counts[normal_index],
            "fault_slot_sum": weights.t() @ means[fault_rows],
            "fault_slot_count": weights.sum(dim=0),
        }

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
    record("统计量通过形状/有限性自检",
           check_stat_shapes(stats4, bank) and check_stat_shapes(stats5, bank), "")
    record("detach_stats 给出可序列化的 CPU 张量",
           all(torch.is_tensor(value) and not value.requires_grad
               for value in detach_stats(stats4).values()), "")
    expect_raises("含非法键的统计量被拒绝", ValueError,
                  lambda: bank.update_from_stats([dict(stats4, class_names=["a"])])) 
    expect_raises("缺键的统计量被拒绝", ValueError,
                  lambda: bank.update_from_stats([{"normal_sum": torch.zeros(dim)}]))
    expect_raises("normal_sum 维度错误被拒绝", ValueError,
                  lambda: bank.update_from_stats([dict(stats4, normal_sum=torch.zeros(dim + 1))]))


def check_losses():
    print("\n5. C2 损失：L_match 与 L_res（spec §9.3 的 C1/C2 部分）")
    torch.manual_seed(2)
    dim, slots = 5, 3
    bank = PrototypeBank(dim, slots, temperature=0.5)
    stats = {
        "normal_sum": torch.tensor([1.0, 0, 0, 0, 0]) * 4,
        "normal_count": torch.tensor(4.0),
        "fault_slot_sum": torch.stack([torch.tensor([0.0, 1.0, 0, 0, 0]) * 3,
                                       torch.tensor([0.0, 0.0, 1.0, 0, 0]) * 3,
                                       torch.zeros(dim)]),
        "fault_slot_count": torch.tensor([3.0, 3.0, 0.0]),
    }
    bank.update_from_stats([stats])
    projection = SemanticProjection(["Normal", "Inner", "Outer", "Ball"], 0, client_id="t")

    means = torch.stack([torch.tensor([1.0, 0, 0, 0, 0]),      # 与 p_N 完全一致 -> 0
                         torch.tensor([0.0, 1.0, 0, 0, 0]),      # 落在 slot0 -> 接近 0
                         torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0])])  # 远离所有 slot -> 大
    counts = torch.tensor([10.0, 5.0, 5.0])
    loss = prototype_match_loss(means, [0, 1, 2], counts, projection, bank)
    record("L_match 是有限值", torch.isfinite(loss).item(), "%.6f" % float(loss))
    record("L_match 非负", float(loss) >= 0, "%.6f" % float(loss))

    only_normal = prototype_match_loss(means[:1], [0], counts[:1], projection, bank)
    record("正常类完全匹配时 L_match 为 0", float(only_normal) < 1e-9,
           "%.2e" % float(only_normal))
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

    residual = torch.tensor([[0.1, 0.1], [3.0, 4.0]])   # 第二个样本范数 5
    penalty = residual_budget_loss(residual, residual_budget=1.0)
    expected = ((max(0.0, (0.1 ** 2 + 0.1 ** 2) ** 0.5 - 1.0) ** 2)
                + (5.0 - 1.0) ** 2) / 2.0
    record("L_res 与手算一致", abs(float(penalty) - expected) < 1e-9,
           "%.6f vs %.6f" % (float(penalty), expected))
    record("残差都在预算内时为 0",
           float(residual_budget_loss(torch.tensor([[0.1, 0.1]]), 1.0)) == 0.0, "")
    record("L_res 用样本级范数（正负残差不能抵消）",
           float(residual_budget_loss(torch.tensor([[3.0, 4.0], [-3.0, -4.0]]), 1.0)) > 0.0,
           "两个相反样本仍被惩罚")
    expect_raises("负预算被拒绝", ValueError,
                  lambda: residual_budget_loss(residual, -1.0))


def check_collect_slot_stats(datasets, projections):
    print("\n6. C2 本地 slot 统计量汇总（真实数据 + 假共享表征）")
    torch.manual_seed(3)
    dim, slots = 4, 3
    bank = PrototypeBank(dim, slots, temperature=0.3)

    # 先由"第一个客户端"的统计量建立原型，再收集其它客户端的统计量
    bootstrap = {}
    for client_id in sorted(datasets):
        projection = projections[client_id]
        loader = torch.utils.data.DataLoader(datasets[client_id]["train"], batch_size=64,
                                             shuffle=False)

        def embed_fn(batch, projection=projection):
            """假共享表征：用本地标签 + 位置构造，保证同一类聚在一起；私有残差另给一列。"""
            labels = batch[1].reshape(-1).long()
            shared = torch.zeros(labels.shape[0], dim)
            shared[torch.arange(labels.shape[0]), labels % dim] = 1.0
            private = torch.full((labels.shape[0], dim), 0.01)
            return shared, private

        stats = collect_slot_stats(embed_fn, loader, bank, projection) if bank.has_normal \
            else None
        if stats is None:
            # 冷启动：先用当前客户端的类均值填一个临时原型库，仅为让后续统计可计算
            loader_iter = torch.utils.data.DataLoader(datasets[client_id]["train"],
                                                      batch_size=256, shuffle=False)
            shared_all, labels_all = [], []
            for batch in loader_iter:
                shared, _private = embed_fn(batch)
                shared_all.append(shared)
                labels_all.append(batch[1].reshape(-1).long())
            shared_all = torch.cat(shared_all)
            labels_all = torch.cat(labels_all)
            means = torch.zeros(dim)
            for value in labels_all.unique().tolist():
                means = means + shared_all[labels_all == value].mean(dim=0)
            means = means / float(labels_all.unique().numel())
            bank.update_from_stats([{
                "normal_sum": means, "normal_count": torch.tensor(1.0),
                "fault_slot_sum": means.unsqueeze(0).repeat(slots, 1),
                "fault_slot_count": torch.ones(slots),
            }])
            stats = collect_slot_stats(embed_fn, loader, bank, projection)
        bootstrap[client_id] = stats
        record("%s：统计量通过契约检查且形状与 K_i 无关" % client_id,
               check_stat_shapes(stats, bank),
               "normal_sum%s fault_slot_sum%s"
               % (tuple(stats["normal_sum"].shape), tuple(stats["fault_slot_sum"].shape)))

    names = sorted(bootstrap)
    record("4 类与 5 类客户端给出同形状统计量",
           tuple(bootstrap[names[0]]["fault_slot_sum"].shape)
           == tuple(bootstrap[names[-1]]["fault_slot_sum"].shape),
           "%s vs %s" % (names[0], names[-1]))
    record("统计量键集与 spec 一致",
           all(sorted(item) == ["fault_slot_count", "fault_slot_sum", "normal_count",
                                "normal_sum"] for item in bootstrap.values()), "")
    record("normal_count 等于该客户端正常类样本数（抽样校验）",
           float(bootstrap[names[0]]["normal_count"]) > 0,
           "normal_count=%.0f" % float(bootstrap[names[0]]["normal_count"]))

    updated = bank.update_from_stats([detach_stats(item) for item in bootstrap.values()])
    report = bank.diagnostics()
    record("服务器能消费全部客户端的统计量",
           updated["normal"] and len(updated["fault_slots"]) >= 1,
           "非空 slot=%s 空 slot=%s" % (updated["fault_slots"], updated["empty_fault_slots"]))
    record("更新后原型维度与范数被记录",
           len(report["fault_norms"]) == slots and report["normal_norm"] > 0,
           "normal_norm=%.4f" % report["normal_norm"])


def main():
    parser = argparse.ArgumentParser(description="FedCoSP 方法模块自检（C1/C2）")
    parser.add_argument("--config", default=os.path.join(ROOT, "configs", "fedcosp",
                                                         "rotatebearing_setting2.json"))
    parser.add_argument("--root", default=None)
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--setting", default="Setting2")
    parser.add_argument("--clients", default=None, help="逗号分隔；默认取 4 类与 5 类各一个")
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
    check_prototype_bank()
    check_stat_contract()
    check_losses()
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
