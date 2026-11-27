"""M1 motif 模块的单元测试（合成数据，不依赖数据集）。"""

import sys
import os

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from v2.motif_module import (PersistentMotifBank, composition_similarity, motify_loss,
                             ot_cost, sinkhorn_with_dustbin, slot_stats_from_composition,
                             two_level_decompose, unit_rows)


def synthetic_data(dim=16, num_faults=6, seed=0):
    """构造已知结构的均值：common 方向 + 3 个 motif 的非负组合。"""
    torch.manual_seed(seed)
    normal = unit_rows(torch.randn(1, dim))[0]
    d = unit_rows(torch.randn(1, dim))[0]
    motifs = unit_rows(torch.randn(3, dim))
    # 让 motif 与 d 正交
    motifs = unit_rows(motifs - (motifs @ d).unsqueeze(1) * d)
    means, gammas, comps, ids, counts = [normal], [], [], [0], [100.0]
    compositions = []
    for c in range(1, num_faults + 1):
        a = torch.zeros(3)
        a[(c - 1) % 3] = 0.7
        a[c % 3] += 0.3
        gamma = 0.5 + 0.2 * (c % 3)
        means.append(normal + gamma * d + a @ motifs)
        gammas.append(gamma)
        compositions.append(a)
        ids.append(c)
        counts.append(100.0)
    return torch.stack(means), torch.stack(compositions), torch.tensor(gammas), ids, torch.tensor(counts)


def main():
    means, true_comps, true_gammas, ids, counts = synthetic_data()
    decomp = two_level_decompose(means, ids, counts, normal_index=0)
    assert decomp is not None
    print("recovered d norm=%.4f" % decomp["d"].norm())
    print("gamma err=%.4f" % float((decomp["gamma"] - true_gammas).abs().mean()))

    # 持久槽位：初始随机正交；用 OT 做组合
    bank = PersistentMotifBank(dim=16, num_slots=4, seed=0)
    cost = ot_cost(decomp["residual"], bank.slots)
    comp = sinkhorn_with_dustbin(cost, col_ratio=0.8, eps=0.05, iters=60)
    print("composition row sums (<=1):", [round(float(v), 3) for v in comp.sum(dim=1)])
    print("composition 非零槽位/行:", [int((row > 1e-3).sum()) for row in comp])
    assert float(comp.sum(dim=1).max()) <= 1.0 + 1e-3

    # 槽位统计 + 库更新
    stats = slot_stats_from_composition(decomp["residual"], comp, decomp["fault_counts"])
    print("slot mass:", [round(float(v), 2) for v in stats["mass"]])
    upd = bank.update([stats])
    print("bank update:", upd)
    print("bank diagnostics:", bank.diagnostics(stats["mass"], stats["mass"], stats["kappa"]))

    # 损失可反传（composition 视为常数，梯度经 residual）
    residual = decomp["residual"].clone().requires_grad_(True)
    fake = dict(decomp)
    fake["residual"] = residual
    loss, parts = motify_loss(fake, bank, comp)
    loss.backward()
    print("loss parts:", parts, "residual grad norm=%.4f" % float(residual.grad.norm()))

    # 组内组合一致性
    comps = {"A": comp, "B": comp * 0.9 + 0.05}
    sim = composition_similarity(comps, {"A": decomp["fault_ids"], "B": decomp["fault_ids"]})
    print("composition similarity sample:", list(sim.items())[:3])
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
