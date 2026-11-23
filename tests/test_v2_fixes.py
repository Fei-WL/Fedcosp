"""v2 原型库的三个修复回归（2026-11-23 代码审查后补）。

对应审查意见：
1. 置空的槽位永远无法恢复  -> 现在空 slot 每轮都作为候选重新填充；
2. 多槽位置后重复合（多个 slot 重置到同一个目标）-> 现在候选从"尚未被占用"的目标里选；
3. 服务器覆盖熵项没有梯度（`_entropy` 返回 float，`lam_cover` 失效）-> 现在用张量熵。

运行：``python tests/test_v2_fixes.py``（CPU，秒级）
"""

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from v2.proto_module import PrototypeBank, unit  # noqa: E402


def _bank(dim=4, slots=4, seed=0):
    return PrototypeBank(dim, slots, assignment_temp=0.1, seed=seed)


def test_empty_slot_recovers():
    bank = _bank()
    with torch.no_grad():
        bank.slots[0].copy_(torch.tensor([1.0, 0, 0, 0]))
        bank.slots[1].copy_(torch.tensor([0.0, 1, 0, 0]))
        bank.slots[2].copy_(torch.tensor([0.0, 0, 1, 0]))
        bank.slots[3].zero_()
        bank.slot_filled[3] = False
        bank.slot_last_usage.copy_(torch.tensor([10.0, 10, 10, 0]))
    targets = torch.tensor([[1.0, 0, 0, 0], [0.0, 1, 0, 0],
                            [0.0, 0, 1, 0], [0.0, 0, 0, 1]])
    reset, emptied = bank.deduplicate_slots_(targets, torch.tensor([10.0, 10, 10, 10]))
    assert int(bank.slot_filled.sum()) == 4, "空 slot 没有被重新填充"
    assert 3 in reset and not emptied


def test_duplicate_pair_not_reassigned_twice():
    bank = _bank()
    with torch.no_grad():
        bank.slots[0].copy_(torch.tensor([1.0, 0, 0, 0]))
        bank.slots[1].copy_(torch.tensor([1.0, 0, 0, 0]))
        bank.slots[2].copy_(torch.tensor([0.0, 0, 1, 0]))
        bank.slots[3].copy_(torch.tensor([0.0, 0, 0, 1]))
        bank.slot_last_usage.copy_(torch.tensor([10.0, 1, 10, 10]))
    targets = torch.tensor([[1.0, 0, 0, 0], [0.0, 1, 0, 0],
                            [0.0, 0, 1, 0], [0.0, 0, 0, 1]])
    bank.deduplicate_slots_(targets, torch.tensor([10.0, 10, 10, 10]))
    cosine = unit(bank.slots) @ unit(bank.slots).t()
    off_diagonal = cosine[~torch.eye(4, dtype=torch.bool)].max().item()
    assert off_diagonal < 0.99, "两个 slot 被重置到同一个目标（max_cos=%.3f）" % off_diagonal


def test_all_duplicate_keeps_one_slot():
    bank = _bank()
    with torch.no_grad():
        bank.slots.copy_(torch.tensor([[1.0, 0, 0, 0]] * 4))
        bank.slot_last_usage.copy_(torch.tensor([10.0, 1, 1, 1]))
    targets = torch.tensor([[1.0, 0, 0, 0]] * 4)
    bank.deduplicate_slots_(targets, torch.tensor([10.0, 10, 10, 10]))
    assert int(bank.slot_filled.sum()) >= 1, "所有 slot 被置空"


def test_coverage_term_has_gradient():
    """lam_cover 必须能影响更新：cover=0 与 cover 很大时，slot 应不同。"""
    bank = _bank(dim=4, slots=3, seed=1)
    targets = torch.tensor([[1.0, 0, 0, 0], [0.0, 1, 0, 0], [0.0, 0, 1, 0]])
    weights = torch.tensor([10.0, 10, 10])
    bank_a = _bank(dim=4, slots=3, seed=2)
    bank_b = _bank(dim=4, slots=3, seed=2)
    bank_a.learn_(targets, weights, steps=3, lr=0.1, lam_cover=0.0)
    bank_b.learn_(targets, weights, steps=3, lr=0.1, lam_cover=5.0)
    assert not torch.allclose(bank_a.slots, bank_b.slots, atol=1e-6), \
        "覆盖项没有影响更新（说明覆盖项仍是常数、没有梯度）"


if __name__ == "__main__":
    for name, func in sorted(globals().items()):
        if name.startswith("test_") and callable(func):
            func()
            print("PASS", name)
    print("ALL PASSED")
