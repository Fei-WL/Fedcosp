"""v2：FedCoSP 的重写沙盒（与现有 v1 流程并存，互不影响）。

* ``backbones.py``：小而可复现的主体模型（WDCNN 风格 1D CNN）；
* ``proto_module.py``：原型提取模块（两级中心化读出 + 客户端对比对齐 + 服务器可学习字典）；
* ``probe_proto_mechanism.py``：合成数据上的机理探针（不是实验结果）。

设计依据与迁移步骤见 `docs/FEDCOSP_V2_PLAN_20261123.md`。
"""

__all__ = ["backbones", "proto_module"]
