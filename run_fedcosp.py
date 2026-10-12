#!/usr/bin/env python
"""FedCoSP 训练入口：python run_fedcosp.py --config configs/fedcosp/... [覆盖参数]

入口本身只做参数解析，装配与训练都在 ``exp/exp_fedcosp.py``。
"""

import sys

from exp.exp_fedcosp import main

if __name__ == "__main__":
    sys.exit(main())
