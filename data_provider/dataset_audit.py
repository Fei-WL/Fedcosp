"""RotateBearing 联邦数据的只读审计入口。

检查内容：客户端目录完整性、``desc.json`` 元信息、三个 split 的形状/dtype/长度对齐、
有限值、标签集合与语义映射、样本数与 ``DATASET_AUDIT_ROTATEBEARING.md`` 已记录数字的对比。
审计只以只读方式打开 ``.npy``，不写回数据目录。

用法::

    python data_provider/dataset_audit.py --config configs/fedcosp/rotatebearing_setting2.json
    python data_provider/dataset_audit.py --root /home/fwl/Project/dataset/RotateBearing \\
        --base-dir 00Base --setting Setting1
    python data_provider/dataset_audit.py --config ... --json outputs/audit_setting2.json
"""

import sys

if __package__ in (None, ""):  # 允许 python data_provider/dataset_audit.py 直接运行
    import os as _os

    sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402

from data_provider.federated_data import (  # noqa: E402
    list_clients,
    load_config,
    resolve_setting_dir,
)
from data_provider.federated_dataset import (  # noqa: E402
    SPLITS,
    load_client_desc,
    local_label_map,
    semantic_label_map,
)

# DATASET_AUDIT_ROTATEBEARING.md 已记录的数字，用于回归比对。
EXPECTED_SETTINGS = {
    "Setting1": {"clients": 5, "samples": {"train": 58907, "val": 16662, "test": 8209}},
    "Setting2": {
        "clients": 14,
        "samples": {"train": 35760, "val": 10063, "test": 4881},
        "train_normal": 7402,
        "train_fault": 28358,
    },
}
SPLIT_KEYS = {"TRAIN": "train", "VAL": "val", "TEST": "test"}


def audit_client_split(client_dir, split, local_map, semantic_map, finite_check=True):
    """审计单个客户端的单个 split，返回记录与问题列表。"""
    record = {"split": split, "errors": [], "warnings": []}
    prefix = os.path.join(client_dir, split)
    paths = {"inputs": prefix + "_inputs.npy", "labels": prefix + "_labels.npy",
             "ids": prefix + "_ids.npy"}
    for key in ("inputs", "labels"):
        if not os.path.isfile(paths[key]):
            record["errors"].append("缺少 %s" % os.path.basename(paths[key]))
    if record["errors"]:
        return record

    inputs = np.load(paths["inputs"], mmap_mode="r")
    labels = np.load(paths["labels"])
    ids = np.load(paths["ids"]) if os.path.isfile(paths["ids"]) else None

    record["input_shape"] = list(inputs.shape)
    record["input_dtype"] = str(inputs.dtype)
    record["label_dtype"] = str(labels.dtype)
    record["samples"] = int(len(inputs))

    if inputs.ndim != 3:
        record["errors"].append("输入维度不是 3：%s" % (inputs.shape,))
        return record
    if len(labels) != len(inputs):
        record["errors"].append("样本数与标签数不一致：%d vs %d" % (len(inputs), len(labels)))
    if ids is not None:
        record["ids_dtype"] = str(ids.dtype)
        record["ids_unique"] = int(len(np.unique(ids)))
        if len(ids) != len(inputs):
            record["errors"].append("样本数与 ids 数不一致：%d vs %d" % (len(inputs), len(ids)))
    else:
        record["warnings"].append("没有 %s，来源追踪信息缺失" % os.path.basename(paths["ids"]))

    if not np.issubdtype(labels.dtype, np.integer):
        record["errors"].append("标签不是整数类型：%s" % labels.dtype)
    if not np.issubdtype(inputs.dtype, np.floating):
        record["errors"].append("输入不是浮点类型：%s" % inputs.dtype)

    if finite_check and np.issubdtype(inputs.dtype, np.floating):
        finite = bool(np.isfinite(np.asarray(inputs)).all())
        record["finite"] = finite
        if not finite:
            record["errors"].append("输入包含 NaN/Inf")

    values, counts = np.unique(labels, return_counts=True)
    local_counts = dict((int(v), int(c)) for v, c in zip(values, counts))
    record["local_counts"] = dict((str(k), v) for k, v in sorted(local_counts.items()))
    record["local_label_names"] = dict(
        (str(k), local_map.get(k, "<未映射>")) for k in sorted(local_counts))

    unknown = [int(v) for v in values if int(v) not in local_map]
    if unknown:
        record["errors"].append("出现本地映射外的标签：%s" % unknown)

    normal = int(local_counts.get(0, 0))
    record["normal"] = normal
    record["fault"] = int(len(labels) - normal)
    record["fault_rate"] = round(record["fault"] / float(len(labels)), 4) if len(labels) else 0.0

    unknown_semantic = [int(v) for v in values if semantic_map.get(int(v)) is None]
    if unknown_semantic:
        record["errors"].append("语义映射未覆盖全部标签：%s" % unknown_semantic)
    record["semantic_labels"] = sorted(set(
        int(semantic_map[int(v)]) for v in values if semantic_map.get(int(v)) is not None))
    return record


def audit_setting(data_root, setting, clients=None, finite_check=True):
    """只读审计 ``<data_root>/<setting>``，返回可 JSON 序列化的结果字典。"""
    setting_dir = os.path.join(data_root, setting)
    if not os.path.isdir(setting_dir):
        raise FileNotFoundError("找不到 Setting 目录: %s" % setting_dir)

    names = list(clients) if clients else list_clients(setting_dir)
    result = {
        "setting": setting,
        "setting_dir": setting_dir,
        "client_count": len(names),
        "clients": {},
        "totals": dict((SPLIT_KEYS[s], {"samples": 0, "normal": 0, "fault": 0}) for s in SPLITS),
        "errors": [],
        "warnings": [],
        "checks": {},
    }

    for name in names:
        client_dir = os.path.join(setting_dir, name)
        desc = load_client_desc(client_dir)
        local_map = local_label_map(desc)
        semantic_map = semantic_label_map(local_map, 0)

        entry = {
            "name": desc.get("name"),
            "source": desc.get("dataset"),
            "class_names": desc.get("class_names"),
            "seq_len": desc.get("seq_len"),
            "num_features": desc.get("num_features"),
            "split_mode": (desc.get("split") or {}).get("mode"),
            "normalization": desc.get("normalization"),
            "splits": {},
        }
        for split in SPLITS:
            record = audit_client_split(client_dir, split, local_map, semantic_map, finite_check)
            entry["splits"][SPLIT_KEYS[split]] = record
            for message in record["errors"]:
                result["errors"].append("%s/%s: %s" % (name, split, message))
            for message in record["warnings"]:
                result["warnings"].append("%s/%s: %s" % (name, split, message))
            if "samples" in record:
                totals = result["totals"][SPLIT_KEYS[split]]
                totals["samples"] += record["samples"]
                totals["normal"] += record["normal"]
                totals["fault"] += record["fault"]
                if entry["seq_len"] is not None and record.get("input_shape") \
                        and record["input_shape"][1] != entry["seq_len"]:
                    result["errors"].append("%s/%s: 序列长度与 desc.json 不一致" % (name, split))
        result["clients"][name] = entry

    _compare_expected(result)
    return result


def _compare_expected(result):
    """与 DATASET_AUDIT_ROTATEBEARING.md 的记录比对样本数。"""
    expected = EXPECTED_SETTINGS.get(result["setting"])
    if not expected:
        result["checks"]["documented_totals"] = "该 setting 未在审计文档中记录预期数字"
        return
    checks = {"clients": {"expected": expected["clients"], "actual": result["client_count"],
                          "ok": expected["clients"] == result["client_count"]}}
    for split, want in expected["samples"].items():
        got = result["totals"][split]["samples"]
        checks["%s_samples" % split] = {"expected": want, "actual": got, "ok": want == got}
    train = result["totals"]["train"]
    if "train_normal" in expected:
        checks["train_normal"] = {"expected": expected["train_normal"], "actual": train["normal"],
                                  "ok": expected["train_normal"] == train["normal"]}
    if "train_fault" in expected:
        checks["train_fault"] = {"expected": expected["train_fault"], "actual": train["fault"],
                                 "ok": expected["train_fault"] == train["fault"]}
    result["checks"]["documented_totals"] = checks


def print_report(result):
    print("Setting      : %s" % result["setting"])
    print("setting dir  : %s" % result["setting_dir"])
    print("clients      : %d" % result["client_count"])
    print("")
    header = "%-9s %-30s %8s %8s %8s %8s %8s %8s" % (
        "client", "name", "train", "val", "test", "normal", "fault", "fault%")
    print(header)
    print("-" * len(header))
    for name, entry in result["clients"].items():
        splits = entry["splits"]
        train = splits.get("train", {})
        print("%-9s %-30s %8s %8s %8s %8s %8s %8s" % (
            name, str(entry["name"])[:30],
            train.get("samples", "-"), splits.get("val", {}).get("samples", "-"),
            splits.get("test", {}).get("samples", "-"),
            train.get("normal", "-"), train.get("fault", "-"), train.get("fault_rate", "-")))
    print("")
    for split in ("train", "val", "test"):
        totals = result["totals"][split]
        print("%-12s samples=%6d normal=%6d fault=%6d" % (
            split, totals["samples"], totals["normal"], totals["fault"]))

    print("")
    checks = result["checks"].get("documented_totals")
    if isinstance(checks, dict):
        print("与 DATASET_AUDIT_ROTATEBEARING.md 比对：")
        for key, value in checks.items():
            print("  %-16s expected=%-7s actual=%-7s %s" % (
                key, value["expected"], value["actual"], "ok" if value["ok"] else "MISMATCH"))
    else:
        print("与 DATASET_AUDIT_ROTATEBEARING.md 比对：%s" % checks)

    print("")
    print("errors   : %d" % len(result["errors"]))
    for message in result["errors"]:
        print("  !! %s" % message)
    print("warnings : %d" % len(result["warnings"]))
    for message in result["warnings"][:10]:
        print("  ~  %s" % message)
    if len(result["warnings"]) > 10:
        print("  ~  ...（其余 %d 条见 --json 输出）" % (len(result["warnings"]) - 10))

    mismatch = isinstance(checks, dict) and not all(v["ok"] for v in checks.values())
    print("")
    print("VERDICT:", "FAIL" if (result["errors"] or mismatch) else "PASS")


def main():
    parser = argparse.ArgumentParser(description="RotateBearing 联邦数据只读审计")
    parser.add_argument("--config", default=None, help="联邦配置 JSON")
    parser.add_argument("--root", default=None, help="数据根目录（覆盖配置与环境变量）")
    parser.add_argument("--base-dir", default=None, help="数据根下的中间目录，默认 00Base")
    parser.add_argument("--setting", default=None, help="Setting1 / Setting2")
    parser.add_argument("--json", default=None, help="把审计结果写入该 JSON 文件")
    parser.add_argument("--no-finite-check", action="store_true", help="跳过有限值检查")
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else {}
    setting_dir = resolve_setting_dir(cfg, root=args.root, base_dir=args.base_dir,
                                      setting=args.setting)
    data_root = os.path.dirname(setting_dir)
    setting = os.path.basename(setting_dir)

    result = audit_setting(data_root, setting, finite_check=not args.no_finite_check)
    print_report(result)

    if args.json:
        directory = os.path.dirname(os.path.abspath(args.json))
        if directory and not os.path.isdir(directory):
            os.makedirs(directory)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
        print("\n审计结果已写入 %s" % args.json)

    mismatch = result["errors"]
    checks = result["checks"].get("documented_totals")
    if isinstance(checks, dict) and not all(v["ok"] for v in checks.values()):
        mismatch = True
    return 1 if mismatch else 0


if __name__ == "__main__":
    sys.exit(main())
