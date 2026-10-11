"""客户端级与汇总指标。

共享任务是 ``normal = 0`` / ``fault = 1`` 的二分类：

* 客户端级指标：accuracy、macro-F1、balanced accuracy、fault F1、ROC-AUC，以及支持数；
* 汇总指标：**客户端宏平均**（每个客户端等权，而不是按样本数加权）、最差客户端、
  跨客户端标准差；样本级加权值只作为参考。

单类出现时（例如某个 split 只有 fault）ROC-AUC 无定义，返回 ``nan`` 而不是抛异常，
避免把数据本身的退化误报成代码错误。
"""

import math

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

METRIC_KEYS = ("accuracy", "macro_f1", "balanced_accuracy", "fault_f1",
               "fault_precision", "fault_recall", "roc_auc")

# 汇总键名：client_macro_f1 / worst_client_f1 / client_std_f1 ...
# 配置里的 evaluation.selection_metric 用的就是这套名字（默认 client_macro_f1）。
SUMMARY_SUFFIX = {
    "accuracy": "accuracy",
    "macro_f1": "f1",
    "balanced_accuracy": "balanced_accuracy",
    "fault_f1": "fault_f1",
    "fault_precision": "fault_precision",
    "fault_recall": "fault_recall",
    "roc_auc": "roc_auc",
}

# 汇总键 -> 客户端级键的反查，用于“按同一个指标做每客户端选择”
# （例如 selection_metric = client_macro_f1 对应每客户端的 macro_f1）。
PER_CLIENT_KEYS = dict(("client_macro_%s" % suffix, key)
                       for key, suffix in SUMMARY_SUFFIX.items())


def per_client_key(summary_key, default="macro_f1"):
    """把 ``client_macro_xxx`` 形式的汇总键映射回客户端级指标名。"""
    return PER_CLIENT_KEYS.get(summary_key, default)


def binary_metrics(labels, probabilities, threshold=0.5):
    """由标签与 ``fault`` 概率计算二分类指标。"""
    labels = np.asarray(labels).astype(int).ravel()
    probabilities = np.asarray(probabilities, dtype=float).ravel()
    if labels.shape != probabilities.shape:
        raise ValueError("标签与概率长度不一致：%d vs %d" % (labels.shape[0], probabilities.shape[0]))
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "samples": int(labels.shape[0]),
        "normal_support": int((labels == 0).sum()),
        "fault_support": int((labels == 1).sum()),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "fault_f1": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
        "fault_precision": float(precision_score(labels, predictions, pos_label=1, zero_division=0)),
        "fault_recall": float(recall_score(labels, predictions, pos_label=1, zero_division=0)),
    }
    if len(np.unique(labels)) < 2:
        metrics["roc_auc"] = float("nan")
    else:
        metrics["roc_auc"] = float(roc_auc_score(labels, probabilities))
    return metrics


def aggregate_client_metrics(per_client):
    """把 ``{client_id: metrics}`` 汇总成客户端宏平均、最差客户端与标准差。"""
    if not per_client:
        raise ValueError("没有可汇总的客户端指标")

    summary = {"num_clients": len(per_client)}
    for key in METRIC_KEYS:
        suffix = SUMMARY_SUFFIX[key]
        # 有效值集合只算一次：宏平均、标准差、最差客户端必须基于同一批客户端，
        # 否则 NaN/缺失的客户端会以不可预期的方式参与 min()（NaN 比较恒为假）。
        valid = [(client_id, entry[key]) for client_id, entry in per_client.items()
                 if key in entry and not math.isnan(entry[key])]
        if valid:
            numbers = [value for _client_id, value in valid]
            summary["client_macro_%s" % suffix] = float(sum(numbers) / len(numbers))
            summary["client_std_%s" % suffix] = float(np.std(numbers))
            worst_id, worst_value = min(valid, key=lambda item: item[1])
            summary["worst_client_%s" % suffix] = float(worst_value)
            summary["worst_client_id_%s" % suffix] = worst_id
        else:
            summary["client_macro_%s" % suffix] = float("nan")
            summary["client_std_%s" % suffix] = float("nan")
            summary["worst_client_%s" % suffix] = float("nan")
            summary["worst_client_id_%s" % suffix] = None

    total_samples = sum(entry["samples"] for entry in per_client.values())
    total_normal = sum(entry["normal_support"] for entry in per_client.values())
    total_fault = sum(entry["fault_support"] for entry in per_client.values())
    summary["samples"] = int(total_samples)
    summary["normal_support"] = int(total_normal)
    summary["fault_support"] = int(total_fault)
    return summary
