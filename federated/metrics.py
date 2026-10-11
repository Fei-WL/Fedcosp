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


def mean_metric(per_client, key):
    """跨客户端等权平均；忽略 ``nan``，全部无定义时返回 ``nan``。"""
    values = [entry[key] for entry in per_client.values()
              if key in entry and not math.isnan(entry[key])]
    if not values:
        return float("nan")
    return float(sum(values) / len(values))


def aggregate_client_metrics(per_client):
    """把 ``{client_id: metrics}`` 汇总成客户端宏平均、最差客户端与标准差。"""
    if not per_client:
        raise ValueError("没有可汇总的客户端指标")

    summary = {"num_clients": len(per_client)}
    for key in METRIC_KEYS:
        suffix = SUMMARY_SUFFIX[key]
        values = [entry[key] for entry in per_client.values()
                  if key in entry and not math.isnan(entry[key])]
        summary["client_macro_%s" % suffix] = (float(sum(values) / len(values)) if values
                                               else float("nan"))
        summary["client_std_%s" % suffix] = (float(np.std(values)) if values else float("nan"))
        if values:
            worst = min(per_client.items(),
                        key=lambda item: item[1].get(key, float("inf")))
            summary["worst_client_%s" % suffix] = worst[1][key]
            summary["worst_client_id_%s" % suffix] = worst[0]
        else:
            summary["worst_client_%s" % suffix] = float("nan")
            summary["worst_client_id_%s" % suffix] = None

    total_samples = sum(entry["samples"] for entry in per_client.values())
    total_normal = sum(entry["normal_support"] for entry in per_client.values())
    total_fault = sum(entry["fault_support"] for entry in per_client.values())
    summary["samples"] = int(total_samples)
    summary["normal_support"] = int(total_normal)
    summary["fault_support"] = int(total_fault)
    return summary
