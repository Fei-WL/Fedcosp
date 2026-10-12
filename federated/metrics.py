"""客户端级与汇总指标。

支持两种任务口径，两者的**选择/判停指标名完全一致**（``client_macro_f1`` 等），
所以早停、选优、汇总逻辑不需要分叉：

* ``binary_metrics``：共享语义任务 ``normal = 0`` / ``fault = 1``；
* ``multiclass_metrics``：每客户端**自己的** 4/5 类标签空间（私有诊断头）。

汇总指标都是**客户端宏平均**（每个客户端等权，而不是按样本数加权），另外给最差客户端
与跨客户端标准差；样本级加权值只作为参考。

退化情况（某个 split 缺类、只有一类）不抛异常：受影响的指标返回 ``nan``，汇总时
同一批有效客户端一起参与宏平均、标准差和最差客户端计算，避免 NaN 以不可预期的方式
进入 ``min()``。
"""

import math

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# 两种口径共有的客户端级指标；二分类额外给 fault_* 三件套，多分类额外给逐类 F1。
METRIC_KEYS = ("accuracy", "macro_f1", "balanced_accuracy", "fault_f1",
               "fault_precision", "fault_recall", "roc_auc")

# 汇总键名：client_macro_f1 / worst_client_f1 / client_std_f1 ...
# 配置里的 evaluation.selection_metric / stop_metric 用的就是这套名字（默认 client_macro_f1）。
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


def multiclass_metrics(labels, probabilities, class_names=None):
    """多分类指标（每客户端自己的类别空间）。

    ``probabilities`` 是 ``[N, C]`` 的 softmax 输出，``labels`` 是 ``[N]`` 的本地类别下标。
    macro-F1 / balanced accuracy 只在**实际出现的类**上平均（与
    ``check_semantic_map`` 只校验客户端出现的标签是同一套约定）；逐类 F1 与支持数一并返回，
    便于事后核对是哪一类拖低了宏平均。ROC-AUC 用 OvR 宏平均，缺类时返回 ``nan``。
    """
    labels = np.asarray(labels).astype(int).ravel()
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 2:
        raise ValueError("多分类概率应为 [N, C]，实际 %s" % (probabilities.shape,))
    if labels.shape[0] != probabilities.shape[0]:
        raise ValueError("标签与概率长度不一致：%d vs %d"
                         % (labels.shape[0], probabilities.shape[0]))
    num_classes = probabilities.shape[1]
    if class_names is None:
        class_names = ["class%d" % index for index in range(num_classes)]
    if len(class_names) < num_classes:
        raise ValueError("class_names 只有 %d 个，少于概率列数 %d" % (len(class_names), num_classes))

    # OvR AUC 要求每行是一个概率分布（和=1）；softmax 的 float32 结果可能差到 1e-7，
    # 归一化一次避免撞上 sklearn 的容差检查。
    row_sums = probabilities.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    probabilities = probabilities / row_sums

    predictions = probabilities.argmax(axis=1)
    present = sorted(set(labels.tolist()) | set(predictions.tolist()))

    metrics = {
        "samples": int(labels.shape[0]),
        "num_classes": int(num_classes),
        "classes_evaluated": [class_names[index] for index in present],
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "class_support": dict((class_names[index], int((labels == index).sum()))
                              for index in range(num_classes)),
        "per_class_f1": dict((class_names[index],
                              float(f1_score(labels, predictions, labels=[index],
                                             average="macro", zero_division=0)))
                             for index in range(num_classes)),
        "confusion_matrix": confusion_matrix(labels, predictions,
                                             labels=list(range(num_classes))).tolist(),
    }

    # 最差类（只在出现的类里挑），以及“是否只预测了一个类”的退化标记
    present_f1 = [(class_names[index], metrics["per_class_f1"][class_names[index]])
                  for index in present]
    worst_name, worst_value = min(present_f1, key=lambda item: item[1])
    metrics["worst_class_name_f1"] = worst_name
    metrics["worst_class_f1"] = float(worst_value)
    metrics["predicted_classes"] = sorted(set(predictions.tolist()))

    try:
        metrics["roc_auc"] = float(roc_auc_score(labels, probabilities, multi_class="ovr",
                                                 average="macro",
                                                 labels=list(range(num_classes))))
    except ValueError:  # 缺类时 OvR AUC 无定义
        metrics["roc_auc"] = float("nan")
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

    summary["samples"] = int(sum(entry["samples"] for entry in per_client.values()))
    # 支持数：二分类给 normal/fault，多分类给逐类合计；只有全部客户端都有该键时才汇总，
    # 混用两种口径时留 None 而不是悄悄给出一个只覆盖部分客户端的数字。
    for key in ("normal_support", "fault_support", "class_support"):
        if all(key in entry for entry in per_client.values()):
            if key == "class_support":
                merged = {}
                for entry in per_client.values():
                    for name, count in entry[key].items():
                        merged[name] = merged.get(name, 0) + int(count)
                summary[key] = merged
            else:
                summary[key] = int(sum(entry[key] for entry in per_client.values()))
        else:
            summary[key] = None
    return summary
