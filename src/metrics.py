from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

from src.config import CLASS_NAMES


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return float(numerator / denominator)


def _mean_or_none(values: list[float | None], require_complete: bool = True) -> float | None:
    valid_values = [value for value in values if value is not None]
    if not valid_values:
        return None
    if require_complete and len(valid_values) != len(values):
        return None
    return float(np.mean(valid_values))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> dict[str, Any]:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = np.argmax(y_prob, axis=1)

    labels = list(range(len(class_names)))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    total = float(matrix.sum())
    accuracy = _safe_ratio(float(np.trace(matrix)), total)

    per_class: dict[str, dict[str, float | None]] = {}
    for class_index, class_name in enumerate(class_names):
        true_positive = float(matrix[class_index, class_index])
        false_negative = float(matrix[class_index, :].sum() - true_positive)
        false_positive = float(matrix[:, class_index].sum() - true_positive)
        true_negative = float(total - true_positive - false_negative - false_positive)
        support = int((y_true == class_index).sum())
        predicted_support = int((y_pred == class_index).sum())

        one_vs_rest = (y_true == class_index).astype(int)
        if len(np.unique(one_vs_rest)) < 2:
            auc = None
        else:
            auc = float(roc_auc_score(one_vs_rest, y_prob[:, class_index]))

        sensitivity = _safe_ratio(true_positive, true_positive + false_negative)
        specificity = _safe_ratio(true_negative, true_negative + false_positive)
        ppv = _safe_ratio(true_positive, true_positive + false_positive)
        npv = _safe_ratio(true_negative, true_negative + false_negative)
        f1 = _safe_ratio(2 * true_positive, (2 * true_positive) + false_positive + false_negative)

        per_class[class_name] = {
            "sensitivity": sensitivity,
            "specificity": specificity,
            "ppv": ppv,
            "npv": npv,
            "f1": f1,
            "auc": auc,
            "support": support,
            "predicted_support": predicted_support,
        }

    present_classes = [name for name in class_names if per_class[name]["support"] > 0]
    missing_classes = [name for name in class_names if per_class[name]["support"] == 0]
    observed_classes = present_classes or list(class_names)

    coverage = {
        "present_classes": len(present_classes),
        "total_classes": len(class_names),
        "all_classes_present": len(missing_classes) == 0,
        "missing_classes": missing_classes,
    }

    macro_avg = {
        "accuracy": accuracy,
        "sensitivity": _mean_or_none([per_class[name]["sensitivity"] for name in class_names], require_complete=True),
        "specificity": _mean_or_none([per_class[name]["specificity"] for name in class_names], require_complete=True),
        "ppv": _mean_or_none([per_class[name]["ppv"] for name in class_names], require_complete=True),
        "npv": _mean_or_none([per_class[name]["npv"] for name in class_names], require_complete=True),
        "f1": _mean_or_none([per_class[name]["f1"] for name in class_names], require_complete=True),
        "auc": _mean_or_none([per_class[name]["auc"] for name in class_names], require_complete=True),
    }

    observed_macro_avg = {
        "accuracy": accuracy,
        "sensitivity": _mean_or_none(
            [per_class[name]["sensitivity"] for name in observed_classes], require_complete=False
        ),
        "specificity": _mean_or_none(
            [per_class[name]["specificity"] for name in observed_classes], require_complete=False
        ),
        "ppv": _mean_or_none([per_class[name]["ppv"] for name in observed_classes], require_complete=False),
        "npv": _mean_or_none([per_class[name]["npv"] for name in observed_classes], require_complete=False),
        "f1": _mean_or_none([per_class[name]["f1"] for name in observed_classes], require_complete=False),
        "auc": _mean_or_none([per_class[name]["auc"] for name in observed_classes], require_complete=False),
    }

    return {
        "accuracy": accuracy,
        "coverage": coverage,
        "macro_avg": macro_avg,
        "observed_macro_avg": observed_macro_avg,
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }


def format_metrics_report(metrics: dict[str, Any]) -> str:
    coverage = metrics["coverage"]
    macro_avg = metrics["macro_avg"]
    observed_macro_avg = metrics["observed_macro_avg"]

    def fmt(value: float | None) -> str:
        if value is None:
            return "NA"
        return f"{value:.4f}"

    lines = [
        "Coverage",
        f"  Classes present in ground truth: {coverage['present_classes']}/{coverage['total_classes']}",
        f"  All classes present: {'yes' if coverage['all_classes_present'] else 'no'}",
    ]
    if coverage["missing_classes"]:
        lines.append(f"  Missing classes: {', '.join(coverage['missing_classes'])}")

    lines.extend(
        [
            "",
            "Overall",
            f"  Accuracy: {fmt(metrics['accuracy'])}",
            f"  Macro Sensitivity (strict): {fmt(macro_avg['sensitivity'])}",
            f"  Macro Specificity (strict): {fmt(macro_avg['specificity'])}",
            f"  Macro PPV (strict): {fmt(macro_avg['ppv'])}",
            f"  Macro NPV (strict): {fmt(macro_avg['npv'])}",
            f"  Macro F1 (strict): {fmt(macro_avg['f1'])}",
            f"  Macro AUC (strict): {fmt(macro_avg['auc'])}",
            f"  Macro Sensitivity (observed classes): {fmt(observed_macro_avg['sensitivity'])}",
            f"  Macro Specificity (observed classes): {fmt(observed_macro_avg['specificity'])}",
            f"  Macro PPV (observed classes): {fmt(observed_macro_avg['ppv'])}",
            f"  Macro NPV (observed classes): {fmt(observed_macro_avg['npv'])}",
            f"  Macro F1 (observed classes): {fmt(observed_macro_avg['f1'])}",
            f"  Macro AUC (observed classes): {fmt(observed_macro_avg['auc'])}",
            "",
            "Per class",
        ]
    )

    for class_name, class_metrics in metrics["per_class"].items():
        lines.extend(
            [
                f"  {class_name}",
                f"    Support: {class_metrics['support']}",
                f"    Predicted Support: {class_metrics['predicted_support']}",
                f"    Sensitivity: {fmt(class_metrics['sensitivity'])}",
                f"    Specificity: {fmt(class_metrics['specificity'])}",
                f"    PPV: {fmt(class_metrics['ppv'])}",
                f"    NPV: {fmt(class_metrics['npv'])}",
                f"    F1: {fmt(class_metrics['f1'])}",
                f"    AUC: {fmt(class_metrics['auc'])}",
            ]
        )

    lines.append("")
    lines.append("Confusion matrix")
    for row in metrics["confusion_matrix"]:
        lines.append(f"  {row}")
    return "\n".join(lines)
