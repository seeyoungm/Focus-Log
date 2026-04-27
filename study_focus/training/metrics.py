from __future__ import annotations

import torch


def blank_index_for_class_names(class_names: list[str]) -> int | None:
    if len(class_names) != 2 or "blank" not in class_names:
        return None
    return class_names.index("blank")


def predict_from_probabilities(
    probabilities: torch.Tensor,
    class_names: list[str],
    blank_threshold: float | None = None,
) -> torch.Tensor:
    blank_index = blank_index_for_class_names(class_names)
    if blank_index is None or blank_threshold is None:
        return probabilities.argmax(dim=1)

    focused_index = 1 - blank_index
    predictions = torch.full(
        (probabilities.size(0),),
        focused_index,
        dtype=torch.long,
        device=probabilities.device,
    )
    predictions[probabilities[:, blank_index] >= blank_threshold] = blank_index
    return predictions


def update_confusion_matrix(
    confusion: torch.Tensor,
    targets: torch.Tensor,
    predictions: torch.Tensor,
) -> None:
    for target, prediction in zip(targets.tolist(), predictions.tolist(), strict=True):
        confusion[target, prediction] += 1


def summarize_metrics(
    total_loss: float,
    total_samples: int,
    confusion: torch.Tensor,
    class_names: list[str],
) -> dict[str, float | list[float]]:
    epsilon = 1e-8
    correct = confusion.diag().sum().item()
    accuracy = correct / max(total_samples, 1)
    precision = confusion.diag() / (confusion.sum(dim=0).float() + epsilon)
    recall = confusion.diag() / (confusion.sum(dim=1).float() + epsilon)
    f1 = (2 * precision * recall) / (precision + recall + epsilon)
    macro_f1 = f1.mean().item()
    balanced_accuracy = recall.mean().item()
    accuracy_macro_f1 = (2.0 * accuracy * macro_f1) / (accuracy + macro_f1 + epsilon)
    accuracy_macro_f1_balanced = 3.0 / (
        (1.0 / max(accuracy, epsilon))
        + (1.0 / max(macro_f1, epsilon))
        + (1.0 / max(balanced_accuracy, epsilon))
    )

    metrics: dict[str, float | list[float]] = {
        "loss": total_loss / max(total_samples, 1),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_accuracy,
        "accuracy_macro_f1": accuracy_macro_f1,
        "accuracy_macro_f1_balanced": accuracy_macro_f1_balanced,
        "per_class_precision": [float(value) for value in precision.tolist()],
        "per_class_recall": [float(value) for value in recall.tolist()],
        "per_class_f1": [float(value) for value in f1.tolist()],
    }

    blank_index = blank_index_for_class_names(class_names)
    if blank_index is not None:
        focused_index = 1 - blank_index
        blank_f1 = float(f1[blank_index].item())
        macro_f1_blank_f1 = (2.0 * macro_f1 * blank_f1) / (macro_f1 + blank_f1 + epsilon)
        accuracy_macro_f1_blank_f1 = 3.0 / (
            (1.0 / max(accuracy, epsilon))
            + (1.0 / max(macro_f1, epsilon))
            + (1.0 / max(blank_f1, epsilon))
        )
        metrics.update(
            {
                "focused_precision": float(precision[focused_index].item()),
                "focused_recall": float(recall[focused_index].item()),
                "focused_f1": float(f1[focused_index].item()),
                "blank_precision": float(precision[blank_index].item()),
                "blank_recall": float(recall[blank_index].item()),
                "blank_f1": blank_f1,
                "macro_f1_blank_f1": macro_f1_blank_f1,
                "accuracy_macro_f1_blank_f1": accuracy_macro_f1_blank_f1,
            }
        )

    return metrics


def metric_value(metrics: dict[str, float | list[float]], metric_name: str) -> float:
    value = metrics.get(metric_name)
    if isinstance(value, list) or value is None:
        raise KeyError(f"Metric '{metric_name}' is not available.")
    return float(value)


def optimize_binary_threshold(
    blank_probabilities: list[float],
    targets: list[int],
    class_names: list[str],
    objective_metric: str,
    min_threshold: float = 0.05,
    max_threshold: float = 0.95,
) -> dict[str, object]:
    if not blank_probabilities or not targets:
        raise ValueError("Threshold optimization requires non-empty probabilities and targets.")

    lower_bound = max(0.0, min(min_threshold, max_threshold))
    upper_bound = min(1.0, max(min_threshold, max_threshold))
    lower_step = int(round(lower_bound * 100))
    upper_step = int(round(upper_bound * 100))
    candidate_thresholds = [round(step / 100, 2) for step in range(lower_step, upper_step + 1)]
    best_result: dict[str, object] | None = None

    for threshold in candidate_thresholds:
        confusion = confusion_from_binary_probs(blank_probabilities, targets, class_names, threshold)
        metrics = summarize_metrics(0.0, len(targets), confusion, class_names)
        score = metric_value(metrics, objective_metric)
        if "blank_f1" in metrics:
            tie_breaker = metric_value(metrics, "blank_f1")
        elif "blank_recall" in metrics:
            tie_breaker = metric_value(metrics, "blank_recall")
        else:
            tie_breaker = score

        if best_result is None:
            best_result = {
                "threshold": threshold,
                "score": score,
                "tie_breaker": tie_breaker,
                "metrics": metrics,
            }
            continue

        if score > float(best_result["score"]) or (
            score == float(best_result["score"]) and tie_breaker > float(best_result["tie_breaker"])
        ):
            best_result = {
                "threshold": threshold,
                "score": score,
                "tie_breaker": tie_breaker,
                "metrics": metrics,
            }

    if best_result is None:  # pragma: no cover
        raise RuntimeError("Failed to optimize binary threshold.")
    return best_result


def confusion_from_binary_probs(
    blank_probabilities: list[float],
    targets: list[int],
    class_names: list[str],
    blank_threshold: float,
) -> torch.Tensor:
    blank_index = blank_index_for_class_names(class_names)
    if blank_index is None:
        raise ValueError("Binary thresholding is only supported for focused/blank class names.")

    focused_index = 1 - blank_index
    confusion = torch.zeros((len(class_names), len(class_names)), dtype=torch.int64)
    for probability, target in zip(blank_probabilities, targets, strict=True):
        prediction = blank_index if probability >= blank_threshold else focused_index
        confusion[int(target), int(prediction)] += 1
    return confusion
