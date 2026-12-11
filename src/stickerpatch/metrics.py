import torch

from stickerpatch.data import IGNORE_INDEX

FIRST_FOREGROUND_CLASS = 1


def update_confusion_matrix(
    matrix: torch.Tensor, prediction: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    num_classes = matrix.shape[0]
    is_labeled = target != IGNORE_INDEX
    pair_index = target[is_labeled] * num_classes + prediction[is_labeled]
    counts = torch.bincount(pair_index, minlength=num_classes**2)
    return matrix + counts.reshape(num_classes, num_classes).to(matrix.device)


def class_metrics(matrix: torch.Tensor) -> dict[str, torch.Tensor]:
    matrix = matrix.double()
    true_positive = matrix.diag()
    false_positive = matrix.sum(dim=0) - true_positive
    false_negative = matrix.sum(dim=1) - true_positive
    return {
        "iou": true_positive / (true_positive + false_positive + false_negative),
        "precision": true_positive / (true_positive + false_positive),
        "recall": true_positive / (true_positive + false_negative),
        "f1": 2 * true_positive / (2 * true_positive + false_positive + false_negative),
    }


def mean_iou(matrix: torch.Tensor) -> float:
    foreground_iou = class_metrics(matrix)["iou"][FIRST_FOREGROUND_CLASS:]
    return foreground_iou.nanmean().item()
