import pytest
import torch

from stickerpatch.data import IGNORE_INDEX
from stickerpatch.metrics import class_metrics, mean_iou, update_confusion_matrix

HAND_MATRIX = torch.tensor(
    [
        [1, 0, 0, 0],
        [0, 1, 1, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 0],
    ]
)


def test_confusion_matrix_counts_pixels_and_skips_ignored():
    target = torch.tensor([[0, 1, 1, 2, IGNORE_INDEX]])
    prediction = torch.tensor([[0, 1, 2, 2, 3]])

    matrix = update_confusion_matrix(torch.zeros(4, 4, dtype=torch.long), prediction, target)

    assert matrix.tolist() == HAND_MATRIX.tolist()


def test_class_metrics_match_hand_calculation():
    metrics = class_metrics(HAND_MATRIX)

    assert metrics["iou"][1:3].tolist() == pytest.approx([0.5, 0.5])
    assert metrics["precision"][1:3].tolist() == pytest.approx([1.0, 0.5])
    assert metrics["recall"][1:3].tolist() == pytest.approx([0.5, 1.0])
    assert metrics["f1"][1:3].tolist() == pytest.approx([2 / 3, 2 / 3])
    assert torch.isnan(metrics["iou"][3])


def test_mean_iou_skips_background_and_absent_classes():
    assert mean_iou(HAND_MATRIX) == pytest.approx(0.5)
