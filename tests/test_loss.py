import pytest
import torch
import torch.nn.functional as F

from stickerpatch.data import IGNORE_INDEX
from stickerpatch.loss import segmentation_loss

NUM_CLASSES = 4


def test_ignored_pixels_do_not_change_the_loss():
    target = torch.tensor([[[1, IGNORE_INDEX]]])
    logits = torch.zeros(1, NUM_CLASSES, 1, 2)
    logits[0, 1, 0, 0] = 5.0
    changed = logits.clone()
    changed[0, :, 0, 1] = torch.tensor([9.0, -3.0, 2.0, 7.0])
    weights = torch.ones(NUM_CLASSES)

    assert segmentation_loss(logits, target, weights) == pytest.approx(
        segmentation_loss(changed, target, weights).item()
    )


def test_perfect_prediction_gives_almost_zero_loss():
    target = torch.tensor([[[0, 1], [2, 3]]])
    logits = F.one_hot(target, NUM_CLASSES).permute(0, 3, 1, 2).float() * 20
    weights = torch.ones(NUM_CLASSES)

    assert segmentation_loss(logits, target, weights) < 0.01


def test_wrong_prediction_gives_larger_loss_than_correct_one():
    target = torch.tensor([[[0, 1], [2, 3]]])
    correct = F.one_hot(target, NUM_CLASSES).permute(0, 3, 1, 2).float() * 20
    wrong = F.one_hot((target + 1) % NUM_CLASSES, NUM_CLASSES).permute(0, 3, 1, 2).float() * 20
    weights = torch.ones(NUM_CLASSES)

    assert segmentation_loss(wrong, target, weights) > segmentation_loss(correct, target, weights)
