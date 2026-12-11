import torch
import torch.nn.functional as F

from stickerpatch.data import IGNORE_INDEX

DICE_SMOOTHING = 1.0


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    num_classes = logits.shape[1]
    is_labeled = (target != IGNORE_INDEX).unsqueeze(1)
    safe_target = target.masked_fill(target == IGNORE_INDEX, 0)

    probabilities = logits.softmax(dim=1) * is_labeled
    one_hot = F.one_hot(safe_target, num_classes).permute(0, 3, 1, 2) * is_labeled

    intersection = (probabilities * one_hot).sum(dim=(0, 2, 3))
    total = probabilities.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
    dice = (2 * intersection + DICE_SMOOTHING) / (total + DICE_SMOOTHING)
    return 1 - dice.mean()


def segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    class_weights: torch.Tensor,
    dice_weight: float = 1.0,
) -> torch.Tensor:
    cross_entropy = F.cross_entropy(logits, target, weight=class_weights, ignore_index=IGNORE_INDEX)
    return cross_entropy + dice_weight * dice_loss(logits, target)
