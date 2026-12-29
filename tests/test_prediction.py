import math

import numpy as np
import torch

from stickerpatch.data import MODEL_HEIGHT
from stickerpatch.prediction import (
    CLASS_COLORS,
    ORIGINAL_HEIGHT,
    colorize_prediction,
    predict_class_and_confidence,
)


class FixedLogitsModel(torch.nn.Module):
    def __init__(self, logits_per_class: list[float]):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.logits_per_class = torch.tensor(logits_per_class).reshape(1, -1, 1, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = inputs.shape
        return self.logits_per_class.expand(batch, -1, height, width) + 0 * self.anchor


def test_colorize_prediction_makes_background_transparent():
    class_index = torch.tensor([[0, 0], [0, 0]])
    confidence = torch.full((2, 2), 0.99)

    mask = colorize_prediction(class_index, confidence)

    assert mask.shape == (2, 2, 4)
    assert mask.dtype == np.uint8
    assert (mask[..., 3] == 0).all()


def test_colorize_prediction_encodes_class_as_color_and_confidence_as_opacity():
    class_index = torch.tensor([[1, 2, 3]])
    confidence = torch.tensor([[1.0, 0.4, 0.5]])

    mask = colorize_prediction(class_index, confidence)

    assert (mask[0, 0, :3] == CLASS_COLORS[1]).all()
    assert (mask[0, 1, :3] == CLASS_COLORS[2]).all()
    assert (mask[0, 2, :3] == CLASS_COLORS[3]).all()
    assert mask[0, :, 3].tolist() == [255, 102, 128]


def test_predict_class_and_confidence_applies_softmax_and_removes_padding():
    model = FixedLogitsModel([0.0, 0.0, math.log(3), 0.0])
    input_image = torch.zeros(1, MODEL_HEIGHT, 384)

    class_index, confidence = predict_class_and_confidence(model, input_image)

    assert class_index.shape == (ORIGINAL_HEIGHT, 384)
    assert confidence.shape == (ORIGINAL_HEIGHT, 384)
    assert (class_index == 2).all()
    assert torch.allclose(confidence, torch.tensor(0.5))
    assert not confidence.requires_grad
