import numpy as np
import torch

from stickerpatch.prediction import CLASS_COLORS, colorize_prediction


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
