import numpy as np
import pytest

from stickerpatch.data import pad_to_height


def test_pad_adds_rows_at_bottom_with_fill_value():
    mask = np.zeros((287, 384), dtype=np.uint8)

    padded = pad_to_height(mask, target_height=288, fill_value=255)

    assert padded.shape == (288, 384)
    assert (padded[-1] == 255).all()
    assert (padded[:-1] == 0).all()


def test_pad_keeps_array_with_target_height_unchanged():
    image = np.ones((288, 384), dtype=np.uint8)

    padded = pad_to_height(image, target_height=288, fill_value=0)

    assert np.array_equal(padded, image)


def test_pad_rejects_array_taller_than_target():
    too_tall = np.zeros((300, 384), dtype=np.uint8)

    with pytest.raises(ValueError):
        pad_to_height(too_tall, target_height=288, fill_value=0)