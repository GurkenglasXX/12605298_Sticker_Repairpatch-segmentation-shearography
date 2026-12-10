import numpy as np
import pytest

from stickerpatch.data import group_key, pad_to_height, split_by_group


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


def make_image_names() -> list[str]:
    return [
        f"2107011432{group:02d}_354_3_{image}"
        for group in range(40)
        for image in range(1 + group % 4)
    ]


def test_group_key_drops_only_the_image_number():
    assert group_key("210701143220_354_3_16") == "210701143220_354_3"


def test_split_never_separates_a_recording():
    names = make_image_names()

    training, validation = split_by_group(names, validation_fraction=0.15, seed=0)

    training_groups = {group_key(name) for name in training}
    validation_groups = {group_key(name) for name in validation}
    assert training_groups.isdisjoint(validation_groups)


def test_split_keeps_every_image_exactly_once():
    names = make_image_names()

    training, validation = split_by_group(names, validation_fraction=0.15, seed=0)

    assert sorted(training + validation) == sorted(names)


def test_split_reaches_requested_fraction_without_overshooting_a_whole_group():
    names = make_image_names()

    _, validation = split_by_group(names, validation_fraction=0.15, seed=0)

    assert 15 <= len(validation) < 15 + 4


def test_split_is_reproducible_for_same_seed_and_differs_for_other_seed():
    names = make_image_names()

    first = split_by_group(names, validation_fraction=0.15, seed=1)
    again = split_by_group(names, validation_fraction=0.15, seed=1)
    other = split_by_group(names, validation_fraction=0.15, seed=2)

    assert first == again
    assert first != other