import numpy as np
import pytest
import torch
from PIL import Image

from stickerpatch.data import (
    IGNORE_INDEX,
    TireDataset,
    exclude_groups,
    flip_sample,
    group_key,
    list_base_names,
    pad_to_height,
    random_flip,
    split_by_group,
)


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


def write_sample(split_directory, name, infrared_value, shearography_value, mask_value):
    values_by_folder = {
        "images": infrared_value,
        "images_st": shearography_value,
        "masks_index": mask_value,
    }
    for folder, value in values_by_folder.items():
        directory = split_directory / folder
        directory.mkdir(parents=True, exist_ok=True)
        pixels = np.full((287, 384), value, dtype=np.uint8)
        Image.fromarray(pixels).save(directory / f"{name}.png")


@pytest.fixture
def split_directory(tmp_path):
    write_sample(tmp_path, "210701143321_354_3_24", 50, 10, 3)
    write_sample(tmp_path, "210701143220_354_3_16", 100, 200, 1)
    return tmp_path


def test_list_base_names_returns_sorted_names_without_extension(split_directory):
    assert list_base_names(split_directory) == [
        "210701143220_354_3_16",
        "210701143321_354_3_24",
    ]


def test_infrared_only_dataset_returns_one_padded_channel(split_directory):
    dataset = TireDataset(
        [(split_directory, "210701143220_354_3_16")], use_shearography=False
    )

    input_image, mask = dataset[0]

    assert len(dataset) == 1
    assert input_image.shape == (1, 288, 384)
    assert input_image.dtype == torch.float32
    assert input_image[0, 0, 0] == pytest.approx(100 / 255)
    assert input_image[0, -1, 0] == 0
    assert mask.shape == (288, 384)
    assert mask.dtype == torch.int64
    assert mask[0, 0] == 1
    assert mask[-1, 0] == IGNORE_INDEX


def test_shearography_adds_second_channel_after_infrared(split_directory):
    dataset = TireDataset(
        [(split_directory, "210701143220_354_3_16")], use_shearography=True
    )

    input_image, _ = dataset[0]

    assert input_image.shape == (2, 288, 384)
    assert input_image[0, 0, 0] == pytest.approx(100 / 255)
    assert input_image[1, 0, 0] == pytest.approx(200 / 255)


def test_dataset_uses_only_requested_names_in_given_order(split_directory):
    samples = [
        (split_directory, "210701143321_354_3_24"),
        (split_directory, "210701143220_354_3_16"),
    ]

    dataset = TireDataset(samples, use_shearography=False)

    assert len(dataset) == 2
    assert dataset[0][1][0, 0] == 3
    assert dataset[1][1][0, 0] == 1


def make_small_sample():
    input_image = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])
    mask = torch.tensor([[0, 1, 1], [2, 2, 3]])
    return input_image, mask


def test_flip_sample_horizontal_mirrors_image_and_mask_together():
    input_image, mask = make_small_sample()

    flipped_image, flipped_mask = flip_sample(input_image, mask, horizontal=True, vertical=False)

    assert flipped_image.tolist() == [[[3.0, 2.0, 1.0], [6.0, 5.0, 4.0]]]
    assert flipped_mask.tolist() == [[1, 1, 0], [3, 2, 2]]


def test_flip_sample_vertical_swaps_rows_of_image_and_mask():
    input_image, mask = make_small_sample()

    flipped_image, flipped_mask = flip_sample(input_image, mask, horizontal=False, vertical=True)

    assert flipped_image.tolist() == [[[4.0, 5.0, 6.0], [1.0, 2.0, 3.0]]]
    assert flipped_mask.tolist() == [[2, 2, 3], [0, 1, 1]]


def test_flip_sample_without_flags_changes_nothing():
    input_image, mask = make_small_sample()

    flipped_image, flipped_mask = flip_sample(input_image, mask, horizontal=False, vertical=False)

    assert torch.equal(flipped_image, input_image)
    assert torch.equal(flipped_mask, mask)


def test_flip_sample_flips_every_channel_identically():
    input_image = torch.stack([make_small_sample()[0][0], make_small_sample()[0][0] * 10])
    mask = make_small_sample()[1]

    flipped_image, _ = flip_sample(input_image, mask, horizontal=True, vertical=False)

    assert torch.equal(flipped_image[1], flipped_image[0] * 10)


def test_random_flip_keeps_image_and_mask_aligned():
    pixel_ids = torch.arange(12.0).reshape(1, 3, 4)
    mask = pixel_ids[0].long()

    for _ in range(30):
        flipped_image, flipped_mask = random_flip(pixel_ids, mask)
        assert torch.equal(flipped_image[0].long(), flipped_mask)


def test_dataset_applies_transform_to_each_sample(split_directory):
    def zero_input(input_image, mask):
        return input_image * 0, mask

    dataset = TireDataset(
        [(split_directory, "210701143220_354_3_16")],
        use_shearography=False,
        transform=zero_input,
    )

    input_image, mask = dataset[0]

    assert input_image.sum() == 0
    assert mask[0, 0] == 1


def test_exclude_groups_drops_every_image_of_a_forbidden_recording():
    candidates = ["240226083120_390_3_24", "240226083120_390_3_30", "240109114933_390_3_32"]
    forbidden = ["240226083120_390_3_26"]

    assert exclude_groups(candidates, forbidden) == ["240109114933_390_3_32"]


