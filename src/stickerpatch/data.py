import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IGNORE_INDEX = 255
MODEL_HEIGHT = 288


def pad_to_height(array: np.ndarray, target_height: int, fill_value: int) -> np.ndarray:
    missing_rows = target_height - array.shape[0]
    if missing_rows < 0:
        raise ValueError(f"array is taller ({array.shape[0]}) than target ({target_height})")
    return np.pad(array, ((0, missing_rows), (0, 0)), constant_values=fill_value)


def group_key(base_name: str) -> str:
    return base_name.rsplit("_", 1)[0]


def split_by_group(
    base_names: list[str], validation_fraction: float, seed: int
) -> tuple[list[str], list[str]]:
    names_by_group = defaultdict(list)
    for name in base_names:
        names_by_group[group_key(name)].append(name)

    group_keys = sorted(names_by_group)
    random.Random(seed).shuffle(group_keys)

    target_validation_size = validation_fraction * len(base_names)
    training, validation = [], []
    for key in group_keys:
        if len(validation) < target_validation_size:
            validation.extend(names_by_group[key])
        else:
            training.extend(names_by_group[key])

    return sorted(training), sorted(validation)


def list_base_names(split_directory: Path) -> list[str]:
    return sorted(path.stem for path in (split_directory / "images").glob("*.png"))


def exclude_groups(base_names: list[str], forbidden_names: list[str]) -> list[str]:
    forbidden_groups = {group_key(name) for name in forbidden_names}
    return [name for name in base_names if group_key(name) not in forbidden_groups]


def load_grayscale(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image)


def compute_channel_stats(inputs: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    channels = inputs.shape[1]
    pixel_count = inputs.shape[0] * inputs.shape[2] * inputs.shape[3]
    total, total_squares = np.zeros(channels), np.zeros(channels)
    for image in inputs:
        scaled = image.astype(np.float64) / 255
        total += scaled.sum(axis=(1, 2))
        total_squares += (scaled**2).sum(axis=(1, 2))
    mean = total / pixel_count
    std = np.sqrt(total_squares / pixel_count - mean**2)
    return (
        torch.tensor(mean, dtype=torch.float32).reshape(-1, 1, 1),
        torch.tensor(std, dtype=torch.float32).reshape(-1, 1, 1),
    )


class TireDataset(Dataset):
    def __init__(
        self,
        samples: list[tuple[Path, str]],
        use_shearography: bool,
        transform=None,
    ):
        self.transform = transform
        self.channel_stats = None
        input_folders = ["images", "images_st"] if use_shearography else ["images"]
        self.inputs = np.stack(
            [
                np.stack(
                    [
                        pad_to_height(
                            load_grayscale(directory / folder / f"{name}.png"),
                            MODEL_HEIGHT,
                            fill_value=0,
                        )
                        for folder in input_folders
                    ]
                )
                for directory, name in samples
            ]
        )
        self.masks = np.stack(
            [
                pad_to_height(
                    load_grayscale(directory / "masks_index" / f"{name}.png"),
                    MODEL_HEIGHT,
                    fill_value=IGNORE_INDEX,
                )
                for directory, name in samples
            ]
        )

    def __len__(self) -> int:
        return len(self.masks)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        input_image = torch.from_numpy(self.inputs[index]).float() / 255
        if self.channel_stats is not None:
            mean, std = self.channel_stats
            input_image = (input_image - mean) / std
        mask = torch.from_numpy(self.masks[index]).long()
        if self.transform is not None:
            input_image, mask = self.transform(input_image, mask)
        return input_image, mask


def flip_sample(
    input_image: torch.Tensor, mask: torch.Tensor, horizontal: bool, vertical: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    if horizontal:
        input_image, mask = input_image.flip(-1), mask.flip(-1)
    if vertical:
        input_image, mask = input_image.flip(-2), mask.flip(-2)
    return input_image, mask


def random_flip(input_image: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    horizontal, vertical = (torch.rand(2) < 0.5).tolist()
    return flip_sample(input_image, mask, horizontal, vertical)
