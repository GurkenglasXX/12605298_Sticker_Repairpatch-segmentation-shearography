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


def load_grayscale(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image)


class TireDataset(Dataset):
    def __init__(self, split_directory: Path, base_names: list[str], use_shearography: bool):
        input_folders = ["images", "images_st"] if use_shearography else ["images"]

        self.inputs = np.stack(
            [
                np.stack(
                    [
                        pad_to_height(
                            load_grayscale(split_directory / folder / f"{name}.png"),
                            MODEL_HEIGHT,
                            fill_value=0,
                        )
                        for folder in input_folders
                    ]
                )
                for name in base_names
            ]
        )
        self.masks = np.stack(
            [
                pad_to_height(
                    load_grayscale(split_directory / "masks_index" / f"{name}.png"),
                    MODEL_HEIGHT,
                    fill_value=IGNORE_INDEX,
                )
                for name in base_names
            ]
        )

    def __len__(self) -> int:
        return len(self.masks)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        input_image = torch.from_numpy(self.inputs[index]).float() / 255
        mask = torch.from_numpy(self.masks[index]).long()
        return input_image, mask