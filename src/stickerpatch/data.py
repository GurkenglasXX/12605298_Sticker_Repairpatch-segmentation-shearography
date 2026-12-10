import random 
from collections import defaultdict
import numpy as np

IGNORE_INDEX = 255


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