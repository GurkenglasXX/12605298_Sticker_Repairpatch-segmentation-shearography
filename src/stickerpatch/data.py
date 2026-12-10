import numpy as np

IGNORE_INDEX = 255


def pad_to_height(array: np.ndarray, target_height: int, fill_value: int) -> np.ndarray:
    missing_rows = target_height - array.shape[0]
    if missing_rows < 0:
        raise ValueError(f"array is taller ({array.shape[0]}) than target ({target_height})")
    return np.pad(array, ((0, missing_rows), (0, 0)), constant_values=fill_value)