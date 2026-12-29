import numpy as np
import torch

CLASS_COLORS = np.array([[0, 0, 0], [230, 60, 60], [60, 120, 230], [240, 200, 40]], dtype=np.uint8)


def colorize_prediction(class_index: torch.Tensor, confidence: torch.Tensor) -> np.ndarray:
    # Eine einzige RGBA-Maske traegt beide Aussagen: Farbe = Klasse, Deckkraft = Konfidenz.
    class_index = class_index.numpy()
    opacity = np.where(class_index > 0, np.rint(confidence.numpy() * 255), 0).astype(np.uint8)
    return np.concatenate([CLASS_COLORS[class_index], opacity[..., None]], axis=-1)
