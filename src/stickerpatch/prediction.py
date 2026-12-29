import numpy as np
import torch

ORIGINAL_HEIGHT = 287
CLASS_COLORS = np.array([[0, 0, 0], [230, 60, 60], [60, 120, 230], [240, 200, 40]], dtype=np.uint8)


def colorize_prediction(class_index: torch.Tensor, confidence: torch.Tensor) -> np.ndarray:
    # Eine einzige RGBA-Maske traegt beide Aussagen: Farbe = Klasse, Deckkraft = Konfidenz.
    class_index = class_index.numpy()
    opacity = np.where(class_index > 0, np.rint(confidence.numpy() * 255), 0).astype(np.uint8)
    return np.concatenate([CLASS_COLORS[class_index], opacity[..., None]], axis=-1)


@torch.no_grad()
def predict_class_and_confidence(
    model: torch.nn.Module, input_image: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    device = next(model.parameters()).device
    probabilities = model(input_image[None].to(device)).softmax(dim=1)[0]
    confidence, class_index = probabilities.max(dim=0)
    return class_index[:ORIGINAL_HEIGHT].cpu(), confidence[:ORIGINAL_HEIGHT].cpu()
