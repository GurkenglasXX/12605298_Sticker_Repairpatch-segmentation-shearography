wimport argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from stickerpatch.data import TireDataset, list_base_names
from stickerpatch.metrics import class_metrics, mean_iou, update_confusion_matrix
from stickerpatch.model import UNet
from stickerpatch.train import (
    CLASS_NAMES,
    DATASET_ROOT,
    NUM_CLASSES,
    RUNS_ROOT,
    build_samples,
    load_config,
)

ORIGINAL_HEIGHT = 287
CLASS_COLORS = np.array([[0, 0, 0], [230, 60, 60], [60, 120, 230], [240, 200, 40]], dtype=np.uint8)


def select_samples(config, split: str) -> list[tuple[Path, str]]:
    if split == "test":
        directory = DATASET_ROOT / "test"
        return [(directory, name) for name in list_base_names(directory)]
    return build_samples(config)[1]


def overlay_image(input_image: torch.Tensor, mask: torch.Tensor, prediction: torch.Tensor):
    infrared = input_image[0, :ORIGINAL_HEIGHT].numpy()
    infrared = (255 * (infrared - infrared.min()) / max(np.ptp(infrared), 1e-6)).astype(np.uint8)
    base = np.stack([infrared] * 3, axis=-1)

    def blended(labels: torch.Tensor) -> np.ndarray:
        labels = labels[:ORIGINAL_HEIGHT].numpy()
        mixed = (0.5 * base + 0.5 * CLASS_COLORS[labels]).astype(np.uint8)
        return np.where((labels > 0)[..., None], mixed, base)

    return Image.fromarray(np.concatenate([base, blended(mask), blended(prediction)], axis=1))


def evaluate_run(run_name: str, split: str, overlay_count: int) -> None:
    run_directory = RUNS_ROOT / run_name
    config = load_config(run_directory / "config.toml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = TireDataset(select_samples(config, split), config.use_shearography)
    stats_path = run_directory / "channel_stats.pt"
    if stats_path.exists():
        dataset.channel_stats = torch.load(stats_path)

    model = UNet(
        in_channels=2 if config.use_shearography else 1,
        num_classes=NUM_CLASSES,
        base_channels=config.base_channels,
    ).to(device)
    model.load_state_dict(torch.load(run_directory / "best.pt", map_location=device))
    model.eval()

    matrix = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=device)
    with torch.no_grad():
        for inputs, masks in DataLoader(dataset, batch_size=16):
            logits = model(inputs.to(device))
            matrix = update_confusion_matrix(matrix, logits.argmax(dim=1), masks.to(device))
    matrix = matrix.cpu()

    metrics = class_metrics(matrix)
    metrics_path = run_directory / f"{split}_metrics.csv"
    with open(metrics_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "iou", "precision", "recall", "f1"])
        for index, name in enumerate(CLASS_NAMES):
            writer.writerow([name] + [f"{metrics[key][index].item():.4f}" for key in metrics])
        writer.writerow(["mIoU (ohne bg)", f"{mean_iou(matrix):.4f}", "", "", ""])
    print(metrics_path.read_text())

    overlay_directory = run_directory / f"overlays_{split}"
    overlay_directory.mkdir(exist_ok=True)
    for index in (
        np.linspace(0, len(dataset) - 1, overlay_count).astype(int) if overlay_count else []
    ):
        input_image, mask = dataset[index]
        with torch.no_grad():
            prediction = model(input_image[None].to(device)).argmax(dim=1)[0].cpu()
        overlay_image(input_image, mask, prediction).save(overlay_directory / f"{index:04d}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_name")
    parser.add_argument("--split", choices=["test", "val"], default="val")
    parser.add_argument("--overlays", type=int, default=0)
    arguments = parser.parse_args()
    evaluate_run(arguments.run_name, arguments.split, arguments.overlays)
