import csv
import random
import shutil
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from stickerpatch.data import (
    IGNORE_INDEX,
    TireDataset,
    compute_channel_stats,
    exclude_groups,
    flip_sample,
    list_base_names,
    random_flip,
    split_by_group,
)
from stickerpatch.loss import segmentation_loss
from stickerpatch.metrics import class_metrics, mean_iou, update_confusion_matrix
from stickerpatch.model import UNet

CLASS_NAMES = ("bg", "repair_round", "repair_square", "sticker")
NUM_CLASSES = len(CLASS_NAMES)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "Data" / "dataset_v7"
RUNS_ROOT = PROJECT_ROOT / "runs"


@dataclass(frozen=True)
class Config:
    name: str
    use_shearography: bool
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    base_channels: int
    seed: int
    validation_fraction: float
    subset: int = 0
    augmentation: str = "both"
    dice_weight: float = 1.0
    class_weight_exponent: float = 0.5
    normalization: str = "scale"


def load_config(path: Path) -> Config:
    with open(path, "rb") as file:
        return Config(**tomllib.load(file))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_samples(config: Config) -> tuple[list[tuple[Path, str]], list[tuple[Path, str]]]:
    train_directory = DATASET_ROOT / "train"
    negative_directory = DATASET_ROOT / "hard_negatives"
    test_names = list_base_names(DATASET_ROOT / "test")
    negative_names = exclude_groups(list_base_names(negative_directory), test_names)

    directory_by_name = {name: train_directory for name in list_base_names(train_directory)}
    directory_by_name |= {name: negative_directory for name in negative_names}

    training_names, validation_names = split_by_group(
        sorted(directory_by_name), config.validation_fraction, config.seed
    )
    if config.subset:
        chooser = random.Random(config.seed)
        training_names = chooser.sample(training_names, min(config.subset, len(training_names)))
        validation_names = chooser.sample(
            validation_names, min(config.subset, len(validation_names))
        )

    return (
        [(directory_by_name[name], name) for name in training_names],
        [(directory_by_name[name], name) for name in validation_names],
    )


def make_transform(augmentation: str):
    if augmentation == "both":
        return random_flip
    if augmentation == "none":
        return None
    if augmentation == "vertical":
        # Die Scherung ist horizontal: nur ein vertikales Spiegeln erhaelt ihre Richtung.
        def random_vertical_flip(input_image, mask):
            return flip_sample(
                input_image, mask, horizontal=False, vertical=bool(torch.rand(1) < 0.5)
            )

        return random_vertical_flip
    raise ValueError(f"unbekannte Augmentierung: {augmentation!r}")


def compute_class_weights(dataset: TireDataset, exponent: float) -> torch.Tensor:
    counts = np.zeros(NUM_CLASSES)
    for mask in dataset.masks:
        counts += np.bincount(mask.ravel(), minlength=IGNORE_INDEX + 1)[:NUM_CLASSES]
    weights = (counts / counts.sum()) ** -exponent
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def train_one_epoch(model, loader, optimizer, scaler, class_weights, dice_weight, device) -> float:
    model.train()
    total_loss, total_samples = 0.0, 0
    for inputs, masks in loader:
        inputs = inputs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(inputs)
        loss = segmentation_loss(logits.float(), masks, class_weights, dice_weight)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * len(inputs)
        total_samples += len(inputs)
    return total_loss / total_samples


@torch.no_grad()
def evaluate(model, loader, class_weights, dice_weight, device) -> tuple[float, torch.Tensor]:
    model.eval()
    matrix = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=device)
    total_loss, total_samples = 0.0, 0
    for inputs, masks in loader:
        inputs = inputs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(inputs)
        logits = logits.float()
        loss = segmentation_loss(logits, masks, class_weights, dice_weight)
        total_loss += loss.item() * len(inputs)
        total_samples += len(inputs)
        matrix = update_confusion_matrix(matrix, logits.argmax(dim=1), masks)
    return total_loss / total_samples, matrix.cpu()


def train(config: Config, config_path: Path) -> None:
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    training_samples, validation_samples = build_samples(config)
    training_data = TireDataset(
        training_samples, config.use_shearography, transform=make_transform(config.augmentation)
    )
    validation_data = TireDataset(validation_samples, config.use_shearography)
    print(f"train {len(training_data)}, val {len(validation_data)}, device {device}")

    channel_stats = None
    if config.normalization == "standardize":
        channel_stats = compute_channel_stats(training_data.inputs)
        training_data.channel_stats = validation_data.channel_stats = channel_stats
        print("channel mean", channel_stats[0].flatten().tolist())
        print("channel std", channel_stats[1].flatten().tolist())
    elif config.normalization != "scale":
        raise ValueError(f"unbekannte Normierung: {config.normalization!r}")

    class_weights = compute_class_weights(training_data, config.class_weight_exponent).to(device)
    print("class weights", [round(weight, 3) for weight in class_weights.tolist()])

    shuffle_generator = torch.Generator().manual_seed(config.seed)
    training_loader = DataLoader(
        training_data,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,
        generator=shuffle_generator,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=config.batch_size,
        pin_memory=device.type == "cuda",
    )

    model = UNet(
        in_channels=2 if config.use_shearography else 1,
        num_classes=NUM_CLASSES,
        base_channels=config.base_channels,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    run_directory = RUNS_ROOT / config.name
    run_directory.mkdir(parents=True, exist_ok=False)
    shutil.copy(config_path, run_directory / "config.toml")
    if channel_stats is not None:
        torch.save(channel_stats, run_directory / "channel_stats.pt")

    best_miou = -1.0
    with open(run_directory / "log.csv", "w", newline="") as log_file:
        log = csv.writer(log_file)
        log.writerow(
            ["epoch", "train_loss", "val_loss", "val_miou"]
            + [f"iou_{name}" for name in CLASS_NAMES[1:]]
            + ["seconds"]
        )
        for epoch in range(1, config.epochs + 1):
            started = time.time()
            train_loss = train_one_epoch(
                model, training_loader, optimizer, scaler, class_weights, config.dice_weight, device
            )
            scheduler.step()
            validation_loss, matrix = evaluate(
                model, validation_loader, class_weights, config.dice_weight, device
            )
            validation_miou = mean_iou(matrix)
            class_iou = class_metrics(matrix)["iou"][1:].tolist()
            seconds = time.time() - started

            log.writerow([epoch, train_loss, validation_loss, validation_miou, *class_iou, seconds])
            log_file.flush()
            print(
                f"epoch {epoch:3d}  train {train_loss:.4f}  val {validation_loss:.4f}  "
                f"mIoU {validation_miou:.4f}  {seconds:.0f}s"
            )

            if validation_miou > best_miou:
                best_miou = validation_miou
                torch.save(model.state_dict(), run_directory / "best.pt")

    print(f"bestes Val-mIoU {best_miou:.4f}, Lauf in {run_directory}")


def main(arguments: list[str]) -> None:
    config_path = Path(arguments[0])
    train(load_config(config_path), config_path)


if __name__ == "__main__":
    main(sys.argv[1:])
