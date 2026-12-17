import csv
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

import stickerpatch.train as training
from stickerpatch.train import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MINI_DATASET_ROOT = Path(__file__).parent / "data_bonuspoint" / "mini_dataset"


@pytest.mark.parametrize("config_name", ["baseline_ir", "ir_sg"])
def test_one_epoch_on_cpu_with_mini_dataset(config_name, tmp_path, monkeypatch):
    monkeypatch.setattr(training, "DATASET_ROOT", MINI_DATASET_ROOT)
    monkeypatch.setattr(training, "RUNS_ROOT", tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    config_path = PROJECT_ROOT / "configs" / f"{config_name}.toml"
    config = replace(load_config(config_path), epochs=1, batch_size=2, subset=6)

    training.train(config, config_path)

    run_directory = tmp_path / config.name
    with open(run_directory / "log.csv", newline="") as log_file:
        epochs = list(csv.DictReader(log_file))
    assert len(epochs) == 1
    assert math.isfinite(float(epochs[0]["train_loss"]))
    assert math.isfinite(float(epochs[0]["val_loss"]))
    assert (run_directory / "best.pt").exists()
