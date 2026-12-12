import csv
import shutil
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

from stickerpatch.train import RUNS_ROOT, Config, load_config

LAST_EPOCHS = 10
MAX_ATTEMPTS = 2
SUMMARY_PATH = RUNS_ROOT / "hpo_summary.csv"
LOG_DIRECTORY = RUNS_ROOT / "logs"


def is_finished(config: Config) -> bool:
    log_path = RUNS_ROOT / config.name / "log.csv"
    if not log_path.exists():
        return False
    with open(log_path, newline="") as file:
        return sum(1 for _ in csv.reader(file)) == config.epochs + 1


def summarize(config: Config) -> dict:
    row = {field.name: getattr(config, field.name) for field in fields(Config)}
    row["status"] = "done" if is_finished(config) else "open"
    log_path = RUNS_ROOT / config.name / "log.csv"
    if row["status"] == "done":
        with open(log_path, newline="") as file:
            epochs = list(csv.DictReader(file))
        last = epochs[-LAST_EPOCHS:]
        mean_last = {
            key: sum(float(epoch[key]) for epoch in last) / len(last)
            for key in epochs[0]
            if key.startswith(("val_", "iou_"))
        }
        row["best_val_miou"] = max(float(epoch["val_miou"]) for epoch in epochs)
        row |= {f"last{LAST_EPOCHS}_{key}": value for key, value in mean_last.items()}
    return row


def write_summary(configs: list[Config], failed: set[str]) -> None:
    rows = [summarize(config) for config in configs]
    for row in rows:
        if row["status"] == "open" and row["name"] in failed:
            row["status"] = "failed"
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(SUMMARY_PATH, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run_one(config_path: Path, config: Config) -> bool:
    run_directory = RUNS_ROOT / config.name
    LOG_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if run_directory.exists():
            shutil.rmtree(run_directory)
        with open(LOG_DIRECTORY / f"{config.name}.log", "w" if attempt == 1 else "a") as log:
            log.write(f"--- Versuch {attempt}\n")
            log.flush()
            result = subprocess.run(
                [sys.executable, "-u", "-m", "stickerpatch.train", str(config_path)],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode == 0 and is_finished(config):
            return True
        print(f"{config.name}: Versuch {attempt} fehlgeschlagen", flush=True)
    return False


def main(arguments: list[str]) -> None:
    config_paths = sorted(Path(arguments[0]).glob("*.toml"))
    configs = [load_config(path) for path in config_paths]
    failed: set[str] = set()
    for config_path, config in zip(config_paths, configs):
        if is_finished(config):
            print(f"{config.name}: fertig, uebersprungen", flush=True)
            continue
        print(f"{config.name}: Start", flush=True)
        if run_one(config_path, config):
            print(f"{config.name}: fertig", flush=True)
        else:
            failed.add(config.name)
            print(f"{config.name}: FEHLGESCHLAGEN, siehe runs/logs/{config.name}.log", flush=True)
        write_summary(configs, failed)
    write_summary(configs, failed)
    print(f"Fehlgeschlagen: {sorted(failed) or 'keine'}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
