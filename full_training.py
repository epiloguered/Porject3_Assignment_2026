"""Full MNIST training and validation shared by the two classifiers."""

import argparse
import csv
import gzip
import json
import math
import platform
import random
import zlib
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Protocol

from mnist_data import (
    DEFAULT_DATA_DIR,
    DEFAULT_SEED,
    MNISTDataset,
    train_validation_indices,
)


class BatchRunner(Protocol):
    dataset: MNISTDataset

    def step(self, indices: list[int], learning_rate: float) -> tuple[float, int]: ...

    def evaluate(self, indices: list[int]) -> tuple[float, int]: ...

    def state_dict(self) -> dict: ...


class SequentialBatches:
    def __init__(self, dataset: MNISTDataset, model):
        self.dataset = dataset
        self.model = model

    def step(self, indices: list[int], learning_rate: float) -> tuple[float, int]:
        samples = [self.dataset.classification_sample(index) for index in indices]
        return self.model.step(samples, learning_rate)

    def evaluate(self, indices: list[int]) -> tuple[float, int]:
        return self.model.evaluate(self.dataset.classification_sample(index) for index in indices)

    def state_dict(self) -> dict:
        return self.model.state_dict()


def _save_best(
    path: Path, batches: BatchRunner, epoch: int, validation_loss: float, validation_accuracy: float
) -> None:
    checkpoint = {
        "epoch": epoch,
        "validation_loss": validation_loss,
        "validation_accuracy": validation_accuracy,
        "model": batches.state_dict(),
    }
    serialized = json.dumps(checkpoint, separators=(",", ":"), allow_nan=False).encode("utf-8")
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(gzip.compress(serialized, mtime=0))
    temporary.replace(path)


def train_full(
    batches: BatchRunner, options: argparse.Namespace, model_description: str, model_config: dict
) -> None:
    train_indices, validation_indices = train_validation_indices(len(batches.dataset))
    shuffle_rng = random.Random(DEFAULT_SEED)
    output_dir = options.output_dir
    epochs = options.epochs
    batch_size = options.batch_size
    learning_rate = options.learning_rate

    output_dir.mkdir(parents=True, exist_ok=False)
    config = {
        **model_config,
        "loss": model_config.get("loss", "mean half squared error"),
        "seed": DEFAULT_SEED,
        "data_dir": str(options.data_dir),
        "training_images": len(train_indices),
        "validation_images": len(validation_indices),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "selection": "maximum validation accuracy, then minimum validation loss",
        "python_version": platform.python_version(),
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    print(f"{model_description}, seed={DEFAULT_SEED}")
    print(f"{len(train_indices):,} training images, {len(validation_indices):,} validation images")
    print(f"Epochs={epochs}, batch size={batch_size}, learning rate={learning_rate:g}")
    best_score = (-1.0, -math.inf)
    best_epoch = 0

    with (output_dir / "metrics.csv").open("x", encoding="utf-8", newline="") as metrics:
        writer = csv.writer(metrics, lineterminator="\n")
        writer.writerow(
            ("epoch", "training_loss", "training_accuracy", "validation_loss",
             "validation_accuracy", "seconds")
        )
        metrics.flush()
        for epoch in range(1, epochs + 1):
            started_at = perf_counter()
            shuffle_rng.shuffle(train_indices)
            training_loss_sum = 0.0
            training_correct = 0
            for start in range(0, len(train_indices), batch_size):
                indices = train_indices[start : start + batch_size]
                loss_sum, correct = batches.step(indices, learning_rate)
                training_loss_sum += loss_sum
                training_correct += correct

            training_loss = training_loss_sum / len(train_indices)
            training_accuracy = training_correct / len(train_indices)
            validation_loss, validation_correct = batches.evaluate(validation_indices)
            validation_accuracy = validation_correct / len(validation_indices)
            seconds = perf_counter() - started_at
            if not math.isfinite(training_loss) or not math.isfinite(validation_loss):
                raise ValueError(f"nonfinite loss at epoch {epoch}")

            score = (validation_accuracy, -validation_loss)
            if score > best_score:
                _save_best(
                    output_dir / "best_model.json.gz",
                    batches,
                    epoch,
                    validation_loss,
                    validation_accuracy,
                )
                best_score = score
                best_epoch = epoch

            writer.writerow(
                (epoch, training_loss, training_accuracy, validation_loss, validation_accuracy,
                 f"{seconds:.3f}")
            )
            metrics.flush()
            print(
                f"Epoch {epoch}/{epochs}: training loss={training_loss:.6f}, "
                f"accuracy={training_accuracy:.2%} | validation loss={validation_loss:.6f}, "
                f"accuracy={validation_accuracy:.2%} | {seconds:.1f}s",
                flush=True,
            )

    print(f"Best validation accuracy: {best_score[0]:.2%} at epoch {best_epoch}")
    print(f"Saved config, metrics and best model in {output_dir}")


def training_parser(description: str, learning_rate: float) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=learning_rate)
    return parser


def full_training_main(
    parser: argparse.ArgumentParser, run: Callable[[argparse.Namespace], None]
) -> None:
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0.0:
        parser.error("--learning-rate must be finite and positive")

    try:
        run(args)
    except FileExistsError:
        parser.exit(1, f"output directory already exists: {args.output_dir}\n")
    except (EOFError, OSError, ValueError, zlib.error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
