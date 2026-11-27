"""Train the MLP on the full MNIST training split and select by validation accuracy."""

import argparse
import csv
import gzip
import json
import math
import platform
import random
import zlib
from pathlib import Path
from time import perf_counter

from mlp import BASELINE_HIDDEN_SIZE, MLP
from mnist_data import (
    CLASS_COUNT,
    DEFAULT_DATA_DIR,
    DEFAULT_SEED,
    load_mnist,
    train_validation_indices,
)


def _save_best(
    path: Path, model: MLP, epoch: int, validation_loss: float, validation_accuracy: float
) -> None:
    checkpoint = {
        "epoch": epoch,
        "validation_loss": validation_loss,
        "validation_accuracy": validation_accuracy,
        "model": model.state_dict(),
    }
    serialized = json.dumps(checkpoint, separators=(",", ":"), allow_nan=False).encode("utf-8")
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(gzip.compress(serialized, mtime=0))
    temporary.replace(path)


def _train_full(
    data_dir: Path, output_dir: Path, epochs: int, batch_size: int, learning_rate: float
) -> None:
    dataset = load_mnist(data_dir, "train")
    train_indices, validation_indices = train_validation_indices(len(dataset))
    architecture = (dataset.rows * dataset.columns, BASELINE_HIDDEN_SIZE, CLASS_COUNT)
    model = MLP(*architecture, seed=DEFAULT_SEED)
    shuffle_rng = random.Random(DEFAULT_SEED)

    output_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "architecture": architecture,
        "activation": "sigmoid",
        "loss": "mean half squared error",
        "seed": DEFAULT_SEED,
        "data_dir": str(data_dir),
        "training_images": len(train_indices),
        "validation_images": len(validation_indices),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "selection": "maximum validation accuracy, then minimum validation loss",
        "python_version": platform.python_version(),
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    print(f"MLP {' -> '.join(map(str, architecture))}, seed={DEFAULT_SEED}")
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
                batch = [dataset.classification_sample(index) for index in indices]
                loss_sum, correct = model.step(batch, learning_rate)
                training_loss_sum += loss_sum
                training_correct += correct

            training_loss = training_loss_sum / len(train_indices)
            training_accuracy = training_correct / len(train_indices)
            validation_loss, validation_correct = model.evaluate(
                dataset.classification_sample(index) for index in validation_indices
            )
            validation_accuracy = validation_correct / len(validation_indices)
            seconds = perf_counter() - started_at

            score = (validation_accuracy, -validation_loss)
            if score > best_score:
                _save_best(
                    output_dir / "best_model.json.gz",
                    model,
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.8)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0.0:
        parser.error("--learning-rate must be finite and positive")

    try:
        _train_full(args.data_dir, args.output_dir, args.epochs, args.batch_size, args.learning_rate)
    except FileExistsError:
        parser.exit(1, f"output directory already exists: {args.output_dir}\n")
    except (EOFError, OSError, ValueError, zlib.error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
