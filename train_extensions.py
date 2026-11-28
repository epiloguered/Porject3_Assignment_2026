"""Run the MNIST loss, momentum, and architecture comparisons."""

import argparse
import csv
import gzip
import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from evaluate_models import EXAMPLES_PER_ROW, write_image_grid
from extension_models import BatchedClassifier, BatchedCNN, BatchedMLP, classification_loss, load_model_state
from full_training import train_full
from lstm import HIDDEN_SIZE, RowLSTM
from mnist_data import DEFAULT_DATA_DIR, DEFAULT_SEED, load_mnist, train_validation_indices
from small_sample import MIN_CORRECT, balanced_training_indices
from vision_transformer import ATTENTION_HEADS, EMBEDDING_SIZE, FEEDFORWARD_SIZE, PATCH_SIZE, VisionTransformer


BATCH_SIZE = 64
EPOCHS = 5
PILOT_IMAGES = 8_192
SMOOTHING = 0.05
MOMENTUM = 0.9
MODELS = {"mlp": BatchedMLP, "cnn": BatchedCNN, "lstm": RowLSTM, "vit": VisionTransformer}
LEARNING_RATES = {
    "mlp": (0.2, 0.4, 0.8),
    "cnn": (0.05, 0.1, 0.2),
    "lstm": (0.1, 0.25, 0.5),
    "vit": (0.0125, 0.025, 0.05),
}
ARCHITECTURES = {
    "mlp": [784, 32, 10],
    "cnn": [[1, 28, 28], [8, 26, 26], [8, 13, 13], 10],
    "lstm": {"steps": 28, "row_width": 28, "layers": 1, "hidden_size": HIDDEN_SIZE},
    "vit": {
        "patch_size": PATCH_SIZE, "tokens": 17, "layers": 1, "width": EMBEDDING_SIZE,
        "heads": ATTENTION_HEADS, "feedforward_size": FEEDFORWARD_SIZE,
    },
}


@dataclass(frozen=True)
class Experiment:
    name: str
    architecture: str
    loss: str
    smoothing: float
    momentum: float


EXPERIMENTS = tuple(
    Experiment(f"{architecture}_{suffix}", architecture, loss, smoothing, momentum)
    for architecture in ("mlp", "cnn")
    for suffix, loss, smoothing, momentum in (
        ("baseline", "half_squared_error", 0.0, 0.0),
        ("ce", "cross_entropy", 0.0, 0.0),
        ("smoothed_ce", "cross_entropy", SMOOTHING, 0.0),
        ("smoothed_ce_momentum", "cross_entropy", SMOOTHING, MOMENTUM),
    )
) + (
    Experiment("lstm_smoothed_ce_momentum", "lstm", "cross_entropy", SMOOTHING, MOMENTUM),
    Experiment("vit_smoothed_ce_momentum", "vit", "cross_entropy", SMOOTHING, MOMENTUM),
)


@lru_cache(maxsize=1)
def _training_data(data_dir: Path):
    return load_mnist(data_dir, "train")


def _classifier(dataset, experiment: Experiment, batch_size: int = BATCH_SIZE) -> BatchedClassifier:
    return BatchedClassifier(
        dataset, MODELS[experiment.architecture](DEFAULT_SEED),
        experiment.loss, experiment.smoothing, experiment.momentum, batch_size,
    )


def _write_rows(path: Path, fields: tuple[str, ...], rows) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def _gradient_checks(output: Path) -> None:
    rng = np.random.default_rng(17)
    pixels = rng.random((3, 784))
    labels = np.array([2, 6, 7])
    rows = []
    for name, make_model in MODELS.items():
        model = make_model(DEFAULT_SEED)
        logits, cache = model.forward(pixels)
        _, _, delta = classification_loss(logits, labels, "cross_entropy", SMOOTHING)
        gradients = model.backward(delta, cache)
        errors = []
        for key, value in model.parameters.items():
            derivative = gradients[key]
            for index in sorted({int(np.abs(derivative).argmax()), int(rng.integers(value.size))}):
                original = value.flat[index]
                losses = []
                for perturbation in (1e-5, -1e-5):
                    value.flat[index] = original + perturbation
                    scores, _ = model.forward(pixels)
                    loss, _, _ = classification_loss(scores, labels, "cross_entropy", SMOOTHING)
                    losses.append(loss / len(labels))
                value.flat[index] = original
                numerical = (losses[0] - losses[1]) / 2e-5
                analytical = derivative.flat[index]
                if not math.isclose(numerical, analytical, rel_tol=1e-4, abs_tol=2e-7):
                    raise ValueError(f"{name}.{key}[{index}] numerical {numerical}, analytical {analytical}")
                errors.append(abs(numerical - analytical))
        print(f"{name} gradient check passed on {len(errors)} values, max error {max(errors):.3g}", flush=True)
        rows.append((name, len(errors), max(errors)))
    _write_rows(output / "gradient_checks.csv", ("architecture", "checked_parameters", "max_error"), rows)


def _pilot(job: tuple[Path, Experiment, float]) -> tuple[str, str, float, int, int, float]:
    data_dir, experiment, rate = job
    dataset = _training_data(data_dir)
    training, validation = train_validation_indices(len(dataset))
    if len(training) < PILOT_IMAGES:
        raise ValueError(f"expected at least {PILOT_IMAGES} training images")
    random.Random(DEFAULT_SEED).shuffle(training)
    training = training[:PILOT_IMAGES]
    runner = _classifier(dataset, experiment)
    for start in range(0, len(training), BATCH_SIZE):
        runner.step(training[start : start + BATCH_SIZE], rate)
    loss, correct = runner.evaluate(validation)
    if not math.isfinite(loss):
        correct = 0
    print(f"Pilot {experiment.name}, lr={rate:g}, validation accuracy={correct / len(validation):.2%}", flush=True)
    return experiment.name, experiment.architecture, rate, correct, len(validation), loss


def _select_rates(rows: list[tuple]) -> dict[str, float]:
    scores = {}
    for _, architecture, rate, correct, validation_size, _ in rows:
        scores.setdefault((architecture, rate), []).append(correct / validation_size)
    return {
        architecture: max(
            rates, key=lambda rate: (
                sum(scores[architecture, rate]) / len(scores[architecture, rate]), -rate,
            )
        )
        for architecture, rates in LEARNING_RATES.items()
    }


def _check_small_subset(data_dir: Path, rates: dict[str, float], output: Path) -> None:
    dataset = _training_data(data_dir)
    samples = balanced_training_indices(dataset)
    rows = []
    for experiment in EXPERIMENTS:
        if not experiment.momentum:
            continue
        runner = _classifier(dataset, experiment, batch_size=10)
        initial_loss, _ = runner.evaluate(samples)
        rng = random.Random(DEFAULT_SEED)
        order = list(samples)
        for epoch in range(1, 301):
            rng.shuffle(order)
            for start in range(0, len(order), 10):
                runner.step(order[start : start + 10], rates[experiment.architecture])
            loss, correct = runner.evaluate(samples)
            if correct >= MIN_CORRECT and loss < initial_loss:
                break
        else:
            raise ValueError(f"{experiment.name} small subset fitted {correct}/{len(samples)} after 300 epochs")
        print(f"{experiment.name} small subset passed at {epoch} epochs, {correct}/{len(samples)} correct", flush=True)
        rows.append((experiment.name, len(samples), epoch, correct, initial_loss, loss))
    _write_rows(
        output / "small_subset.csv",
        ("experiment", "images", "epochs", "correct", "initial_loss", "final_loss"),
        rows,
    )


def _fit(job: tuple[Path, Path, Experiment, float]) -> None:
    data_dir, output, experiment, rate = job
    runner = _classifier(_training_data(data_dir), experiment)
    options = argparse.Namespace(
        output_dir=output / experiment.name, data_dir=data_dir, epochs=EPOCHS,
        batch_size=BATCH_SIZE, learning_rate=rate,
    )
    configuration = {
        "experiment": experiment.name,
        "architecture": ARCHITECTURES[experiment.architecture],
        "output_activation": "sigmoid" if experiment.loss == "half_squared_error" else "softmax",
        "loss": experiment.loss,
        "label_smoothing": experiment.smoothing,
        "optimizer": "momentum_sgd" if experiment.momentum else "sgd",
        "momentum": experiment.momentum,
        "momentum_convention": "v = mu*v + (1-mu)*g, w -= learning_rate*v" if experiment.momentum else "",
        "parameter_count": sum(p.size for p in runner.model.parameters.values()),
        "numpy_version": np.__version__,
        "openblas_threads": os.environ["OPENBLAS_NUM_THREADS"],
    }
    train_full(runner, options, experiment.name, configuration)


def _read_run(path: Path) -> tuple[dict, dict, list[dict]]:
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    with gzip.open(path / "best_model.json.gz", "rt", encoding="utf-8") as stream:
        checkpoint = json.load(stream)
    with (path / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        epochs = list(csv.DictReader(stream))
    if [int(row["epoch"]) for row in epochs] != list(range(1, EPOCHS + 1)):
        raise ValueError(f"incomplete run at {path}")
    best_epoch = max(epochs, key=lambda row: (
        float(row["validation_accuracy"]), -float(row["validation_loss"]),
    ))
    if int(best_epoch["epoch"]) != checkpoint["epoch"]:
        raise ValueError(f"best epoch does not match checkpoint at {path}")
    return config, checkpoint, epochs


def _compare(data_dir: Path, output: Path) -> None:
    training = _training_data(data_dir)
    _, validation = train_validation_indices(len(training))
    selected = []
    for experiment in EXPERIMENTS:
        config, checkpoint, epochs = _read_run(output / experiment.name)
        runner = _classifier(training, experiment)
        load_model_state(runner.model, checkpoint["model"])
        loss, correct = runner.evaluate(validation)
        if correct / len(validation) != checkpoint["validation_accuracy"] or not math.isclose(
            loss, checkpoint["validation_loss"], rel_tol=1e-12, abs_tol=1e-12,
        ):
            raise ValueError(f"checkpoint validation mismatch for {experiment.name}")
        selected.append((experiment, config, checkpoint, epochs))
    print("All ten best checkpoints passed validation reload", flush=True)

    dataset = load_mnist(data_dir, "test")
    indices = list(range(len(dataset)))
    predictions = {}
    summaries = {}
    for experiment, config, checkpoint, epochs in selected:
        runner = _classifier(dataset, experiment)
        load_model_state(runner.model, checkpoint["model"])
        test_loss, test_correct, test_predictions = runner.measure(indices)
        predictions[experiment.name] = test_predictions
        elapsed = 0.0
        first_95 = ""
        seconds_to_95 = ""
        for epoch in epochs:
            elapsed += float(epoch["seconds"])
            if not first_95 and float(epoch["validation_accuracy"]) >= 0.95:
                first_95 = int(epoch["epoch"])
                seconds_to_95 = round(elapsed, 3)
        summaries[experiment.name] = {
            "experiment": experiment.name,
            "architecture": experiment.architecture,
            "parameters": config["parameter_count"],
            "loss": experiment.loss,
            "label_smoothing": experiment.smoothing,
            "momentum": experiment.momentum,
            "learning_rate": config["learning_rate"],
            "best_epoch": checkpoint["epoch"],
            "validation_accuracy": checkpoint["validation_accuracy"],
            "test_accuracy": test_correct / len(dataset),
            "test_correct": test_correct,
            "test_images": len(dataset),
            "test_loss": test_loss,
            "seconds": round(elapsed, 3),
            "first_validation_epoch_at_95": first_95,
            "seconds_to_95": seconds_to_95,
        }
        print(f"Test {experiment.name}: {test_correct}/{len(dataset)}", flush=True)

    fields = tuple(next(iter(summaries.values())))
    _write_rows(output / "summary.csv", fields, (row.values() for row in summaries.values()))
    _write_rows(
        output / "test_predictions.csv", ("index", "label", *predictions),
        zip(indices, dataset.labels, *predictions.values()),
    )
    comparison_pairs = [
        (effect, f"{architecture}_{before}", f"{architecture}_{after}")
        for architecture in ("mlp", "cnn")
        for effect, before, after in (
            ("output_and_loss", "baseline", "ce"),
            ("label_smoothing", "ce", "smoothed_ce"),
            ("momentum", "smoothed_ce", "smoothed_ce_momentum"),
        )
    ]
    comparison_pairs.extend(
        ("architecture", "cnn_smoothed_ce_momentum", f"{model}_smoothed_ce_momentum")
        for model in ("mlp", "lstm", "vit")
    )
    _write_rows(
        output / "comparisons.csv",
        ("effect", "before", "after", "validation_gain_pp", "test_gain_pp"),
        (
            (effect, before, after, *(
                round(100.0 * (summaries[after][metric] - summaries[before][metric]), 2)
                for metric in ("validation_accuracy", "test_accuracy")
            ))
            for effect, before, after in comparison_pairs
        ),
    )

    architecture_predictions = {
        name: predictions[f"{name}_smoothed_ce_momentum"] for name in MODELS
    }
    labels = np.frombuffer(dataset.labels, dtype=np.uint8)
    correct_counts = sum(predicted == labels for predicted in architecture_predictions.values())
    example_indices = sorted(
        (i for i in indices if 0 < correct_counts[i] < len(MODELS)),
        key=lambda i: (abs(int(correct_counts[i]) - 2), i),
    )
    positions = []
    seen_labels = set()
    for index in example_indices:
        label = dataset.labels[index]
        if label in seen_labels:
            continue
        row, column = divmod(len(positions), EXAMPLES_PER_ROW)
        positions.append((row, column, index))
        seen_labels.add(label)
        if len(positions) == 2 * EXAMPLES_PER_ROW:
            break
    _write_rows(
        output / "architecture_examples.csv",
        ("row", "column", "index", "label", *architecture_predictions),
        (
            (row + 1, column + 1, index, dataset.labels[index],
             *(predicted[index] for predicted in architecture_predictions.values()))
            for row, column, index in positions
        ),
    )
    write_image_grid(output / "architecture_examples.png", dataset, positions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    options = parser.parse_args()
    if options.jobs < 1:
        parser.error("--jobs must be positive")
    output = options.output_dir
    output.mkdir(parents=True, exist_ok=False)
    _gradient_checks(output)
    with ProcessPoolExecutor(max_workers=options.jobs) as workers:
        pilot_rows = list(workers.map(_pilot, (
            (options.data_dir, experiment, rate)
            for experiment in EXPERIMENTS
            for rate in LEARNING_RATES[experiment.architecture]
        )))
        rates = _select_rates(pilot_rows)
        _write_rows(
            output / "pilot_metrics.csv",
            ("experiment", "architecture", "learning_rate", "validation_correct",
             "validation_images", "validation_loss", "selected_rate"),
            ((*row, int(row[2] == rates[row[1]])) for row in pilot_rows),
        )
        _check_small_subset(options.data_dir, rates, output)
        print(f"Selected learning rates {rates}", flush=True)
        list(workers.map(_fit, (
            (options.data_dir, output, experiment, rates[experiment.architecture])
            for experiment in EXPERIMENTS
        )))
    _compare(options.data_dir, output)


if __name__ == "__main__":
    main()
