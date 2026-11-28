"""Shared MNIST subset, gradient checks, and training for the two small experiments."""

import argparse
import math
import random
import zlib
from collections.abc import Callable, Iterable
from pathlib import Path
from time import perf_counter
from typing import Protocol

from mnist_data import (
    CLASS_COUNT,
    DEFAULT_DATA_DIR,
    DEFAULT_SEED,
    MNISTDataset,
    load_mnist,
    train_validation_indices,
)
from network import LayerParameters, Sample


SAMPLES_PER_CLASS = 5
MIN_CORRECT = 48
GRADIENT_STEP = 1e-5


class Classifier(Protocol):
    def evaluate(self, samples: Iterable[Sample]) -> tuple[float, int]: ...

    def gradients(self, batch: list[Sample]) -> tuple[LayerParameters, LayerParameters]: ...

    def step(self, batch: list[Sample], learning_rate: float) -> tuple[float, int]: ...


def balanced_training_indices(dataset: MNISTDataset) -> list[int]:
    train_indices, _ = train_validation_indices(len(dataset))
    groups: list[list[int]] = [[] for _ in range(CLASS_COUNT)]
    for index in train_indices:
        group = groups[dataset.labels[index]]
        if len(group) < SAMPLES_PER_CLASS:
            group.append(index)
        if all(len(group) == SAMPLES_PER_CLASS for group in groups):
            break
    if any(len(group) != SAMPLES_PER_CLASS for group in groups):
        raise ValueError(f"the training split needs at least {SAMPLES_PER_CLASS} images per digit")

    return [index for group in groups for index in group]


def _load_samples(data_dir: Path) -> list[Sample]:
    dataset = load_mnist(data_dir)
    return [dataset.classification_sample(index) for index in balanced_training_indices(dataset)]


def _numerical_gradient(
    model: Classifier, samples: list[Sample], values: list[float], index: int
) -> float:
    original = values[index]
    try:
        values[index] = original + GRADIENT_STEP
        plus, _ = model.evaluate(samples)
        values[index] = original - GRADIENT_STEP
        minus, _ = model.evaluate(samples)
    finally:
        values[index] = original
    return (plus - minus) / (2.0 * GRADIENT_STEP)


def check_gradients(
    model: Classifier, samples: list[Sample], *layers: tuple[str, LayerParameters]
) -> tuple[int, float]:
    count = 0
    max_error = 0.0
    for (name, layer), gradient in zip(layers, model.gradients(samples)):
        checks = []
        for neuron in sorted({0, len(layer.biases) // 2, len(layer.biases) - 1}):
            weight_gradients = gradient.weights[neuron]
            # Check the most active connection in each selected weight row.
            index = max(range(len(weight_gradients)), key=lambda i: abs(weight_gradients[i]))
            checks.append(
                (f"weight[{neuron},{index}]", layer.weights[neuron], weight_gradients, index)
            )
            checks.append((f"bias[{neuron}]", layer.biases, gradient.biases, neuron))
        for parameter, values, derivatives, index in checks:
            numerical = _numerical_gradient(model, samples, values, index)
            analytic = derivatives[index]
            if not math.isclose(analytic, numerical, rel_tol=1e-4, abs_tol=1e-7):
                raise ValueError(
                    f"gradient check failed at {name}.{parameter}: {analytic} vs {numerical}"
                )
            max_error = max(max_error, abs(analytic - numerical))
            count += 1
    return count, max_error


def fit_subset(
    model: Classifier, samples: list[Sample], epochs: int, batch_size: int, learning_rate: float
) -> tuple[bool, float]:
    """Fit the shared subset and return whether it passed and mean update time per batch."""
    loss, correct = model.evaluate(samples)
    initial_loss = loss
    print(f"Epoch 0: loss={loss:.6f}, correct={correct}/{len(samples)}")
    order = list(samples)
    rng = random.Random(DEFAULT_SEED)
    total_update_seconds = 0.0
    batches = 0
    for epoch in range(1, epochs + 1):
        rng.shuffle(order)
        started_at = perf_counter()
        for start in range(0, len(order), batch_size):
            model.step(order[start : start + batch_size], learning_rate)
            batches += 1
        total_update_seconds += perf_counter() - started_at
        if epoch % 10 == 0 or epoch == epochs:
            loss, correct = model.evaluate(samples)
            print(f"Epoch {epoch}: loss={loss:.6f}, correct={correct}/{len(samples)}")

    passed = correct >= MIN_CORRECT and loss < initial_loss
    status = "passed" if passed else "failed"
    print(f"Small-sample check {status}: target {MIN_CORRECT}/{len(samples)} and lower loss")
    return passed, total_update_seconds / batches


def small_sample_main(
    description: str, run: Callable[[list[Sample], int, int, float], bool], learning_rate: float
) -> int:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=learning_rate)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0.0:
        parser.error("--learning-rate must be finite and positive")

    try:
        samples = _load_samples(args.data_dir)
        return 0 if run(samples, args.epochs, args.batch_size, args.learning_rate) else 1
    except (EOFError, OSError, ValueError, zlib.error) as error:
        parser.error(str(error))
