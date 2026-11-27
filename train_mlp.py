"""Check MLP gradients and fit a fixed set of 50 MNIST training images."""

import argparse
import math
import random
import zlib
from pathlib import Path

from mlp import MLP, Sample
from mnist_data import DEFAULT_DATA_DIR, DEFAULT_SEED, load_mnist, train_validation_indices


CLASS_COUNT = 10
SAMPLES_PER_CLASS = 5
HIDDEN_SIZE = 32
MIN_CORRECT = 48
GRADIENT_STEP = 1e-5


def _load_samples(data_dir: Path) -> list[Sample]:
    dataset = load_mnist(data_dir)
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

    samples = []
    for label, group in enumerate(groups):
        for index in group:
            pixels = [pixel / 255.0 for pixel in dataset.image(index)]
            target = [0.0] * CLASS_COUNT
            target[label] = 1.0
            samples.append((pixels, target))
    return samples


def _measure(model: MLP, samples: list[Sample]) -> tuple[float, int]:
    total_loss = 0.0
    correct = 0
    for inputs, target in samples:
        output = model.forward(inputs)
        total_loss += 0.5 * sum((value - expected) ** 2 for value, expected in zip(output, target))
        predicted = max(range(len(output)), key=output.__getitem__)
        correct += target[predicted] == 1.0
    return total_loss / len(samples), correct


def _numerical_gradient(
    model: MLP, samples: list[Sample], values: list[float], index: int
) -> float:
    original = values[index]
    try:
        values[index] = original + GRADIENT_STEP
        plus, _ = _measure(model, samples)
        values[index] = original - GRADIENT_STEP
        minus, _ = _measure(model, samples)
    finally:
        values[index] = original
    return (plus - minus) / (2.0 * GRADIENT_STEP)


def _check_gradients(model: MLP, samples: list[Sample]) -> tuple[int, float]:
    count = 0
    max_error = 0.0
    for name, layer, gradient in zip(
        ("hidden", "output"), (model.hidden, model.output), model.gradients(samples)
    ):
        checks = []
        for neuron in (0, len(layer.biases) // 2, len(layer.biases) - 1):
            weight_gradients = gradient.weights[neuron]
            # Pick an active connection to avoid checking a zero-valued image border.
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


def _run(samples: list[Sample], epochs: int, batch_size: int, learning_rate: float) -> bool:
    input_size = len(samples[0][0])
    model = MLP(input_size, HIDDEN_SIZE, CLASS_COUNT, DEFAULT_SEED)
    print(f"MLP {input_size} -> {HIDDEN_SIZE} -> {CLASS_COUNT}, seed={DEFAULT_SEED}")
    print(f"Training subset: {len(samples)} images ({SAMPLES_PER_CLASS} per digit)")
    print(f"Epochs={epochs}, batch size={batch_size}, learning rate={learning_rate:g}")

    checked, max_error = _check_gradients(model, samples[::SAMPLES_PER_CLASS])
    print(f"Gradient check passed: {checked} parameters, max absolute error={max_error:.3e}")

    loss, correct = _measure(model, samples)
    initial_loss = loss
    print(f"Epoch 0: loss={loss:.6f}, correct={correct}/{len(samples)}")
    order = list(samples)
    rng = random.Random(DEFAULT_SEED)
    for epoch in range(1, epochs + 1):
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            model.step(order[start : start + batch_size], learning_rate)
        if epoch % 10 == 0 or epoch == epochs:
            loss, correct = _measure(model, samples)
            print(f"Epoch {epoch}: loss={loss:.6f}, correct={correct}/{len(samples)}")

    passed = correct >= MIN_CORRECT and loss < initial_loss
    status = "passed" if passed else "failed"
    print(f"Small-sample check {status}: target {MIN_CORRECT}/{len(samples)} and lower loss")
    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=0.8)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0.0:
        parser.error("--learning-rate must be finite and positive")

    try:
        samples = _load_samples(args.data_dir)
        return 0 if _run(samples, args.epochs, args.batch_size, args.learning_rate) else 1
    except (EOFError, OSError, ValueError, zlib.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
