"""Check CNN spatial operations and gradients, then fit the shared MNIST subset."""

import random

from cnn import BASELINE_FILTERS, CNN
from mnist_data import CLASS_COUNT, DEFAULT_SEED
from network import Sample, sparse_dot
from small_sample import SAMPLES_PER_CLASS, check_gradients, fit_subset, small_sample_main


def _check_spatial_operations() -> None:
    model = CNN(4, 4, filters=1, output_size=1, seed=DEFAULT_SEED)
    pixels = [
        0.0, 1.0, 0.0, 1.0,
        2.0, 3.0, 1.0, 4.0,
        0.0, 5.0, 2.0, 1.0,
        2.0, 3.0, 8.0, 1.0,
    ]
    kernel = [1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 2.0]
    bias = -1.0
    model.convolution.weights[0] = kernel
    model.convolution.biases[0] = bias
    windows = model._window_patches(pixels)
    responses = [bias + sparse_dot(kernel, patch) for patch in windows[0]]
    if responses != [0.0, 1.0, 12.0, 2.0]:
        raise ValueError(f"unexpected convolution responses: {responses}")
    if model._pool(windows) != ([(0, 12.0)], [windows[0][2]]):
        raise ValueError("max pooling chose the wrong response")

    model.convolution.biases[0] = -20.0
    if model._pool(windows) != ([], []):
        raise ValueError("ReLU should zero a window with all negative responses")

    model.convolution.weights[0] = [0.0] * len(kernel)
    model.convolution.biases[0] = 1.0
    if model._pool(windows) != ([(0, 1.0)], [windows[0][0]]):
        raise ValueError("max pooling should select the first position on a tie")


def _check_cnn_gradients() -> tuple[int, float]:
    model = CNN(6, 6, BASELINE_FILTERS, output_size=3, seed=DEFAULT_SEED)
    rng = random.Random(DEFAULT_SEED + 1)
    # Continuous inputs avoid ties in max pooling and exact zeros at the ReLU kink.
    samples = [
        ([rng.uniform(-1.0, 1.0) for _ in range(36)], [float(i == digit) for i in range(3)])
        for digit in range(3)
    ]
    return check_gradients(model, samples, ("conv", model.convolution), ("output", model.output))


def _run(samples: list[Sample], epochs: int, batch_size: int, learning_rate: float) -> bool:
    _check_spatial_operations()
    print("Convolution, ReLU and max pooling checks passed")
    checked, max_error = _check_cnn_gradients()
    print(f"Gradient check passed: {checked} parameters, max absolute error={max_error:.3e}")

    model = CNN(28, 28, BASELINE_FILTERS, CLASS_COUNT, DEFAULT_SEED)
    print(
        f"CNN 28x28 -> {BASELINE_FILTERS}x26x26 -> {BASELINE_FILTERS}x13x13 -> {CLASS_COUNT}, "
        f"seed={DEFAULT_SEED}"
    )
    print(f"Training subset: {len(samples)} images ({SAMPLES_PER_CLASS} per digit)")
    print(f"Epochs={epochs}, batch size={batch_size}, learning rate={learning_rate:g}")
    passed, update_seconds = fit_subset(model, samples, epochs, batch_size, learning_rate)
    print(f"Mean batch update time: {1000.0 * update_seconds:.2f} ms")
    return passed


def main() -> int:
    return small_sample_main(__doc__, _run, learning_rate=0.2)


if __name__ == "__main__":
    raise SystemExit(main())
