"""Check MLP gradients and fit a fixed set of 50 MNIST training images."""

from mlp import BASELINE_HIDDEN_SIZE, MLP
from mnist_data import CLASS_COUNT, DEFAULT_SEED
from network import Sample
from small_sample import SAMPLES_PER_CLASS, check_gradients, fit_subset, small_sample_main


def _run(samples: list[Sample], epochs: int, batch_size: int, learning_rate: float) -> bool:
    input_size = len(samples[0][0])
    model = MLP(input_size, BASELINE_HIDDEN_SIZE, CLASS_COUNT, DEFAULT_SEED)
    print(f"MLP {input_size} -> {BASELINE_HIDDEN_SIZE} -> {CLASS_COUNT}, seed={DEFAULT_SEED}")
    print(f"Training subset: {len(samples)} images ({SAMPLES_PER_CLASS} per digit)")
    print(f"Epochs={epochs}, batch size={batch_size}, learning rate={learning_rate:g}")

    checked, max_error = check_gradients(
        model, samples[::SAMPLES_PER_CLASS], ("hidden", model.hidden), ("output", model.output)
    )
    print(f"Gradient check passed: {checked} parameters, max absolute error={max_error:.3e}")
    passed, _ = fit_subset(model, samples, epochs, batch_size, learning_rate)
    return passed


def main() -> int:
    return small_sample_main(__doc__, _run, learning_rate=0.8)


if __name__ == "__main__":
    raise SystemExit(main())
