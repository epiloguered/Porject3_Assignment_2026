"""Train the CNN on the full MNIST training split and select by validation accuracy."""

import argparse

from cnn import BASELINE_FILTERS, KERNEL_SIZE, POOL_SIZE, CNN
from full_training import SequentialBatches, full_training_main, train_full, training_parser
from mnist_data import CLASS_COUNT, DEFAULT_SEED, load_mnist
from parallel_cnn import ParallelCNN


def _run(options: argparse.Namespace) -> None:
    if options.workers < 1:
        raise ValueError("--workers must be positive")
    dataset = load_mnist(options.data_dir, "train")
    filters = BASELINE_FILTERS
    model = CNN(dataset.rows, dataset.columns, filters, CLASS_COUNT, DEFAULT_SEED)
    input_shape = (1, dataset.rows, dataset.columns)
    convolution_shape = (filters, dataset.rows - KERNEL_SIZE + 1, dataset.columns - KERNEL_SIZE + 1)
    pool_shape = (filters, model.pool_rows, model.pool_columns)
    config = {
        "architecture": (input_shape, convolution_shape, pool_shape, CLASS_COUNT),
        "activation": {"convolution": "relu", "output": "sigmoid"},
        "convolution": {"kernel": KERNEL_SIZE, "stride": 1, "padding": 0},
        "max_pooling": {"window": POOL_SIZE, "stride": POOL_SIZE},
        "workers": options.workers,
    }
    description = f"CNN {input_shape} -> {convolution_shape} -> {pool_shape} -> {CLASS_COUNT}"
    print(f"Workers per batch: {options.workers}")
    if options.workers == 1:
        train_full(SequentialBatches(dataset, model), options, description, config)
        return
    with ParallelCNN(dataset, model, options.workers) as batches:
        train_full(batches, options, description, config)


def main() -> None:
    parser = training_parser(__doc__, learning_rate=0.2)
    parser.add_argument("--workers", type=int, default=8)
    full_training_main(parser, _run)


if __name__ == "__main__":
    main()
