"""Valid 3x3 convolution, ReLU, max pooling, and a sigmoid classifier."""

import math
import random
from collections.abc import Iterable
from dataclasses import asdict
from typing import Optional

from network import (
    LayerParameters,
    Sample,
    accumulate_gradient,
    evaluate,
    initialize_dense,
    output_deltas,
    sample_metrics,
    sigmoid_layer,
    sparse_dot,
)


KERNEL_SIZE = 3
POOL_SIZE = 2
BASELINE_FILTERS = 8
Patch = tuple[tuple[int, float], ...]


class CNN:
    def __init__(self, rows: int, columns: int, filters: int, output_size: int, seed: int):
        if min(rows, columns) < KERNEL_SIZE + POOL_SIZE - 1:
            raise ValueError("image is too small for valid convolution and pooling")
        if min(filters, output_size) < 1:
            raise ValueError("filter and output counts must be positive")

        self.image_shape = (rows, columns)
        self.input_size = rows * columns
        self.pool_rows = (rows - KERNEL_SIZE + 1) // POOL_SIZE
        self.pool_columns = (columns - KERNEL_SIZE + 1) // POOL_SIZE
        self.pool_area = self.pool_rows * self.pool_columns
        kernel_area = KERNEL_SIZE * KERNEL_SIZE
        rng = random.Random(seed)
        limit = math.sqrt(6.0 / kernel_area)
        kernels = [[rng.uniform(-limit, limit) for _ in range(kernel_area)] for _ in range(filters)]
        self.convolution = LayerParameters(kernels, [0.0] * filters)
        self.output = initialize_dense(filters * self.pool_area, output_size, rng)

        # Each pooling window covers four convolution positions in row-major order.
        kernel_offsets = [r * columns + c for r in range(KERNEL_SIZE) for c in range(KERNEL_SIZE)]
        pool_offsets = [r * columns + c for r in range(POOL_SIZE) for c in range(POOL_SIZE)]
        origins = (
            (r * columns + c) * POOL_SIZE
            for r in range(self.pool_rows)
            for c in range(self.pool_columns)
        )
        self._window_indices = [
            [
                tuple(origin + pool_offset + kernel_offset for kernel_offset in kernel_offsets)
                for pool_offset in pool_offsets
            ]
            for origin in origins
        ]

    def _window_patches(self, pixels: list[float]) -> list[list[Patch]]:
        if len(pixels) != self.input_size:
            raise ValueError(f"expected {self.input_size} input pixels")
        return [
            [
                tuple(
                    (kernel_index, pixels[pixel_index])
                    for kernel_index, pixel_index in enumerate(indices)
                    if pixels[pixel_index] != 0.0
                )
                for indices in window
            ]
            for window in self._window_indices
        ]

    def _pool(self, windows: list[list[Patch]]) -> tuple[list[tuple[int, float]], list[Patch]]:
        features = []
        winners = []
        kernels = zip(self.convolution.weights, self.convolution.biases)
        for channel, (kernel, bias) in enumerate(kernels):
            first_index = channel * self.pool_area
            for index, patches in enumerate(windows):
                best = 0.0
                winner = None
                for patch in patches:
                    response = bias + sparse_dot(kernel, patch)
                    if response > best:
                        best = response
                        winner = patch
                if winner is not None:
                    features.append((first_index + index, best))
                    winners.append(winner)
        return features, winners

    def _activations(
        self, pixels: list[float]
    ) -> tuple[list[tuple[int, float]], list[Patch], list[float]]:
        pooled, winners = self._pool(self._window_patches(pixels))
        return pooled, winners, sigmoid_layer(self.output, pooled)

    def forward(self, pixels: list[float]) -> list[float]:
        return self._activations(pixels)[2]

    def evaluate(self, samples: Iterable[Sample]) -> tuple[float, int]:
        return evaluate(self.forward, samples)

    def gradients(self, batch: list[Sample]) -> tuple[LayerParameters, LayerParameters]:
        gradients, _, _ = self.batch_gradients(batch)
        return gradients

    def batch_gradients(
        self, batch: list[Sample], *, normalization_count: Optional[int] = None
    ) -> tuple[tuple[LayerParameters, LayerParameters], float, int]:
        """Return gradients, loss sum and correct count for a batch or a part of one."""
        if not batch:
            raise ValueError("the batch must contain at least one sample")
        normalization_count = len(batch) if normalization_count is None else normalization_count
        if normalization_count < len(batch):
            raise ValueError("the normalization count must cover the current samples")
        conv_gradient = self.convolution.zeros_like()
        output_gradient = self.output.zeros_like()
        scale = 1.0 / normalization_count
        total_loss = 0.0
        correct = 0

        for pixels, target in batch:
            pooled, winners, prediction = self._activations(pixels)
            loss, is_correct = sample_metrics(prediction, target)
            total_loss += loss
            correct += is_correct
            deltas = output_deltas(prediction, target, scale)
            accumulate_gradient(output_gradient, pooled, deltas)

            connections = list(zip(self.output.weights, deltas))
            # A positive pool winner is the only convolution response receiving each error.
            for (feature_index, _), patch in zip(pooled, winners):
                error = sum(row[feature_index] * delta for row, delta in connections)
                channel = feature_index // self.pool_area
                conv_gradient.biases[channel] += error
                kernel_gradient = conv_gradient.weights[channel]
                for index, pixel in patch:
                    kernel_gradient[index] += error * pixel

        return (conv_gradient, output_gradient), total_loss, correct

    def step(self, batch: list[Sample], learning_rate: float) -> tuple[float, int]:
        """Update parameters and return the batch loss sum and correct count before the update."""
        gradients, total_loss, correct = self.batch_gradients(batch)
        for layer, gradient in zip((self.convolution, self.output), gradients):
            layer.apply_gradient(gradient, learning_rate)
        return total_loss, correct

    def state_dict(self) -> dict:
        return {
            "image_shape": self.image_shape,
            "filters": len(self.convolution.biases),
            "output_size": len(self.output.biases),
            "convolution": asdict(self.convolution),
            "output": asdict(self.output),
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "CNN":
        model = cls(*state["image_shape"], state["filters"], state["output_size"], seed=0)
        model.convolution.load_state(state["convolution"], "convolution")
        model.output.load_state(state["output"], "output")
        return model
