"""Two-layer multilayer perceptron with explicit sigmoid backpropagation."""

import random
from collections.abc import Iterable
from dataclasses import asdict

from network import (
    LayerParameters,
    Sample,
    accumulate_gradient,
    evaluate,
    initialize_dense,
    output_deltas,
    sample_metrics,
    sigmoid_layer,
)

BASELINE_HIDDEN_SIZE = 32


class MLP:
    def __init__(self, input_size: int, hidden_size: int, output_size: int, seed: int):
        if min(input_size, hidden_size, output_size) < 1:
            raise ValueError("layer sizes must be positive")
        rng = random.Random(seed)
        self.input_size = input_size
        self.output_size = output_size
        self.hidden = initialize_dense(input_size, hidden_size, rng)
        self.output = initialize_dense(hidden_size, output_size, rng)

    def _active_inputs(self, inputs: list[float]) -> list[tuple[int, float]]:
        """Keep original pixel indices and omit zero-valued contributions."""
        if len(inputs) != self.input_size:
            raise ValueError(f"expected {self.input_size} input values")
        return [(index, value) for index, value in enumerate(inputs) if value != 0.0]

    def _activations(
        self, inputs: list[tuple[int, float]]
    ) -> tuple[list[tuple[int, float]], list[float]]:
        hidden = sigmoid_layer(self.hidden, inputs)
        hidden_features = list(enumerate(hidden))
        return hidden_features, sigmoid_layer(self.output, hidden_features)

    def forward(self, inputs: list[float]) -> list[float]:
        return self._activations(self._active_inputs(inputs))[1]

    def evaluate(self, samples: Iterable[Sample]) -> tuple[float, int]:
        """Return mean half squared error and number of correct predictions."""
        return evaluate(self.forward, samples)

    def gradients(self, batch: list[Sample]) -> tuple[LayerParameters, LayerParameters]:
        """Return derivatives of the mean half squared error over the batch."""
        gradients, _, _ = self._backpropagate(batch)
        return gradients

    def _backpropagate(
        self, batch: list[Sample]
    ) -> tuple[tuple[LayerParameters, LayerParameters], float, int]:
        if not batch:
            raise ValueError("the batch must contain at least one sample")
        hidden_gradient = self.hidden.zeros_like()
        output_gradient = self.output.zeros_like()
        inverse_batch_size = 1.0 / len(batch)
        total_loss = 0.0
        correct = 0

        for inputs, target in batch:
            input_features = self._active_inputs(inputs)
            hidden_features, output = self._activations(input_features)
            loss, is_correct = sample_metrics(output, target)
            total_loss += loss
            correct += is_correct
            output_delta = output_deltas(output, target, inverse_batch_size)
            hidden_delta = [
                value * (1.0 - value) * sum(
                    row[neuron] * delta for row, delta in zip(self.output.weights, output_delta)
                )
                for neuron, value in hidden_features
            ]
            accumulate_gradient(output_gradient, hidden_features, output_delta)
            accumulate_gradient(hidden_gradient, input_features, hidden_delta)

        return (hidden_gradient, output_gradient), total_loss, correct

    def step(self, batch: list[Sample], learning_rate: float) -> tuple[float, int]:
        """Update parameters and return the batch loss sum and correct count before the update."""
        gradients, total_loss, correct = self._backpropagate(batch)
        for layer, gradient in zip((self.hidden, self.output), gradients):
            layer.apply_gradient(gradient, learning_rate)
        return total_loss, correct

    def state_dict(self) -> dict:
        return {
            "architecture": [self.input_size, len(self.hidden.biases), self.output_size],
            "hidden": asdict(self.hidden),
            "output": asdict(self.output),
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "MLP":
        model = cls(*state["architecture"], seed=0)
        for name, layer in (("hidden", model.hidden), ("output", model.output)):
            weights = state[name]["weights"]
            biases = state[name]["biases"]
            if len(weights) != len(layer.weights) or len(biases) != len(layer.biases):
                raise ValueError(f"{name} parameter count disagrees with the architecture")
            if any(len(row) != len(expected) for row, expected in zip(weights, layer.weights)):
                raise ValueError(f"{name} weight row length disagrees with the architecture")
            layer.weights = [list(row) for row in weights]
            layer.biases = list(biases)
        return model
