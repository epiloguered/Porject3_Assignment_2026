"""Two-layer multilayer perceptron with explicit sigmoid backpropagation."""

import math
import random
from dataclasses import dataclass


Sample = tuple[list[float], list[float]]


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


@dataclass
class LayerParameters:
    weights: list[list[float]]
    biases: list[float]

    def vectors(self) -> list[list[float]]:
        return [*self.weights, self.biases]


def _initialize_layer(inputs: int, outputs: int, rng: random.Random) -> LayerParameters:
    limit = math.sqrt(6.0 / (inputs + outputs))
    weights = [[rng.uniform(-limit, limit) for _ in range(inputs)] for _ in range(outputs)]
    return LayerParameters(weights, [0.0] * outputs)


def _activate(layer: LayerParameters, inputs: list[float]) -> list[float]:
    return [
        _sigmoid(bias + sum(weight * value for weight, value in zip(row, inputs)))
        for row, bias in zip(layer.weights, layer.biases)
    ]


def _zero_gradients(layer: LayerParameters) -> LayerParameters:
    return LayerParameters([[0.0] * len(row) for row in layer.weights], [0.0] * len(layer.biases))


def _accumulate(
    gradient: LayerParameters, previous: list[float], delta: list[float]
) -> None:
    for neuron, error in enumerate(delta):
        gradient.biases[neuron] += error
        row = gradient.weights[neuron]
        for index, value in enumerate(previous):
            row[index] += error * value


class MLP:
    def __init__(self, input_size: int, hidden_size: int, output_size: int, seed: int):
        if min(input_size, hidden_size, output_size) < 1:
            raise ValueError("layer sizes must be positive")
        rng = random.Random(seed)
        self.input_size = input_size
        self.output_size = output_size
        self.hidden = _initialize_layer(input_size, hidden_size, rng)
        self.output = _initialize_layer(hidden_size, output_size, rng)

    def _activations(self, inputs: list[float]) -> tuple[list[float], list[float]]:
        if len(inputs) != self.input_size:
            raise ValueError(f"expected {self.input_size} input values")
        hidden = _activate(self.hidden, inputs)
        return hidden, _activate(self.output, hidden)

    def forward(self, inputs: list[float]) -> list[float]:
        return self._activations(inputs)[1]

    def gradients(self, batch: list[Sample]) -> tuple[LayerParameters, LayerParameters]:
        """Return derivatives of the mean half squared error over the batch."""
        if not batch:
            raise ValueError("the batch must contain at least one sample")
        hidden_gradient = _zero_gradients(self.hidden)
        output_gradient = _zero_gradients(self.output)
        inverse_batch_size = 1.0 / len(batch)

        for inputs, target in batch:
            if len(target) != self.output_size:
                raise ValueError(f"expected {self.output_size} target values")
            hidden, output = self._activations(inputs)
            output_delta = [
                (value - expected) * value * (1.0 - value) * inverse_batch_size
                for value, expected in zip(output, target)
            ]
            hidden_delta = [
                value * (1.0 - value) * sum(
                    row[neuron] * delta for row, delta in zip(self.output.weights, output_delta)
                )
                for neuron, value in enumerate(hidden)
            ]
            _accumulate(output_gradient, hidden, output_delta)
            _accumulate(hidden_gradient, inputs, hidden_delta)

        return hidden_gradient, output_gradient

    def step(self, batch: list[Sample], learning_rate: float) -> None:
        gradients = self.gradients(batch)
        for layer, gradient in zip((self.hidden, self.output), gradients):
            for values, derivatives in zip(layer.vectors(), gradient.vectors()):
                for index, derivative in enumerate(derivatives):
                    values[index] -= learning_rate * derivative
