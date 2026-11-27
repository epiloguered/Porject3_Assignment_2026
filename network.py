"""Shared parameter operations for the hand-written classifiers."""

import math
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass


Sample = tuple[list[float], list[float]]


@dataclass
class LayerParameters:
    weights: list[list[float]]
    biases: list[float]

    def vectors(self) -> list[list[float]]:
        return [*self.weights, self.biases]

    def zeros_like(self) -> "LayerParameters":
        return LayerParameters([[0.0] * len(row) for row in self.weights], [0.0] * len(self.biases))

    def apply_gradient(self, gradient: "LayerParameters", learning_rate: float) -> None:
        for values, derivatives in zip(self.vectors(), gradient.vectors()):
            for index, derivative in enumerate(derivatives):
                values[index] -= learning_rate * derivative

    def load_state(self, state: dict, name: str) -> None:
        weights = state["weights"]
        biases = state["biases"]
        if len(weights) != len(self.weights) or len(biases) != len(self.biases):
            raise ValueError(f"{name} parameter count disagrees with the architecture")
        if any(len(row) != len(expected) for row, expected in zip(weights, self.weights)):
            raise ValueError(f"{name} weight row length disagrees with the architecture")
        self.weights = [list(row) for row in weights]
        self.biases = list(biases)


def initialize_dense(inputs: int, outputs: int, rng: random.Random) -> LayerParameters:
    limit = math.sqrt(6.0 / (inputs + outputs))
    weights = [[rng.uniform(-limit, limit) for _ in range(inputs)] for _ in range(outputs)]
    return LayerParameters(weights, [0.0] * outputs)


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def sparse_dot(weights: list[float], inputs: Iterable[tuple[int, float]]) -> float:
    return sum(weights[index] * value for index, value in inputs)


def sigmoid_layer(layer: LayerParameters, inputs: list[tuple[int, float]]) -> list[float]:
    return [
        _sigmoid(bias + sparse_dot(row, inputs))
        for row, bias in zip(layer.weights, layer.biases)
    ]


def output_deltas(output: list[float], target: list[float], scale: float) -> list[float]:
    """Differentiate the scaled half squared error through a sigmoid output."""
    return [
        (value - expected) * value * (1.0 - value) * scale
        for value, expected in zip(output, target)
    ]


def accumulate_gradient(
    gradient: LayerParameters, previous: list[tuple[int, float]], delta: list[float]
) -> None:
    for neuron, error in enumerate(delta):
        gradient.biases[neuron] += error
        row = gradient.weights[neuron]
        for index, value in previous:
            row[index] += error * value


def sample_metrics(output: list[float], target: list[float]) -> tuple[float, bool]:
    if len(output) != len(target):
        raise ValueError(f"expected {len(output)} target values")
    loss = 0.5 * sum((value - expected) ** 2 for value, expected in zip(output, target))
    predicted = max(range(len(output)), key=output.__getitem__)
    return loss, target[predicted] == 1.0


def evaluate(
    forward: Callable[[list[float]], list[float]], samples: Iterable[Sample]
) -> tuple[float, int]:
    total_loss = 0.0
    correct = 0
    count = 0
    for count, (inputs, target) in enumerate(samples, start=1):
        loss, is_correct = sample_metrics(forward(inputs), target)
        total_loss += loss
        correct += is_correct
    if count == 0:
        raise ValueError("evaluation needs at least one sample")
    return total_loss / count, correct
