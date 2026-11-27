"""Two-layer multilayer perceptron with explicit sigmoid backpropagation."""

import math
import random
from collections.abc import Iterable
from dataclasses import asdict, dataclass


Sample = tuple[list[float], list[float]]
BASELINE_HIDDEN_SIZE = 32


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


def _activate(layer: LayerParameters, inputs: list[tuple[int, float]]) -> list[float]:
    return [
        _sigmoid(bias + sum(row[index] * value for index, value in inputs))
        for row, bias in zip(layer.weights, layer.biases)
    ]


def _zero_gradients(layer: LayerParameters) -> LayerParameters:
    return LayerParameters([[0.0] * len(row) for row in layer.weights], [0.0] * len(layer.biases))


def _accumulate(
    gradient: LayerParameters, previous: list[tuple[int, float]], delta: list[float]
) -> None:
    for neuron, error in enumerate(delta):
        gradient.biases[neuron] += error
        row = gradient.weights[neuron]
        for index, value in previous:
            row[index] += error * value


def _sample_metrics(output: list[float], target: list[float]) -> tuple[float, bool]:
    if len(output) != len(target):
        raise ValueError(f"expected {len(output)} target values")
    loss = 0.5 * sum((value - expected) ** 2 for value, expected in zip(output, target))
    predicted = max(range(len(output)), key=output.__getitem__)
    return loss, target[predicted] == 1.0


class MLP:
    def __init__(self, input_size: int, hidden_size: int, output_size: int, seed: int):
        if min(input_size, hidden_size, output_size) < 1:
            raise ValueError("layer sizes must be positive")
        rng = random.Random(seed)
        self.input_size = input_size
        self.output_size = output_size
        self.hidden = _initialize_layer(input_size, hidden_size, rng)
        self.output = _initialize_layer(hidden_size, output_size, rng)

    def _active_inputs(self, inputs: list[float]) -> list[tuple[int, float]]:
        """Keep original pixel indices and omit zero-valued contributions."""
        if len(inputs) != self.input_size:
            raise ValueError(f"expected {self.input_size} input values")
        return [(index, value) for index, value in enumerate(inputs) if value != 0.0]

    def _activations(
        self, inputs: list[tuple[int, float]]
    ) -> tuple[list[tuple[int, float]], list[float]]:
        hidden = _activate(self.hidden, inputs)
        hidden_features = list(enumerate(hidden))
        return hidden_features, _activate(self.output, hidden_features)

    def forward(self, inputs: list[float]) -> list[float]:
        return self._activations(self._active_inputs(inputs))[1]

    def evaluate(self, samples: Iterable[Sample]) -> tuple[float, int]:
        """Return mean half squared error and number of correct predictions."""
        total_loss = 0.0
        correct = 0
        count = 0
        for count, (inputs, target) in enumerate(samples, start=1):
            loss, is_correct = _sample_metrics(self.forward(inputs), target)
            total_loss += loss
            correct += is_correct
        if count == 0:
            raise ValueError("evaluation needs at least one sample")
        return total_loss / count, correct

    def gradients(self, batch: list[Sample]) -> tuple[LayerParameters, LayerParameters]:
        """Return derivatives of the mean half squared error over the batch."""
        gradients, _, _ = self._backpropagate(batch)
        return gradients

    def _backpropagate(
        self, batch: list[Sample]
    ) -> tuple[tuple[LayerParameters, LayerParameters], float, int]:
        if not batch:
            raise ValueError("the batch must contain at least one sample")
        hidden_gradient = _zero_gradients(self.hidden)
        output_gradient = _zero_gradients(self.output)
        inverse_batch_size = 1.0 / len(batch)
        total_loss = 0.0
        correct = 0

        for inputs, target in batch:
            input_features = self._active_inputs(inputs)
            hidden_features, output = self._activations(input_features)
            loss, is_correct = _sample_metrics(output, target)
            total_loss += loss
            correct += is_correct
            output_delta = [
                (value - expected) * value * (1.0 - value) * inverse_batch_size
                for value, expected in zip(output, target)
            ]
            hidden_delta = [
                value * (1.0 - value) * sum(
                    row[neuron] * delta for row, delta in zip(self.output.weights, output_delta)
                )
                for neuron, value in hidden_features
            ]
            _accumulate(output_gradient, hidden_features, output_delta)
            _accumulate(hidden_gradient, input_features, hidden_delta)

        return (hidden_gradient, output_gradient), total_loss, correct

    def step(self, batch: list[Sample], learning_rate: float) -> tuple[float, int]:
        """Update parameters and return the batch loss sum and correct count before the update."""
        gradients, total_loss, correct = self._backpropagate(batch)
        for layer, gradient in zip((self.hidden, self.output), gradients):
            for values, derivatives in zip(layer.vectors(), gradient.vectors()):
                for index, derivative in enumerate(derivatives):
                    values[index] -= learning_rate * derivative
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
