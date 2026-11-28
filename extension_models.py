"""Batched MLP/CNN and the explicit loss and SGD used in the extensions."""

from itertools import islice
from typing import Any, Protocol

import numpy as np

from cnn import BASELINE_FILTERS, CNN
from mlp import BASELINE_HIDDEN_SIZE, MLP
from mnist_data import CLASS_COUNT, MNISTDataset


Array = np.ndarray
Parameters = dict[str, Array]


class Model(Protocol):
    name: str
    parameters: Parameters

    def forward(self, pixels: Array) -> tuple[Array, Any]: ...

    def backward(self, output_gradient: Array, cache: Any) -> Parameters: ...


def sigmoid(values: Array) -> Array:
    exponential = np.exp(-np.abs(values))
    return np.where(values >= 0.0, 1.0, exponential) / (1.0 + exponential)


def softmax(values: Array) -> Array:
    exponentials = np.exp(values - values.max(axis=-1, keepdims=True))
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


def initialize_affine(
    rng: np.random.Generator, input_size: int, output_size: int
) -> tuple[Array, Array]:
    limit = np.sqrt(6.0 / (input_size + output_size))
    return rng.uniform(-limit, limit, (input_size, output_size)), np.zeros(output_size)


def classification_loss(
    logits: Array, labels: Array, loss: str, smoothing: float
) -> tuple[float, Array, Array]:
    """Return the sum of losses, predicted classes, and derivative of mean loss."""
    rows = np.arange(len(labels))
    if loss == "half_squared_error":
        probabilities = sigmoid(logits)
        residuals = probabilities.copy()
        residuals[rows, labels] -= 1.0
        total = 0.5 * np.sum(residuals ** 2)
        gradient = residuals * probabilities * (1.0 - probabilities)
    else:
        shifted = logits - logits.max(axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        normalizer = exponentials.sum(axis=1, keepdims=True)
        probabilities = exponentials / normalizer
        total = np.sum(
            np.log(normalizer[:, 0])
            - (1.0 - smoothing) * shifted[rows, labels]
            - smoothing * shifted.mean(axis=1)
        )
        gradient = probabilities - smoothing / logits.shape[1]
        gradient[rows, labels] -= 1.0 - smoothing
    return float(total), probabilities.argmax(axis=1), gradient / len(labels)


class BatchedMLP:
    name = "mlp"

    def __init__(self, seed: int):
        model = MLP(784, BASELINE_HIDDEN_SIZE, CLASS_COUNT, seed)
        self.parameters = {
            "hidden_weights": np.array(model.hidden.weights).T.copy(),
            "hidden_bias": np.array(model.hidden.biases),
            "output_weights": np.array(model.output.weights).T.copy(),
            "output_bias": np.array(model.output.biases),
        }

    def forward(self, pixels: Array) -> tuple[Array, tuple[Array, Array]]:
        parameters = self.parameters
        hidden = sigmoid(pixels @ parameters["hidden_weights"] + parameters["hidden_bias"])
        logits = hidden @ parameters["output_weights"] + parameters["output_bias"]
        return logits, (pixels, hidden)

    def backward(self, output_gradient: Array, cache: tuple[Array, Array]) -> Parameters:
        pixels, hidden = cache
        hidden_gradient = output_gradient @ self.parameters["output_weights"].T
        hidden_gradient *= hidden * (1.0 - hidden)
        return {
            "hidden_weights": pixels.T @ hidden_gradient,
            "hidden_bias": hidden_gradient.sum(axis=0),
            "output_weights": hidden.T @ output_gradient,
            "output_bias": output_gradient.sum(axis=0),
        }


class BatchedCNN:
    name = "cnn"

    def __init__(self, seed: int):
        model = CNN(28, 28, BASELINE_FILTERS, CLASS_COUNT, seed)
        self.parameters = {
            "kernels": np.array(model.convolution.weights).T.copy(),
            "convolution_bias": np.array(model.convolution.biases),
            "output_weights": np.array(model.output.weights).T.copy(),
            "output_bias": np.array(model.output.biases),
        }
        # Reuse the reference CNN's row-major pooling window layout.
        self.windows = np.array(model._window_indices)
        self.window_count, self.window_size, self.kernel_size = self.windows.shape
        self.filters = BASELINE_FILTERS

    def forward(self, pixels: Array) -> tuple[Array, tuple[Array, Array, Array, Array]]:
        parameters = self.parameters
        batch_size = len(pixels)
        patches = pixels[:, self.windows].reshape(-1, self.kernel_size)
        responses = (patches @ parameters["kernels"] + parameters["convolution_bias"]).reshape(
            batch_size, self.window_count, self.window_size, self.filters
        )
        winners = responses.argmax(axis=2, keepdims=True)
        pooled = np.maximum(np.take_along_axis(responses, winners, axis=2)[:, :, 0, :], 0.0)
        flattened = pooled.transpose(0, 2, 1).reshape(batch_size, -1)
        logits = flattened @ parameters["output_weights"] + parameters["output_bias"]
        return logits, (patches, winners, pooled, flattened)

    def backward(
        self, output_gradient: Array, cache: tuple[Array, Array, Array, Array]
    ) -> Parameters:
        patches, winners, pooled, flattened = cache
        batch_size = len(output_gradient)
        pooled_gradient = (output_gradient @ self.parameters["output_weights"].T).reshape(
            batch_size, self.filters, self.window_count
        ).transpose(0, 2, 1)
        pooled_gradient *= pooled > 0.0
        response_gradient = np.zeros(
            (batch_size, self.window_count, self.window_size, self.filters)
        )
        np.put_along_axis(response_gradient, winners, pooled_gradient[:, :, None, :], axis=2)
        response_gradient = response_gradient.reshape(-1, self.filters)
        return {
            "kernels": patches.T @ response_gradient,
            "convolution_bias": response_gradient.sum(axis=0),
            "output_weights": flattened.T @ output_gradient,
            "output_bias": output_gradient.sum(axis=0),
        }


class BatchedClassifier:
    """Adapt the hand-written array models to the shared training loop."""

    def __init__(
        self,
        dataset: MNISTDataset,
        model: Model,
        loss: str,
        smoothing: float,
        momentum: float,
        batch_size: int,
    ):
        if loss not in {"half_squared_error", "cross_entropy"}:
            raise ValueError(f"unsupported output loss {loss}")
        if not 0.0 <= smoothing < 1.0 or (smoothing > 0.0 and loss != "cross_entropy"):
            raise ValueError("label smoothing requires cross entropy and a value in [0, 1)")
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        self.dataset = dataset
        self.model = model
        self.loss = loss
        self.smoothing = smoothing
        self.momentum = momentum
        self.batch_size = batch_size
        self.pixels = np.frombuffer(dataset.pixels, dtype=np.uint8).reshape(len(dataset), -1)
        self.labels = np.frombuffer(dataset.labels, dtype=np.uint8)
        self.velocity = {
            name: np.zeros_like(value) for name, value in model.parameters.items()
        } if momentum else {}

    def step(self, indices: list[int], learning_rate: float) -> tuple[float, int]:
        labels = self.labels[indices]
        logits, cache = self.model.forward(self.pixels[indices] / 255.0)
        loss, predictions, delta = classification_loss(logits, labels, self.loss, self.smoothing)
        gradients = self.model.backward(delta, cache)
        for name, parameter in self.model.parameters.items():
            gradient = gradients[name]
            if self.momentum:
                # Normalize the running average so the learning rate has the same scale as SGD.
                velocity = self.velocity[name]
                velocity *= self.momentum
                velocity += (1.0 - self.momentum) * gradient
                gradient = velocity
            parameter -= learning_rate * gradient
        return loss, int(np.count_nonzero(predictions == labels))

    def measure(self, indices: list[int]) -> tuple[float, int, Array]:
        if not indices:
            raise ValueError("evaluation needs at least one image")
        loss_sum = 0.0
        correct = 0
        predictions = []
        for start in range(0, len(indices), self.batch_size):
            batch = indices[start : start + self.batch_size]
            labels = self.labels[batch]
            logits, _ = self.model.forward(self.pixels[batch] / 255.0)
            loss, predicted, _ = classification_loss(logits, labels, self.loss, self.smoothing)
            loss_sum += loss
            correct += int(np.count_nonzero(predicted == labels))
            predictions.append(predicted)
        return loss_sum / len(indices), correct, np.concatenate(predictions)

    def evaluate(self, indices: list[int]) -> tuple[float, int]:
        loss, correct, _ = self.measure(indices)
        return loss, correct

    def state_dict(self) -> dict:
        return {
            "architecture": self.model.name,
            "parameters": {name: value.tolist() for name, value in self.model.parameters.items()},
        }


def load_model_state(model: Model, state: dict) -> None:
    if state["architecture"] != model.name or state["parameters"].keys() != model.parameters.keys():
        raise ValueError("checkpoint does not match model")
    for name, parameter in model.parameters.items():
        saved = np.asarray(state["parameters"][name], dtype=parameter.dtype)
        if saved.shape != parameter.shape or not np.isfinite(saved).all():
            raise ValueError(f"invalid checkpoint parameter {name}")
        parameter[:] = saved
