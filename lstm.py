"""Single-layer LSTM that reads the 28 rows of a digit in order."""

import numpy as np

from extension_models import Array, Parameters, initialize_affine, sigmoid
from mnist_data import CLASS_COUNT


HIDDEN_SIZE = 45
ROW_WIDTH = 28


class RowLSTM:
    name = "lstm"

    def __init__(self, seed: int):
        rng = np.random.default_rng(seed)
        hidden = HIDDEN_SIZE
        limit = np.sqrt(6.0 / (ROW_WIDTH + 2 * hidden))
        gates = rng.uniform(-limit, limit, (ROW_WIDTH + hidden, 4 * hidden))
        gate_bias = np.zeros(4 * hidden)
        gate_bias[hidden : 2 * hidden] = 1.0
        head, head_bias = initialize_affine(rng, hidden, CLASS_COUNT)
        self.parameters = {
            "gate_weights": gates,
            "gate_bias": gate_bias,
            "output_weights": head,
            "output_bias": head_bias,
        }

    def forward(self, pixels: Array) -> tuple[Array, tuple[Array, list[tuple[Array, ...]]]]:
        parameters = self.parameters
        sequence = pixels.reshape(len(pixels), -1, ROW_WIDTH).swapaxes(0, 1)
        hidden = np.zeros((len(pixels), HIDDEN_SIZE))
        cell = np.zeros_like(hidden)
        steps = []
        for row in sequence:
            joined = np.concatenate((row, hidden), axis=1)
            preactivation = joined @ parameters["gate_weights"] + parameters["gate_bias"]
            gates = sigmoid(preactivation[:, :3 * HIDDEN_SIZE])
            input_gate, forget_gate, output_gate = np.split(gates, 3, axis=1)
            candidate = np.tanh(preactivation[:, 3 * HIDDEN_SIZE:])
            previous_cell = cell
            cell = forget_gate * previous_cell + input_gate * candidate
            activated_cell = np.tanh(cell)
            hidden = output_gate * activated_cell
            steps.append(
                (joined, input_gate, forget_gate, output_gate, candidate, previous_cell, activated_cell)
            )
        logits = hidden @ parameters["output_weights"] + parameters["output_bias"]
        return logits, (hidden, steps)

    def backward(
        self, output_gradient: Array, cache: tuple[Array, list[tuple[Array, ...]]]
    ) -> Parameters:
        hidden, steps = cache
        parameters = self.parameters
        hidden_gradient = output_gradient @ parameters["output_weights"].T
        cell_gradient = np.zeros_like(hidden_gradient)
        gate_weights_gradient = np.zeros_like(parameters["gate_weights"])
        gate_bias_gradient = np.zeros_like(parameters["gate_bias"])
        recurrent_weights = parameters["gate_weights"][ROW_WIDTH:]

        for joined, input_gate, forget_gate, output_gate, candidate, old_cell, activated_cell in reversed(steps):
            output_gate_gradient = hidden_gradient * activated_cell
            cell_gradient += hidden_gradient * output_gate * (1.0 - activated_cell ** 2)
            input_gate_gradient = cell_gradient * candidate
            forget_gate_gradient = cell_gradient * old_cell
            candidate_gradient = cell_gradient * input_gate
            gate_gradient = np.concatenate((
                input_gate_gradient * input_gate * (1.0 - input_gate),
                forget_gate_gradient * forget_gate * (1.0 - forget_gate),
                output_gate_gradient * output_gate * (1.0 - output_gate),
                candidate_gradient * (1.0 - candidate ** 2),
            ), axis=1)
            gate_weights_gradient += joined.T @ gate_gradient
            gate_bias_gradient += gate_gradient.sum(axis=0)
            hidden_gradient = gate_gradient @ recurrent_weights.T
            cell_gradient *= forget_gate

        return {
            "gate_weights": gate_weights_gradient,
            "gate_bias": gate_bias_gradient,
            "output_weights": hidden.T @ output_gradient,
            "output_bias": output_gradient.sum(axis=0),
        }
