"""One-block Vision Transformer with explicit attention and normalization gradients."""

from dataclasses import dataclass

import numpy as np

from extension_models import Array, Parameters, initialize_affine, softmax
from mnist_data import CLASS_COUNT


PATCH_SIZE = 7
PATCHES_PER_SIDE = 4
EMBEDDING_SIZE = 32
ATTENTION_HEADS = 2
FEEDFORWARD_SIZE = 104
HEAD_SIZE = EMBEDDING_SIZE // ATTENTION_HEADS
ATTENTION_SCALE = HEAD_SIZE ** -0.5
GELU_SCALE = np.sqrt(2.0 / np.pi)
GELU_CUBIC = 0.044715
NormCache = tuple[Array, Array]


@dataclass
class EncoderCache:
    patches: Array
    attention: tuple[Array, ...]
    norm_attention: NormCache
    feedforward_input: Array
    preactivation: Array
    tanh_value: Array
    feedforward_hidden: Array
    norm_feedforward: NormCache
    classifier_input: Array
    norm_output: NormCache


class VisionTransformer:
    name = "vit"

    def __init__(self, seed: int):
        rng = np.random.default_rng(seed)
        width = EMBEDDING_SIZE
        self.parameters = {
            "class_token": rng.normal(0.0, 0.02, width),
            "position": rng.normal(0.0, 0.02, (1 + PATCHES_PER_SIDE ** 2, width)),
        }
        for name, input_size, output_size in (
            ("patch", PATCH_SIZE ** 2, width),
            ("query", width, width),
            ("key", width, width),
            ("value", width, width),
            ("attention_output", width, width),
            ("feedforward_in", width, FEEDFORWARD_SIZE),
            ("feedforward_out", FEEDFORWARD_SIZE, width),
            ("classifier", width, CLASS_COUNT),
        ):
            weights, bias = initialize_affine(rng, input_size, output_size)
            self.parameters[name + "_weights"] = weights
            self.parameters[name + "_bias"] = bias
        for name in ("norm_attention", "norm_feedforward", "norm_output"):
            self.parameters[name + "_scale"] = np.ones(width)
            self.parameters[name + "_bias"] = np.zeros(width)

    def _affine(self, name: str, inputs: Array) -> Array:
        return inputs @ self.parameters[name + "_weights"] + self.parameters[name + "_bias"]

    def _affine_backward(
        self, name: str, inputs: Array, delta: Array, gradients: Parameters
    ) -> Array:
        weights = self.parameters[name + "_weights"]
        flattened_inputs = inputs.reshape(-1, weights.shape[0])
        flattened_delta = delta.reshape(-1, weights.shape[1])
        gradients[name + "_weights"] = flattened_inputs.T @ flattened_delta
        gradients[name + "_bias"] = flattened_delta.sum(axis=0)
        return delta @ weights.T

    def _normalize(self, name: str, inputs: Array) -> tuple[Array, NormCache]:
        centered = inputs - inputs.mean(axis=-1, keepdims=True)
        inverse_std = 1.0 / np.sqrt((centered ** 2).mean(axis=-1, keepdims=True) + 1e-5)
        normalized = centered * inverse_std
        output = normalized * self.parameters[name + "_scale"] + self.parameters[name + "_bias"]
        return output, (normalized, inverse_std)

    def _normalize_backward(
        self, name: str, cache: NormCache, delta: Array, gradients: Parameters
    ) -> Array:
        normalized, inverse_std = cache
        reduction = tuple(range(delta.ndim - 1))
        gradients[name + "_bias"] = delta.sum(axis=reduction)
        gradients[name + "_scale"] = (delta * normalized).sum(axis=reduction)
        scaled = delta * self.parameters[name + "_scale"]
        return inverse_std * (
            scaled
            - scaled.mean(axis=-1, keepdims=True)
            - normalized * (scaled * normalized).mean(axis=-1, keepdims=True)
        )

    def _attention(self, tokens: Array) -> tuple[Array, tuple[Array, ...]]:
        batch_size, token_count, _ = tokens.shape
        # Only the final class token is consumed. Its query attends to every token.
        query = self._affine("query", tokens[:, 0]).reshape(batch_size, ATTENTION_HEADS, 1, HEAD_SIZE)
        keys = self._affine("key", tokens).reshape(
            batch_size, token_count, ATTENTION_HEADS, HEAD_SIZE
        ).swapaxes(1, 2)
        values = self._affine("value", tokens).reshape(
            batch_size, token_count, ATTENTION_HEADS, HEAD_SIZE
        ).swapaxes(1, 2)
        attention = softmax((query @ keys.swapaxes(-1, -2)) * ATTENTION_SCALE)
        context = (attention @ values).reshape(batch_size, EMBEDDING_SIZE)
        return self._affine("attention_output", context), (tokens, query, keys, values, attention, context)

    def _attention_backward(
        self, cache: tuple[Array, ...], delta: Array, gradients: Parameters
    ) -> Array:
        tokens, query, keys, values, attention, context = cache
        context_delta = self._affine_backward("attention_output", context, delta, gradients)
        context_delta = context_delta.reshape(len(tokens), ATTENTION_HEADS, 1, HEAD_SIZE)
        attention_delta = context_delta @ values.swapaxes(-1, -2)
        value_delta = attention.swapaxes(-1, -2) @ context_delta
        score_delta = attention * (
            attention_delta - (attention_delta * attention).sum(axis=-1, keepdims=True)
        )
        query_delta = ((score_delta @ keys) * ATTENTION_SCALE).reshape(len(tokens), EMBEDDING_SIZE)
        key_delta = (score_delta.swapaxes(-1, -2) @ query) * ATTENTION_SCALE
        token_delta = self._affine_backward(
            "key", tokens, key_delta.swapaxes(1, 2).reshape(tokens.shape), gradients
        )
        token_delta += self._affine_backward(
            "value", tokens, value_delta.swapaxes(1, 2).reshape(tokens.shape), gradients
        )
        token_delta[:, 0] += self._affine_backward("query", tokens[:, 0], query_delta, gradients)
        return token_delta

    def forward(self, pixels: Array) -> tuple[Array, EncoderCache]:
        patches = pixels.reshape(
            len(pixels), PATCHES_PER_SIDE, PATCH_SIZE, PATCHES_PER_SIDE, PATCH_SIZE
        ).transpose(0, 1, 3, 2, 4).reshape(len(pixels), PATCHES_PER_SIDE ** 2, PATCH_SIZE ** 2)
        patch_tokens = self._affine("patch", patches)
        class_tokens = np.broadcast_to(self.parameters["class_token"], (len(pixels), 1, EMBEDDING_SIZE))
        tokens = np.concatenate((class_tokens, patch_tokens), axis=1) + self.parameters["position"]
        attention_input, norm_attention = self._normalize("norm_attention", tokens)
        attention_output, attention = self._attention(attention_input)
        class_state = tokens[:, 0] + attention_output

        feedforward_input, norm_feedforward = self._normalize("norm_feedforward", class_state)
        preactivation = self._affine("feedforward_in", feedforward_input)
        tanh_value = np.tanh(GELU_SCALE * (preactivation + GELU_CUBIC * preactivation ** 3))
        feedforward_hidden = 0.5 * preactivation * (1.0 + tanh_value)
        class_state += self._affine("feedforward_out", feedforward_hidden)
        classifier_input, norm_output = self._normalize("norm_output", class_state)
        logits = self._affine("classifier", classifier_input)
        return logits, EncoderCache(
            patches, attention, norm_attention, feedforward_input, preactivation,
            tanh_value, feedforward_hidden, norm_feedforward, classifier_input, norm_output,
        )

    def backward(self, output_gradient: Array, cache: EncoderCache) -> Parameters:
        gradients: Parameters = {}
        class_delta = self._affine_backward(
            "classifier", cache.classifier_input, output_gradient, gradients
        )
        class_delta = self._normalize_backward("norm_output", cache.norm_output, class_delta, gradients)
        feedforward_delta = self._affine_backward(
            "feedforward_out", cache.feedforward_hidden, class_delta, gradients
        )
        value = cache.preactivation
        tanh_value = cache.tanh_value
        gelu_derivative = 0.5 * (
            1.0 + tanh_value
            + value * (1.0 - tanh_value ** 2) * GELU_SCALE * (1.0 + 3.0 * GELU_CUBIC * value ** 2)
        )
        feedforward_delta = self._affine_backward(
            "feedforward_in", cache.feedforward_input, feedforward_delta * gelu_derivative, gradients
        )
        class_delta += self._normalize_backward(
            "norm_feedforward", cache.norm_feedforward, feedforward_delta, gradients
        )
        token_delta = self._attention_backward(cache.attention, class_delta, gradients)
        token_delta = self._normalize_backward("norm_attention", cache.norm_attention, token_delta, gradients)
        token_delta[:, 0] += class_delta
        gradients["position"] = token_delta.sum(axis=0)
        gradients["class_token"] = token_delta[:, 0].sum(axis=0)
        self._affine_backward("patch", cache.patches, token_delta[:, 1:], gradients)
        return gradients
