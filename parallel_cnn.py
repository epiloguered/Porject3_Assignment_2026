"""Distribute parts of a CNN batch across processes before a single update."""

import multiprocessing as mp
from array import array
from itertools import chain

from cnn import CNN
from mnist_data import MNISTDataset


def _split(indices: list[int], workers: int) -> list[list[int]]:
    count = len(indices)
    if count == 0:
        raise ValueError("expected at least one sample index")
    parts = min(workers, count)
    return [indices[i * count // parts : (i + 1) * count // parts] for i in range(parts)]


def _buffer_view(shared) -> memoryview:
    return memoryview(shared).cast("B").cast("d")


class _Worker:
    def __init__(self, dataset, model, shared_weights, shared_gradients):
        self.dataset = dataset
        self.model = model
        self.weight_rows = model.convolution.vectors() + model.output.vectors()
        self.weights = _buffer_view(shared_weights)
        self.gradients = [_buffer_view(buffer) for buffer in shared_gradients]

    def _read_weights(self) -> None:
        weights = self.weights.tolist()
        offset = 0
        for row in self.weight_rows:
            end = offset + len(row)
            row[:] = weights[offset:end]
            offset = end

    def compute(self, slot: int, indices: list[int], batch_size: int) -> tuple[float, int]:
        self._read_weights()
        batch = [self.dataset.classification_sample(index) for index in indices]
        (convolution, output), loss, correct = self.model.batch_gradients(
            batch, normalization_count=batch_size
        )
        self.gradients[slot][:] = array("d", chain.from_iterable(convolution.vectors() + output.vectors()))
        return loss, correct

    def evaluate(self, indices: list[int]) -> tuple[float, int]:
        self._read_weights()
        return self.model.evaluate(self.dataset.classification_sample(index) for index in indices)


_worker: _Worker


def _initialize_worker(dataset, model, shared_weights, shared_gradients) -> None:
    global _worker
    _worker = _Worker(dataset, model, shared_weights, shared_gradients)


def _compute(task: tuple[int, list[int], int]) -> tuple[float, int]:
    return _worker.compute(*task)


def _evaluate(indices: list[int]) -> tuple[float, int]:
    return _worker.evaluate(indices)


class ParallelCNN:
    def __init__(self, dataset: MNISTDataset, model: CNN, workers: int):
        if workers < 1:
            raise ValueError("worker count must be positive")
        self.dataset = dataset
        self.model = model
        self.workers = workers
        self._weight_rows = model.convolution.vectors() + model.output.vectors()
        available_methods = mp.get_all_start_methods()
        # On Unix, fork lets workers share the unmodified MNIST bytes.
        context = mp.get_context("fork" if "fork" in available_methods else "spawn")
        parameter_count = sum(map(len, self._weight_rows))
        shared_weights = context.RawArray("d", parameter_count)
        shared_gradients = [context.RawArray("d", parameter_count) for _ in range(workers)]
        self._weights = _buffer_view(shared_weights)
        self._gradients = [_buffer_view(buffer) for buffer in shared_gradients]
        self._pool = context.Pool(
            workers, initializer=_initialize_worker,
            initargs=(dataset, model, shared_weights, shared_gradients),
        )

    def __enter__(self) -> "ParallelCNN":
        return self

    def __exit__(self, *exc_info) -> None:
        self._pool.terminate()
        self._pool.join()

    def _publish_weights(self) -> None:
        self._weights[:] = array("d", chain.from_iterable(self._weight_rows))

    def step(self, indices: list[int], learning_rate: float) -> tuple[float, int]:
        parts = _split(indices, self.workers)
        self._publish_weights()
        results = self._pool.map(
            _compute, [(slot, part, len(indices)) for slot, part in enumerate(parts)]
        )
        # Wait for all parts before applying the gradient of this batch.
        derivatives = map(sum, zip(*self._gradients[:len(parts)]))
        for row in self._weight_rows:
            for index in range(len(row)):
                row[index] -= learning_rate * next(derivatives)
        loss, correct = zip(*results)
        return sum(loss), sum(correct)

    def evaluate(self, indices: list[int]) -> tuple[float, int]:
        parts = _split(indices, self.workers)
        self._publish_weights()
        results = self._pool.map(_evaluate, parts)
        loss = sum(part_loss * len(part) for (part_loss, _), part in zip(results, parts))
        return loss / len(indices), sum(correct for _, correct in results)

    def state_dict(self) -> dict:
        return self.model.state_dict()
