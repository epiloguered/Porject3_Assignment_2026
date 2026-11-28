"""Compare the selected MLP and CNN checkpoints on the official MNIST test set."""

import argparse
import csv
import gzip
import json
import struct
import zlib
from pathlib import Path
from typing import NamedTuple

from cnn import CNN
from mlp import MLP
from mnist_data import DEFAULT_DATA_DIR, MNISTDataset, load_mnist
from network import sample_metrics


RESULTS_DIR = Path(__file__).resolve().parent / "results"
EXAMPLES_PER_ROW = 3


class TestResult(NamedTuple):
    predictions: list[int]
    loss: float
    correct: int


class Prediction(NamedTuple):
    index: int
    label: int
    mlp: int
    cnn: int


def load_checkpoint(path: Path, model_class):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        checkpoint = json.load(file)
    return model_class.from_state_dict(checkpoint["model"]), checkpoint


def _test(model, dataset: MNISTDataset) -> TestResult:
    predictions = []
    total_loss = 0.0
    correct = 0
    for index in range(len(dataset)):
        pixels, target = dataset.classification_sample(index)
        scores = model.forward(pixels)
        loss, is_correct = sample_metrics(scores, target)
        predictions.append(max(range(len(scores)), key=scores.__getitem__))
        total_loss += loss
        correct += is_correct
    return TestResult(predictions, total_loss / len(dataset), correct)


def _examples(predictions: list[Prediction]) -> list[tuple[int, int, Prediction]]:
    selected = []
    for row in range(2):
        seen_labels = set()
        for prediction in predictions:
            winner = prediction.cnn if row == 0 else prediction.mlp
            if winner == prediction.label and prediction.cnn != prediction.mlp:
                if prediction.label not in seen_labels:
                    selected.append((row, len(seen_labels), prediction))
                    seen_labels.add(prediction.label)
                    if len(seen_labels) == EXAMPLES_PER_ROW:
                        break
    return selected


def _png_chunk(name: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))


def write_image_grid(
    path: Path, dataset: MNISTDataset, examples: list[tuple[int, int, int]]
) -> None:
    scale = 4
    gap = 8
    tile_width = dataset.columns * scale
    tile_height = dataset.rows * scale
    width = gap + (tile_width + gap) * EXAMPLES_PER_ROW
    height = gap + (tile_height + gap) * 2
    raster = bytearray([36]) * (width * height)
    for row, column, index in examples:
        top = gap + row * (tile_height + gap)
        left = gap + column * (tile_width + gap)
        pixels = dataset.image(index)
        for image_row in range(dataset.rows):
            start = image_row * dataset.columns
            line = pixels[start : start + dataset.columns]
            enlarged = b"".join(bytes([pixel]) * scale for pixel in line)
            for repeat in range(scale):
                offset = (top + image_row * scale + repeat) * width + left
                raster[offset : offset + tile_width] = enlarged

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    # Prefix each gray scanline with the PNG filter byte for an unfiltered row.
    scanlines = b"".join(b"\x00" + raster[start : start + width] for start in range(0, len(raster), width))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(scanlines))
        + _png_chunk(b"IEND", b"")
    )


def _write_csv(path, fields, rows) -> None:
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def _run(options: argparse.Namespace) -> None:
    mlp, mlp_checkpoint = load_checkpoint(options.mlp_checkpoint, MLP)
    cnn, cnn_checkpoint = load_checkpoint(options.cnn_checkpoint, CNN)
    dataset = load_mnist(options.data_dir, "test")
    output = options.output_dir
    output.mkdir(parents=True, exist_ok=False)

    print(f"Testing both checkpoints on {len(dataset):,} images", flush=True)
    mlp_result = _test(mlp, dataset)
    print(f"MLP accuracy: {mlp_result.correct / len(dataset):.2%}", flush=True)
    cnn_result = _test(cnn, dataset)
    print(f"CNN accuracy: {cnn_result.correct / len(dataset):.2%}", flush=True)

    _write_csv(
        output / "test_metrics.csv",
        (
            "model", "checkpoint", "epoch", "validation_accuracy",
            "test_correct", "test_images", "test_accuracy", "test_loss",
        ),
        (
            (
                name, path, checkpoint["epoch"], checkpoint["validation_accuracy"],
                result.correct, len(dataset), result.correct / len(dataset), result.loss,
            )
            for name, path, checkpoint, result in (
                ("MLP", options.mlp_checkpoint, mlp_checkpoint, mlp_result),
                ("CNN", options.cnn_checkpoint, cnn_checkpoint, cnn_result),
            )
        ),
    )
    predictions = [
        Prediction(index, label, mlp_label, cnn_label)
        for index, (label, mlp_label, cnn_label) in enumerate(
            zip(dataset.labels, mlp_result.predictions, cnn_result.predictions)
        )
    ]
    _write_csv(output / "test_predictions.csv", Prediction._fields, predictions)
    examples = _examples(predictions)
    _write_csv(
        output / "disagreements.csv",
        ("row", "column", *Prediction._fields),
        ((row + 1, column + 1, *prediction) for row, column, prediction in examples),
    )
    write_image_grid(
        output / "disagreements.png", dataset,
        [(row, column, prediction.index) for row, column, prediction in examples],
    )
    print(f"Saved test metrics, predictions and examples in {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--mlp-checkpoint", type=Path, default=RESULTS_DIR / "mlp_full_baseline/best_model.json.gz"
    )
    parser.add_argument(
        "--cnn-checkpoint", type=Path, default=RESULTS_DIR / "cnn_full_baseline/best_model.json.gz"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        _run(args)
    except (EOFError, OSError, ValueError, KeyError, zlib.error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
