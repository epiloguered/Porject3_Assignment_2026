"""Read the supplied MNIST IDX archives and split the official training set."""

import argparse
import gzip
import random
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path


DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "mnist"
DEFAULT_VALIDATION_SIZE = 5_000
DEFAULT_SEED = 42
CLASS_COUNT = 10
IMAGE_HEADER = struct.Struct(">4I")
LABEL_HEADER = struct.Struct(">2I")


@dataclass(frozen=True)
class MNISTDataset:
    pixels: bytes
    labels: bytes
    rows: int
    columns: int

    def __len__(self) -> int:
        return len(self.labels)

    def image(self, index: int) -> bytes:
        """Return one image as row-major pixel bytes."""
        if not 0 <= index < len(self):
            raise IndexError(f"image index out of range: {index}")
        image_size = self.rows * self.columns
        start = index * image_size
        return self.pixels[start : start + image_size]

    def classification_sample(self, index: int) -> tuple[list[float], list[float]]:
        """Return normalized row-major pixels and a one-hot digit target."""
        pixels = [pixel / 255.0 for pixel in self.image(index)]
        target = [0.0] * CLASS_COUNT
        target[self.labels[index]] = 1.0
        return pixels, target


def _read_idx(path: Path, header: struct.Struct) -> tuple[tuple[int, ...], bytes]:
    with gzip.open(path, "rb") as stream:
        header_bytes = stream.read(header.size)
        if len(header_bytes) != header.size:
            raise ValueError(f"{path}: incomplete IDX header")
        return header.unpack(header_bytes), stream.read()


def load_mnist(data_dir: Path = DEFAULT_DATA_DIR, split: str = "train") -> MNISTDataset:
    """Load the official training or test image and label pair."""
    prefixes = {"train": "train", "test": "t10k"}
    if split not in prefixes:
        raise ValueError("split must be 'train' or 'test'")
    prefix = prefixes[split]
    image_path = data_dir / f"{prefix}-images-idx3-ubyte.gz"
    label_path = data_dir / f"{prefix}-labels-idx1-ubyte.gz"

    (image_magic, image_count, rows, columns), pixels = _read_idx(image_path, IMAGE_HEADER)
    if image_magic != 2051:
        raise ValueError(f"{image_path}: expected an IDX image file")
    if (rows, columns) != (28, 28):
        raise ValueError(f"{image_path}: expected 28x28 images, got {rows}x{columns}")
    if image_count == 0 or len(pixels) != image_count * rows * columns:
        raise ValueError(f"{image_path}: image count and pixel payload size disagree")

    (label_magic, label_count), labels = _read_idx(label_path, LABEL_HEADER)
    if label_magic != 2049:
        raise ValueError(f"{label_path}: expected an IDX label file")
    if label_count != image_count or len(labels) != label_count:
        raise ValueError(f"{label_path}: image and label counts disagree")
    if max(labels) >= CLASS_COUNT:
        raise ValueError(f"{label_path}: labels must be between 0 and {CLASS_COUNT - 1}")

    return MNISTDataset(pixels, labels, rows, columns)


def train_validation_indices(
    sample_count: int,
    validation_size: int = DEFAULT_VALIDATION_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[list[int], list[int]]:
    """Return disjoint training and validation indices into the official training set."""
    if not 0 < validation_size < sample_count:
        raise ValueError(f"validation size must be between 1 and {sample_count - 1}")
    indices = list(range(sample_count))
    random.Random(seed).shuffle(indices)
    return sorted(indices[validation_size:]), sorted(indices[:validation_size])


def _render_image(dataset: MNISTDataset, index: int) -> str:
    palette = " .:-=+*#%@"
    pixels = dataset.image(index)
    lines = []
    for start in range(0, len(pixels), dataset.columns):
        row = pixels[start : start + dataset.columns]
        lines.append("".join(palette[pixel * len(palette) // 256] * 2 for pixel in row))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--validation-size", type=int, default=DEFAULT_VALIDATION_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--preview", type=int, default=3, help="Number of training images to display"
    )
    args = parser.parse_args()
    if args.preview < 0:
        parser.error("--preview must be nonnegative")

    try:
        training = load_mnist(args.data_dir, "train")
        test = load_mnist(args.data_dir, "test")
        train_indices, validation_indices = train_validation_indices(
            len(training), args.validation_size, args.seed
        )
    except (EOFError, OSError, ValueError, zlib.error) as error:
        parser.error(str(error))

    for name, dataset in (("Official training set", training), ("Official test set", test)):
        print(
            f"{name}: {len(dataset):,} images ({dataset.rows}x{dataset.columns}), "
            f"{len(dataset.labels):,} labels"
        )
    print(
        f"Split (seed={args.seed}): {len(train_indices):,} training, "
        f"{len(validation_indices):,} validation, {len(test):,} test"
    )

    for index in train_indices[:args.preview]:
        print(f"\nTraining image {index}, label {training.labels[index]}")
        print(_render_image(training, index))


if __name__ == "__main__":
    main()
