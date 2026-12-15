"""Shared file formats and preprocessing from notebooks 01–05."""

import hashlib
import json
import platform
import shutil
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from skimage.feature import hog
from torchvision.datasets import CIFAR10
from torchvision.datasets.utils import check_integrity

BRANCHES = {"A": "A_clean", "B": "B_random", "C": "C_progressive"}
ORIGINAL = "continuation_seed42_v2"
BASE = "clean_seed42_v1"
SVM = "hog_svm_seed42_v1"
FINAL = "final_evaluation_seed42_v1"
FAMILIAR = ("gaussian_noise", "gaussian_blur")
UNSEEN = ("fog", "jpeg_compression", "pixelate")
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
SPLIT_HASH = "8e505038999c282a5d13b0649f54f63aabb1e3f985f3a17522f5121f6fcb751a"


def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Check the project root and outputs of 01–05.")
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def sha(path, algorithm="sha256"):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def array_hash(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(array.tobytes())
    return digest.hexdigest()


def environment(device):
    packages = {
        p: version(p)
        for p in (
            "torch",
            "torchvision",
            "numpy",
            "scipy",
            "pillow",
            "scikit-image",
            "scikit-learn",
            "joblib",
            "pandas",
            "matplotlib",
        )
    }
    return dict(
        python=platform.python_version(),
        device=str(device),
        cuda=torch.version.cuda,
        hardware=torch.cuda.get_device_name(device)
        if str(device).startswith("cuda")
        else platform.machine(),
        **packages,
    )


def check_split(labels, train, val):
    indices = np.concatenate([train, val])
    if (
        train.shape != (45000,)
        or val.shape != (5000,)
        or not np.issubdtype(indices.dtype, np.integer)
        or not np.array_equal(np.sort(indices), np.arange(50000))
    ):
        raise ValueError("Expected independent 45,000/5,000 partitions.")
    for ids, count in [(train, 4500), (val, 500)]:
        if not np.all(np.bincount(labels[ids], minlength=10) == count):
            raise ValueError("Unbalanced classes.")


def cifar(root, cache, *, train):
    folder = cache / "cifar10"
    folder.mkdir(parents=True, exist_ok=True)
    source = root / "data" / "cifar10" / CIFAR10.filename
    target = folder / CIFAR10.filename
    if source.is_file() and not check_integrity(target, CIFAR10.tgz_md5):
        shutil.copyfile(source, target)
        if not check_integrity(target, CIFAR10.tgz_md5):
            raise ValueError(f"Corrupt archive at {source}")
    dataset = CIFAR10(root=folder, train=train, download=True)
    if dataset.classes != CLASSES:
        raise ValueError("Unexpected class order")
    return dataset.data, np.asarray(dataset.targets, dtype=np.int64)


def normalize(images, stats, device):
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1:] != (32, 32, 3):
        raise ValueError("Expected a batch of 32×32 RGB uint8 images.")
    batch = (
        torch.from_numpy(np.array(images, copy=True))
        .permute(0, 3, 1, 2)
        .to(device, dtype=torch.float32)
        / 255
    )
    mean = batch.new_tensor(stats["mean"]).view(1, 3, 1, 1)
    std = batch.new_tensor(stats["std"]).view(1, 3, 1, 1)
    return (batch - mean) / std


def hog_descriptor(image, cell=4):
    if image.shape != (32, 32, 3) or image.dtype != np.uint8:
        raise ValueError("Expected a 32×32 RGB uint8 image.")
    pixels = image.astype(np.float32) / np.float32(255)
    return np.asarray(
        hog(
            pixels,
            orientations=9,
            pixels_per_cell=(cell, cell),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            transform_sqrt=False,
            feature_vector=True,
            channel_axis=-1,
        ),
        dtype=np.float32,
    )


def bundle_results(root):
    """Allow-list only small tabular summaries and figures, never training data or weights."""
    from zipfile import ZIP_DEFLATED, ZipFile

    folder = root / "results"
    destination = root / "assignment2_results.zip"
    with ZipFile(destination.with_suffix(".tmp"), "w", ZIP_DEFLATED) as archive:
        for directory in (folder, root / "reports"):
            for file in sorted(directory.rglob("*")):
                if file.is_file() and file.suffix in {".csv", ".png", ".json"}:
                    archive.write(file, file.relative_to(root))
        # Include the run configuration, selected checkpoint checksum and training history.
        for file in sorted((root / "checkpoints").rglob("summary.json")):
            archive.write(
                file, "results/run_metadata/" + file.relative_to(root / "checkpoints").as_posix()
            )
    destination.with_suffix(".tmp").replace(destination)
    return destination
