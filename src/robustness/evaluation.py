"""Frozen inference, condition-level recovery and integration with notebook 05."""

import json
from time import perf_counter

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .data import (
    BRANCHES,
    CLASSES,
    FAMILIAR,
    FINAL,
    SPLIT_HASH,
    SVM,
    array_hash,
    environment,
    hog_descriptor,
    normalize,
    read_json,
    sha,
    write_json,
)
from .models import frozen, load

LEGACY = {"HOG": "hog_svm", "shared": "shared_cnn", **BRANCHES}


def validate(predictions, targets, n_models):
    if (
        predictions.shape != (n_models, len(targets))
        or not np.issubdtype(predictions.dtype, np.integer)
        or not np.all((predictions >= 0) & (predictions < 10))
    ):
        raise ValueError("Bad predictions")


def original(root, paths, targets):
    folder = root / "reports" / FINAL
    report = read_json(folder / "final_evaluation_summary.json")
    config = report["config"]
    keys = ["clean"] + [f"{kind}_s{s}" for kind in FAMILIAR for s in range(1, 6)]
    path = folder / "test_predictions.npz"
    if (
        not report["prediction_reload_passed"]
        or sha(path) != report["predictions_sha256"]
        or config["split_sha256"] != SPLIT_HASH
        or config["classes"] != CLASSES
    ):
        raise ValueError("Notebook 05 predictions or protocol changed")
    for model, file in paths.items():
        if sha(file) != config["models"][LEGACY[model]]["sha256"]:
            raise ValueError(f"{model} no longer matches notebook 05")
    with np.load(path, allow_pickle=False) as saved:
        if (
            saved["evaluation_id"].item() != report["evaluation_id"]
            or saved["model_keys"].tolist() != list(LEGACY.values())
            or saved["condition_keys"].tolist() != keys
            or not np.array_equal(saved["targets"], targets)
            or not np.array_equal(saved["test_ids"], np.arange(len(targets)))
        ):
            raise ValueError("Test order differs from notebook 05")
        cube = saved["predictions"]
    if cube.shape != (len(LEGACY), len(keys), len(targets)):
        raise ValueError("Incomplete notebook 05")
    for matrix in cube.transpose(1, 0, 2):
        validate(matrix, targets, len(LEGACY))
    return dict(zip(keys, cube.transpose(1, 0, 2), strict=True))


def load_svm(root, device):
    report = read_json(root / "reports" / SVM / "hog_svm_summary.json")
    path = root / "checkpoints" / SVM / "final.joblib"
    if sha(path) != report["model_sha256"] or not report["selected_candidate"]["converged"]:
        raise ValueError("Invalid notebook 04 classifier")
    versions = environment(device)
    for package in ("scikit-learn", "scikit-image"):
        expected = report["environment"][package]
        if versions[package] != expected:
            raise RuntimeError(f"Install {package}=={expected} and restart the session.")
    # Only load trusted models because joblib can execute code during deserialization.
    bundle = joblib.load(path)
    config = report["config"]
    expected_hog = {
        "orientations": 9,
        "pixels_per_cell": [4, 4],
        "cells_per_block": [2, 2],
        "block_norm": "L2-Hys",
        "transform_sqrt": False,
        "feature_vector": True,
        "channel_axis": -1,
    }
    if (
        json.loads(json.dumps(bundle["config"])) != config
        or config["hog"] != expected_hog
        or config["split_sha256"] != SPLIT_HASH
        or config["classes"] != CLASSES
        or bundle["classifier"].n_features_in_ != 1764
    ):
        raise ValueError("Incompatible HOG configuration")
    return bundle["classifier"]


@torch.inference_mode()
def infer(images, models, stats, device, svm=None):
    results = {}
    seconds = {}
    if svm is not None:
        start = perf_counter()
        features = np.stack([hog_descriptor(image) for image in images])
        with threadpool_limits(limits=2):
            results["HOG"] = svm.predict(features)
        seconds["HOG"] = perf_counter() - start
    for name, model in models.items():
        start = perf_counter()
        labels = []
        for offset in range(0, len(images), 256):
            logits = model(normalize(images[offset : offset + 256], stats, device))
            if logits.shape != (len(logits), 10) or not torch.isfinite(logits).all():
                raise ValueError("Invalid CNN output")
            labels.append(logits.argmax(1).cpu().numpy())
        results[name] = np.concatenate(labels)
        seconds[name] = perf_counter() - start
    return np.stack(list(results.values())), np.array(list(seconds.values()))


def evaluate(root, folder, paths, arrays, targets, device, seed):
    folder.mkdir(parents=True, exist_ok=True)
    paths = dict(paths)
    if "HOG" in paths and next(iter(paths)) != "HOG":
        raise ValueError("HOG must be the first prediction row.")
    hashes = {k: sha(path) for k, path in paths.items()}
    models = {}
    stats = load(paths["shared"])["config"]["normalization"]
    for key, path in paths.items():
        if key == "HOG":
            continue
        state = load(path)
        config = state["config"]
        if (
            config["seed"] != seed
            or config["split_sha256"] != SPLIT_HASH
            or config["normalization"] != stats
            or config["classes"] != CLASSES
            or config["architecture"] != "SmallCNN_v1"
        ):
            raise ValueError("Inconsistent models")
        if key != "shared" and (
            state["epoch"] != 15
            or config["base_sha256"] != hashes["shared"]
            or state.get("branch", config.get("branch")) not in (key, BRANCHES[key])
        ):
            raise ValueError("Incorrect continuation")
        models[key] = frozen(state, device)
    svm = load_svm(root, device) if "HOG" in paths else None
    env = environment(device)
    manifest = {
        "seed": seed,
        "models": list(paths),
        "sha256": hashes,
        "normalization": stats,
        "classes": CLASSES,
        "split_sha256": SPLIT_HASH,
        "conditions": list(arrays),
        "target_hash": array_hash(targets),
    }
    file = folder / "inputs.json"
    if file.exists() and read_json(file) != manifest:
        raise ValueError(f"Inputs changed. Use a new output directory instead of {folder}")
    write_json(file, manifest)
    predictions = {}
    records = []
    for condition, images in arrays.items():
        cache = folder / f"{condition}.npz"
        digest = array_hash(images)
        if cache.exists():
            with np.load(cache, allow_pickle=False) as saved:
                if (
                    saved["digest"].item() != digest
                    or not np.array_equal(saved["targets"], targets)
                    or saved["manifest"].item() != json.dumps(manifest, sort_keys=True)
                ):
                    raise ValueError(f"Stale {condition} cache")
                matrix, times = saved["predictions"], saved["seconds"]
                system = json.loads(saved["environment"].item())
        else:
            matrix, times = infer(images, models, stats, device, svm)
            validate(matrix, targets, len(paths))
            system = env
            temp = cache.with_suffix(".tmp")
            with temp.open("wb") as stream:
                np.savez_compressed(
                    stream,
                    predictions=matrix.astype(np.uint8),
                    seconds=times,
                    targets=targets,
                    manifest=json.dumps(manifest, sort_keys=True),
                    digest=digest,
                    environment=json.dumps(system),
                )
            temp.replace(cache)
        validate(matrix, targets, len(paths))
        predictions[condition] = matrix
        records.append(
            {
                "condition": condition,
                "environment": system,
                "seconds": dict(zip(paths, times.tolist(), strict=True)),
                "images_sha256": digest,
                "predictions_sha256": sha(cache),
            }
        )
        print(
            condition,
            " | ".join(f"{key} {(row == targets).mean():.2%}" for key, row in zip(paths, matrix)),
            flush=True,
        )
    write_json(folder / "inference.json", records)
    return predictions


def restored_unseen(folder, paths, arrays, targets):
    """Reuse the frozen 06 predictions without having to reload scikit-learn in 07."""
    manifest = read_json(folder / "inputs.json")
    records = read_json(folder / "inference.json")
    if manifest["models"] != list(LEGACY) or manifest["seed"] != 42:
        raise ValueError("Unexpected notebook 06 models")
    for model, path in paths.items():
        if sha(path) != manifest["sha256"][model]:
            raise ValueError("Notebook 06 weights changed")
    result = {}
    for record in records:
        key = record["condition"]
        file = folder / f"{key}.npz"
        if (
            sha(file) != record["predictions_sha256"]
            or array_hash(arrays[key]) != record["images_sha256"]
        ):
            raise ValueError("Unseen predictions or test inputs changed")
        with np.load(file, allow_pickle=False) as saved:
            if (
                not np.array_equal(saved["targets"], targets)
                or json.loads(saved["manifest"].item()) != manifest
            ):
                raise ValueError("Different source image order or inputs")
            matrix = saved["predictions"]
            validate(matrix, targets, len(LEGACY))
            result[key] = matrix
    if len(result) != 15:
        raise ValueError("Run all of notebook 06 first")
    return result
