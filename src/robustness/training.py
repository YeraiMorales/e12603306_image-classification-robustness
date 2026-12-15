"""Resumable training on CIFAR-10 training partitions only."""

import math
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose, Normalize, ToTensor

from .corruptions import BLUR, NOISE, PLAN_SEED, VAL_SEED, Plan, corrupt, validation_conditions
from .data import (
    BASE,
    BRANCHES,
    CLASSES,
    FAMILIAR,
    ORIGINAL,
    SPLIT_HASH,
    array_hash,
    check_split,
    cifar,
    environment,
    read_json,
    sha,
    write_json,
)
from .models import frozen, initialize, load

BATCH_SIZE = 128
CLEAN_EPOCHS = 30
SHARED = "shared"
STRATEGIES = {
    "A": "A",
    "B": "B",
    "C": "C",
    "reverse": "reverse",
    "mixed": "B",
    "decay": "B",
    "cosine": "B",
}


class Views(Dataset):
    def __init__(self, data, ids, plan=(None, None, 0), *, validation=False, mixed=False):
        self.data, self.ids = data, ids
        self.kinds, self.levels, self.slot = plan
        self.seed = VAL_SEED if validation else PLAN_SEED
        self.transform = Compose([ToTensor(), Normalize(**data.stats)])
        self.mixed = mixed

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, position):
        index = int(self.ids[position])
        image = self.data.images[index]
        if self.kinds is not None:
            level = int(self.levels[position])
            key = [self.seed, index, self.slot, level]
            if not self.mixed or np.random.default_rng([99, *key]).random() < 0.5:
                image = corrupt(image, int(self.kinds[position]), level, key)
        return self.transform(image), int(self.data.labels[index])


@dataclass
class Partitions:
    images: np.ndarray
    labels: np.ndarray
    train: np.ndarray
    val: np.ndarray
    stats: dict
    conditions: np.ndarray

    @classmethod
    def from_original(cls, root, cache):
        split = read_json(root / "splits/cifar10_split.json")
        train, val = (
            np.asarray(split[key], dtype=np.int64) for key in ("train_indices", "val_indices")
        )
        images, labels = cifar(root, cache, train=True)
        check_split(labels, train, val)
        config = read_json(root / "reports" / ORIGINAL / "continuation_comparison.json")["config"]
        conditions = validation_conditions(labels[val])
        plan = Plan(labels[train], 15)
        digest = array_hash(train.astype("<i8"), val.astype("<i8"))
        expected = {
            "architecture": "SmallCNN_v1",
            "seed": 42,
            "classes": CLASSES,
            "batch_size": BATCH_SIZE,
            "epochs": 15,
            "learning_rate": 0.0003,
            "optimizer": "Adam",
            "split_sha256": SPLIT_HASH,
            "plan_sha256": plan.digest(train, val, conditions),
            "noise_std": list(NOISE),
            "blur_sigma": list(BLUR),
            "corruption_types": list(FAMILIAR),
            "validation_seed": VAL_SEED,
            "corruption_seed": PLAN_SEED,
            "blur_boundary_mode": "nearest",
            "blur_truncate": 4.0,
        }
        if (
            split["seed"] != 42
            or digest != SPLIT_HASH
            or any(config[k] != v for k, v in expected.items())
        ):
            raise ValueError("Protocol differs from notebook 03.")
        path = root / "checkpoints" / BASE / "shared_clean.pt"
        if (
            sha(path) != config["base_sha256"]
            or load(path)["config"]["normalization"] != config["normalization"]
        ):
            raise ValueError("Shared checkpoint or preprocessing mismatch")
        return cls(images, labels, train, val, config["normalization"], conditions)


def loader(views, seed, device, workers, shuffle=False):
    return DataLoader(
        views,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=workers,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=device.type == "cuda",
    )


def run_epoch(model, batches, optimizer=None):
    training = optimizer is not None
    model.train(training)
    device = next(model.parameters()).device
    total = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    seen = steps = 0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    with torch.set_grad_enabled(training):
        for images, targets in batches:
            images, targets = (
                images.to(device, non_blocking=True),
                targets.to(device, non_blocking=True),
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = torch.nn.functional.cross_entropy(logits, targets)
            if training:
                loss.backward()
                optimizer.step()
            total += loss.detach() * len(targets)
            correct += (logits.detach().argmax(1) == targets).sum()
            seen += len(targets)
            steps += 1
    if not seen or seen != len(batches.dataset):
        raise ValueError("Empty or incomplete epoch")
    mean_loss = total.item() / seen
    accuracy = correct.item() / seen
    if not math.isfinite(mean_loss):
        raise FloatingPointError("Non-finite loss")
    return {
        "loss": mean_loss,
        "accuracy": accuracy,
        "error": 1 - accuracy,
        "images": seen,
        "batches": steps,
        "seconds": perf_counter() - start,
    }


def selected_epoch(history):
    return min(history[1:], key=lambda row: (row["clean_validation"]["loss"], row["epoch"]))[
        "epoch"
    ]


def save(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(data, directory, device, seed, branch, epochs, *, base_path=None, workers=2, width=32):
    """Select the minimum clean validation loss for shared models and the final epoch for branches."""
    clean = branch == SHARED
    if clean != (base_path is None):
        raise ValueError("Only the initial model trains from scratch.")
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    plan = None if clean else Plan(data.labels[data.train], epochs)
    base = None if clean else load(base_path)
    if base is not None and (
        base["config"]["seed"] != seed
        or base["config"]["normalization"] != data.stats
        or base["config"]["split_sha256"] != SPLIT_HASH
    ):
        raise ValueError("Wrong branch initialization")
    rate = 0.001 if clean else 0.0003
    decay = 0.0001 if branch == "decay" else 0.0
    config = {
        "architecture": "SmallCNN_v1" if width == 32 else "WideCNN",
        "width": width,
        "classes": CLASSES,
        "seed": seed,
        "split_sha256": SPLIT_HASH,
        "normalization": data.stats,
        "branch": branch,
        "epochs": epochs,
        "optimizer": "Adam",
        "learning_rate": rate,
        "weight_decay": decay,
        "batch_size": BATCH_SIZE,
        "base_sha256": None if clean else sha(base_path),
        "base_epoch": None if clean else base["epoch"],
        "plan_sha256": None if clean else plan.digest(data.train, data.val, data.conditions),
        "matched_B_C_plan_counts": None if clean else plan.counts(),
        "corruption_probability": 0.0
        if clean or branch == "A"
        else (0.5 if branch == "mixed" else 1.0),
        "learning_rate_schedule": "cosine" if branch == "cosine" else "constant",
        "noise_std": list(NOISE),
        "blur_sigma": list(BLUR),
        "validation_seed": VAL_SEED,
        "corruption_seed": PLAN_SEED,
        "train_size": len(data.train),
        "validation_size": len(data.val),
    }
    latest = directory / "latest.pt"
    selected = directory / "shared_clean.pt" if clean else latest
    model, optimizer = initialize(device, width, rate, base, decay)
    clean_val = loader(Views(data, data.val), VAL_SEED, device, workers)
    corrupt_val = loader(
        Views(data, data.val, (data.conditions // 5, data.conditions % 5, 0), validation=True),
        VAL_SEED,
        device,
        workers,
    )

    def validate():
        metrics = {"clean_validation": run_epoch(model, clean_val)}
        if not clean:
            metrics["corrupted_validation"] = run_epoch(model, corrupt_val)
        return metrics

    env = environment(device)
    if latest.exists():
        state = load(latest)
        history = state["history"]
        if (
            state["config"] != config
            or state["epoch"] != len(history) - 1
            or history[-1]["epoch"] != state["epoch"]
        ):
            raise ValueError(f"Incompatible checkpoint at {latest}")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        print("Resuming", seed, branch, state["epoch"])
    else:
        history = [dict(epoch=0, environment=env, **validate())]
    for epoch in range(len(history), epochs + 1):
        schedule = (None, None, 0) if clean else plan.at(STRATEGIES[branch], epoch)
        views = Views(data, data.train, schedule, mixed=branch == "mixed")
        shuffle_seed = seed + epoch + (0 if clean else 1000)
        if branch == "cosine":
            optimizer.param_groups[0]["lr"] = (
                rate * (1 + math.cos(math.pi * (epoch - 1) / epochs)) / 2
            )
        metrics = run_epoch(model, loader(views, shuffle_seed, device, workers, True), optimizer)
        row = dict(
            epoch=epoch,
            train=metrics,
            environment=env,
            lr=optimizer.param_groups[0]["lr"],
            **validate(),
        )
        history.append(row)
        state = {
            "config": config,
            "epoch": epoch,
            "history": history,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }
        if clean and selected_epoch(history) == epoch:
            save(selected, state)
        save(latest, state)
        print(
            f"{seed} {branch} {epoch:2}/{epochs} | train {metrics['accuracy']:.2%} | "
            f"val {row['clean_validation']['accuracy']:.2%} | loss {row['clean_validation']['loss']:.4f}",
            "" if clean else f"| corrupt {row['corrupted_validation']['accuracy']:.2%}",
            flush=True,
        )
    restored = load(selected)
    best = selected_epoch(history) if clean else epochs
    if (
        restored["config"] != config
        or restored["epoch"] != best
        or restored["history"] != history[: best + 1]
    ):
        raise ValueError("Selected checkpoint is inconsistent with training history")
    if not clean:
        sample = next(iter(clean_val))[0][:4].to(device)
        with torch.inference_mode():
            torch.testing.assert_close(model.eval()(sample), frozen(restored, device)(sample))
    write_json(
        directory / "summary.json",
        {
            "config": config,
            "selected_epoch": best,
            "history": history,
            "sha256": sha(selected),
            "updates": sum(r["train"]["batches"] for r in history[1:]),
        },
    )
    return selected


def original_paths(root):
    folder = root / "checkpoints"
    return {
        SHARED: folder / BASE / "shared_clean.pt",
        **{key: folder / ORIGINAL / name / "final.pt" for key, name in BRANCHES.items()},
    }


def replicate(data, folder, device, seed, workers=2):
    if seed not in (123, 456):
        raise ValueError("Preserve the original seed 42")
    directory = folder / f"seed_{seed}"
    shared = train(data, directory / SHARED, device, seed, SHARED, CLEAN_EPOCHS, workers=workers)
    return {
        SHARED: shared,
        **{
            branch: train(
                data,
                directory / branch,
                device,
                seed,
                branch,
                15,
                base_path=shared,
                workers=workers,
            )
            for branch in BRANCHES
        },
    }
