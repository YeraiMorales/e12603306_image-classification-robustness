"""Training views. Levels and corruption IDs are zero-based internally, as in 03."""

import numpy as np
from scipy.ndimage import gaussian_filter

from .data import array_hash

NOISE = (0.04, 0.06, 0.08, 0.09, 0.10)
BLUR = (0.4, 0.6, 0.7, 0.8, 1.0)
PLAN_SEED = 314
VAL_SEED = 2718


def corrupt(image, kind, level, seed):
    if level not in range(5) or kind not in (0, 1):
        raise ValueError("Invalid training condition")
    pixels = image.astype(np.float64) / 255
    if kind == 0:
        changed = pixels + np.random.default_rng(seed).normal(0, NOISE[level], pixels.shape)
    else:
        changed = gaussian_filter(
            pixels, (BLUR[level], BLUR[level], 0), mode="nearest", truncate=4.0
        )
    return (np.clip(changed, 0, 1) * 255).astype(np.uint8)


def validation_conditions(labels):
    rng = np.random.default_rng(VAL_SEED)
    conditions = np.empty(len(labels), dtype=np.int8)
    for label in range(10):
        ids = np.flatnonzero(labels == label)
        if len(ids) % 10:
            raise ValueError("Each class must divide evenly over ten conditions.")
        conditions[ids] = rng.permutation(np.repeat(np.arange(10), len(ids) // 10))
    return conditions


class Plan:
    """One type per image and slot. Only the order of its five levels changes."""

    def __init__(self, labels, epochs):
        if epochs not in (5, 10, 15):
            raise ValueError("Use a complete 5, 10 or 15 epoch schedule.")
        self.epochs = epochs
        self.slots = epochs // 5
        rng = np.random.default_rng(PLAN_SEED)
        self.types = np.empty((len(labels), self.slots), dtype=np.int8)
        for slot in range(self.slots):
            for label in range(10):
                ids = rng.permutation(np.flatnonzero(labels == label))
                self.types[ids[: len(ids) // 2], slot] = 0
                self.types[ids[len(ids) // 2 :], slot] = 1
        self.order = np.argsort(rng.random((len(labels), self.slots, 5)), axis=2).astype(np.int8)
        if not np.all(np.sort(self.order, axis=2) == np.arange(5)):
            raise ValueError("Incomplete severity plan")

    def digest(self, train, val, conditions):
        return array_hash(train, val, self.types, self.order, conditions)

    def at(self, branch, epoch):
        if not 1 <= epoch <= self.epochs:
            raise ValueError("Epoch outside schedule")
        if branch == "A":
            return None, None, 0
        block, slot = divmod(epoch - 1, self.slots)
        kinds = self.types[:, slot]
        if branch == "B":
            levels = self.order[:, slot, block]
        elif branch in ("C", "reverse"):
            levels = np.full(len(kinds), block if branch == "C" else 4 - block, dtype=np.int8)
        else:
            raise ValueError(f"Unknown strategy {branch}")
        return kinds, levels, slot

    def counts(self):
        totals = {}
        for branch in ("B", "C"):
            counts = np.zeros(10, dtype=int)
            for epoch in range(1, self.epochs + 1):
                kinds, levels, _ = self.at(branch, epoch)
                counts += np.bincount(5 * kinds + levels, minlength=10)
            totals[branch] = counts.reshape(2, 5).tolist()
        if totals["B"] != totals["C"]:
            raise ValueError("Unequal corruption exposure")
        return totals
