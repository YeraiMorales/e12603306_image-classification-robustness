"""Robustness estimates. The unit of pairing is the source image, then the training seed."""

import numpy as np
import pandas as pd

from .data import CLASSES, FAMILIAR, UNSEEN

GROUPS = {"familiar": FAMILIAR, "unseen": UNSEEN}
PAIRS = [("shared", "HOG"), ("A", "shared"), ("B", "A"), ("C", "A"), ("C", "B")]


def conditions(kinds, levels=range(1, 6)):
    return [f"{kind}_s{s}" for kind in kinds for s in levels]


def confusion(targets, predictions):
    targets = np.asarray(targets)
    predictions = np.asarray(predictions)
    if (
        targets.shape != predictions.shape
        or targets.size == 0
        or any(
            not np.issubdtype(a.dtype, np.integer) or a.min() < 0 or a.max() > 9
            for a in (targets, predictions)
        )
    ):
        raise ValueError("Invalid class vectors")
    return np.bincount((10 * targets + predictions).ravel(), minlength=100).reshape(10, 10)


def scores(correct):
    if correct.dtype != np.bool_ or not correct.size:
        raise ValueError("Expected non-empty correctness array")
    value = float(correct.mean())
    return {"views": correct.size, "accuracy": value, "error": 1 - value}


def intervals(deltas, reps=2000):
    # Reuse the same image IDs across all paired contrasts and all views.
    rng = np.random.default_rng(2026)
    count = len(deltas)
    samples = np.empty((reps, deltas.shape[1]))
    for start in range(0, reps, 32):
        chunk = samples[start : start + 32]
        ids = rng.integers(count, size=(len(chunk), count))
        weights = np.stack([np.bincount(row, minlength=count) for row in ids])
        chunk[:] = 100 * (weights @ deltas) / count
    return np.quantile(samples, [0.025, 0.975], axis=0)


def summarize(seed, models, matrices, targets, *, bootstrap=False):
    expected = ["clean", *conditions(FAMILIAR + UNSEEN)]
    if set(matrices) != set(expected):
        raise ValueError("Incomplete corruption grid")
    groups = {"clean": ["clean"]}
    for family, kinds in GROUPS.items():
        groups[family] = conditions(kinds)
        groups[family + "_high"] = conditions(kinds, [4, 5])
        for s in range(1, 6):
            groups[f"{family}_s{s}"] = conditions(kinds, [s])
        for kind in kinds:
            groups[kind] = conditions([kind])
    groups.update({key: [key] for key in expected[1:]})
    clean = (matrices["clean"] == targets).mean(axis=1)
    results, classes, counts, paired, deltas = [], [], [], [], []
    for metric, keys in groups.items():
        predictions = np.stack([matrices[key] for key in keys], axis=1)
        correct = predictions == targets
        for i, model in enumerate(models):
            row = dict(seed=seed, model=model, metric=metric, **scores(correct[i]))
            results.append(dict(**row, gap_pp=100 * (clean[i] - row["accuracy"])))
            if metric in ("clean", "familiar", "unseen"):
                matrix = confusion(np.broadcast_to(targets, predictions[i].shape), predictions[i])
                for label, name in enumerate(CLASSES):
                    classes.append(
                        {
                            "seed": seed,
                            "model": model,
                            "metric": metric,
                            "label": name,
                            "accuracy": matrix[label, label] / matrix[label].sum(),
                        }
                    )
                    counts.append(
                        dict(
                            seed=seed,
                            model=model,
                            metric=metric,
                            actual=name,
                            **dict(zip(CLASSES, matrix[label], strict=True)),
                        )
                    )
        for left, right in PAIRS:
            if right not in models:
                continue
            reference = correct[models.index(right)]
            delta = correct[models.index(left)].mean(axis=0) - reference.mean(axis=0)
            error = 1 - reference.mean()
            paired.append(
                {
                    "seed": seed,
                    "comparison": f"{left} - {right}",
                    "metric": metric,
                    "difference_pp": 100 * delta.mean(),
                    "relative_error_reduction_pct": 100 * delta.mean() / error if error else np.nan,
                }
            )
            if bootstrap and metric in (
                "clean",
                "familiar",
                "unseen",
                "familiar_high",
                "unseen_high",
                *UNSEEN,
            ):
                deltas.append((len(paired) - 1, delta))
    if deltas:
        low, high = intervals(np.column_stack([d for _, d in deltas]))
        for (index, _), lo, hi in zip(deltas, low, high, strict=True):
            paired[index].update(ci95_low_pp=lo, ci95_high_pp=hi)
    return {
        name: pd.DataFrame(rows)
        for name, rows in {
            "metrics": results,
            "paired": paired,
            "classes": classes,
            "confusion": counts,
        }.items()
    }


def across_seeds(tables):
    combined = {
        key: pd.concat([tables[s][key] for s in (42, 123, 456)], ignore_index=True)
        for key in tables[42]
    }
    for key, by, value in [
        ("metrics", "model", "accuracy"),
        ("paired", "comparison", "difference_pp"),
    ]:
        data = combined[key]
        pivot = data.pivot(index=[by, "metric"], columns="seed", values=value)
        if pivot.isna().any().any() or set(pivot.columns) != {42, 123, 456}:
            raise ValueError("Incomplete paired runs")
        summary = pivot.assign(mean=pivot.mean(axis=1), sample_sd=pivot.std(axis=1, ddof=1))
        if key == "paired":
            summary["positive_seeds"] = (pivot > 0).sum(axis=1)
        combined[key + "_by_seed"] = summary.reset_index()
    return combined
