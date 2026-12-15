"""Plot and export measured results without embedding conclusions in advance."""

import matplotlib.pyplot as plt
import numpy as np

from .data import CLASSES
from .metrics import GROUPS

COLORS = {"HOG": "#687381", "shared": "#7351b8", "A": "#1868aa", "B": "#bf580b", "C": "#008167"}


def finish(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=165, bbox_inches="tight")
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def export(folder, tables):
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(folder / f"{name}.csv", index=False)


def plot_test(folder, tables):
    export(folder, tables)
    metrics = tables["metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained", sharey=True)
    for ax, family in zip(axes, GROUPS):
        for model, frame in metrics.groupby("model", sort=False):
            values = frame.pivot(index="seed", columns="metric", values="accuracy")
            values = 100 * values[[f"{family}_s{i}" for i in range(1, 6)]]
            ax.errorbar(
                range(1, 6),
                values.mean(),
                yerr=values.std() if len(values) > 1 else None,
                label=model,
                color=COLORS[model],
                marker="o",
                capsize=3,
            )
        ax.set(title=family.title() + " corruptions", xticks=range(1, 6), xlabel="Severity")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Accuracy (%)")
    axes[-1].legend()
    finish(fig, folder, "severity")
    if "paired_by_seed" in tables:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
        data = tables["paired"].query("comparison == 'C - B'")
        for ax, family in zip(axes, GROUPS):
            for seed, rows in data.groupby("seed"):
                series = rows.set_index("metric").difference_pp
                ax.plot(
                    range(1, 6),
                    [series[f"{family}_s{s}"] for s in range(1, 6)],
                    "o-",
                    label=str(seed),
                )
            ax.axhline(0, color="gray", ls="--")
            ax.set(title=family.title(), xlabel="Severity", xticks=range(1, 6))
        axes[0].set_ylabel("C minus B accuracy (pp)")
        axes[1].legend(title="Training seed")
        finish(fig, folder, "paired_severity")


def examples(folder, arrays, targets, matrices, models):
    # Fixed first qualifying example in test order, without hand-picking visually easy cases.
    fig, axes = plt.subplots(3, 3, figsize=(10, 8), layout="constrained")
    for row, kind in enumerate(GROUPS["unseen"]):
        key = kind + "_s5"
        b, c = (matrices[key][models.index(model)] == targets for model in ("B", "C"))
        for ax, mask, title in zip(
            axes[row], (b & c, b & ~c, ~b & c), ("Both correct", "Only B correct", "Only C correct")
        ):
            ax.axis("off")
            ids = np.flatnonzero(mask)
            if not len(ids):
                ax.set_title("No matching image")
                continue
            i = ids[0]
            ax.imshow(arrays[key][i], interpolation="nearest")
            ax.set_title(f"{kind} · {title}\n#{i}  true {CLASSES[targets[i]]}", fontsize=10)
            ax.text(
                0.5,
                -0.05,
                "   ".join(
                    f"{m} → {CLASSES[matrices[key][models.index(m), i]]}" for m in ("B", "C")
                ),
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=9,
            )
    finish(fig, folder, "unseen_examples")


def plot_history(folder, history):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for (model, budget), rows in history.groupby(["model", "budget"]):
        for ax, column in zip(axes, ("clean_loss", "corrupt_accuracy")):
            ax.plot(
                rows.epoch,
                rows[column],
                label=f"{model} · {budget}",
                color=COLORS.get(model),
                linestyle={5: ":", 10: "--", 15: "-"}.get(budget, "-"),
            )
    for ax, title in zip(axes, ("Clean validation loss", "Corrupted validation accuracy")):
        ax.set(xlabel="Continuation epoch", title=title)
        ax.grid(alpha=0.2)
    axes[1].legend(ncol=3, fontsize=8)
    finish(fig, folder, "learning_curves")
