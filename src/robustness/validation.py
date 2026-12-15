"""Compare training runs and select the continuation duration using validation results."""

import pandas as pd

from .corruptions import Plan
from .data import BASE, BRANCHES, ORIGINAL, read_json, sha
from .models import load
from .training import original_paths, train


def reference_runs(root):
    paths = original_paths(root)
    config = read_json(root / "reports" / ORIGINAL / "continuation_comparison.json")["config"]
    for key in BRANCHES:
        state = load(paths[key])
        if state["config"] != config or state["epoch"] != 15 or state["branch"] != BRANCHES[key]:
            raise ValueError(f"Incorrect original {key} checkpoint")
    return {key: paths[key] for key in BRANCHES}


def history_table(paths, seed=42):
    rows = []
    for (model, budget), path in paths.items():
        state = load(path)
        if state["epoch"] != budget or len(state["history"]) != budget + 1:
            raise ValueError(f"Missing epochs for {model} at {budget}")
        for row in state["history"][1:]:
            clean = row["clean_validation"]
            corrupted = row["corrupted_validation"]
            fit = row["train"]
            rows.append(
                {
                    "seed": seed,
                    "model": model,
                    "budget": budget,
                    "epoch": row["epoch"],
                    "train_accuracy": fit["accuracy"],
                    "train_loss": fit["loss"],
                    "clean_accuracy": clean["accuracy"],
                    "clean_loss": clean["loss"],
                    "corrupt_accuracy": corrupted["accuracy"],
                    "corrupt_loss": corrupted["loss"],
                    "training_seconds": fit["seconds"],
                    "validation_seconds": clean["seconds"] + corrupted["seconds"],
                    "steps": fit["batches"],
                    "hardware": row["environment"].get("gpu") or row["environment"].get("hardware"),
                }
            )
    return pd.DataFrame(rows)


def endpoints(history):
    rows = []
    for (seed, model, budget), group in history.groupby(["seed", "model", "budget"]):
        final = group.iloc[-1]
        rows.append(
            {
                "seed": seed,
                "model": model,
                "budget": budget,
                "clean_accuracy": final.clean_accuracy,
                "clean_error": 1 - final.clean_accuracy,
                "corrupt_accuracy": final.corrupt_accuracy,
                "corrupt_error": 1 - final.corrupt_accuracy,
                "gap_pp": 100 * (final.clean_accuracy - final.corrupt_accuracy),
                "clean_loss_rise": final.clean_loss - group.clean_loss.min(),
                "corrupt_loss_rise": final.corrupt_loss - group.corrupt_loss.min(),
                "training_seconds": group.training_seconds.sum(),
                "validation_seconds": group.validation_seconds.sum(),
                "updates": group.steps.sum(),
                "hardware": ", ".join(group.hardware.unique()),
            }
        )
    return pd.DataFrame(rows)


def select_duration(results, limit_pp=2.0):
    if (
        set(zip(results.model, results.budget)) != {(m, b) for m in BRANCHES for b in (5, 10, 15)}
        or len(results) != 9
    ):
        raise ValueError("Incomplete duration comparison")
    control = results.query("model=='A'").set_index("budget")
    if not results.budget.map(control.updates).equals(results.updates):
        raise ValueError("Unequal update budgets")
    frame = results.copy()
    frame["clean_cost_pp"] = 100 * (frame.budget.map(control.clean_accuracy) - frame.clean_accuracy)
    frame["gain_pp"] = 100 * (frame.corrupt_accuracy - frame.budget.map(control.corrupt_accuracy))
    frame["eligible"] = (
        (frame.model != "A") & (frame.clean_cost_pp <= limit_pp + 1e-10) & (frame.gain_pp > 0)
    )
    frame["selected"] = False
    ranked = frame[frame.eligible].sort_values(
        ["corrupt_accuracy", "budget", "clean_accuracy", "model"],
        ascending=[False, True, False, True],
    )
    if len(ranked):
        frame.loc[ranked.index[0], "selected"] = True
    return frame


def durations(root, folder, data, device, workers):
    base = original_paths(root)["shared"]
    paths = {(m, 15): path for m, path in reference_runs(root).items()}
    for budget in (5, 10):
        for model in BRANCHES:
            paths[model, budget] = train(
                data,
                folder / f"epochs_{budget}" / model,
                device,
                42,
                model,
                budget,
                base_path=base,
                workers=workers,
            )
    history = history_table(paths)
    results = select_duration(endpoints(history))
    for (model, budget), path in paths.items():
        config = load(path)["config"]
        plan = Plan(data.labels[data.train], budget)
        if config["plan_sha256"] != plan.digest(data.train, data.val, data.conditions) or config[
            "base_sha256"
        ] != sha(base):
            raise ValueError("Unexpected duration plan or checkpoint")
        results.loc[(results.model == model) & (results.budget == budget), "sha256"] = sha(path)
    return history, results


def shared_history(root, paths):
    records = []
    for seed, models in paths.items():
        path = models["shared"]
        summary = read_json(
            root / "reports" / BASE / "clean_training_summary.json"
            if seed == 42
            else path.parent / "summary.json"
        )
        selected = summary["selected_epoch"]
        rows = summary["history"][1:]
        if len(rows) != 30 or load(path)["epoch"] != selected:
            raise ValueError("Incomplete shared run")
        for row in rows:
            val = row["validation" if seed == 42 else "clean_validation"]
            records.append(
                {
                    "seed": seed,
                    "epoch": row["epoch"],
                    "selected": selected == row["epoch"],
                    "train_accuracy": row["train"]["accuracy"],
                    "train_loss": row["train"]["loss"],
                    "clean_accuracy": val["accuracy"],
                    "clean_error": 1 - val["accuracy"],
                    "clean_loss": val["loss"],
                    "training_seconds": row["train"]["seconds"],
                    "validation_seconds": val["seconds"],
                }
            )
    return pd.DataFrame(records)
