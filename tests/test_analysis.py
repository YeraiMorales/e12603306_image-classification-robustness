import numpy as np
import pandas as pd
import pytest

from robustness.benchmark import blocks
from robustness.data import FAMILIAR, UNSEEN
from robustness.metrics import across_seeds, conditions, confusion, intervals, scores, summarize
from robustness.plots import plot_test
from robustness.validation import select_duration


def test_classification_metrics():
    truth = np.array([0, 1, 1, 2])
    predictions = np.array([0, 0, 1, 1])
    matrix = confusion(truth, predictions)
    assert matrix.shape == (10, 10) and matrix.sum() == 4 and matrix.trace() == 2
    assert matrix[2, 1] == 1 and matrix[1, 2] == 0
    assert scores(truth == predictions) == {"views": 4, "accuracy": 0.5, "error": 0.5}
    with pytest.raises(ValueError):
        confusion(truth, np.array([0, 0, -1, 1]))
    np.testing.assert_allclose(intervals(np.ones((10, 2)), 20), 100.0)


def test_label_alignment_and_severity_order():
    targets = np.arange(10)
    labels = np.tile(targets, 5)
    images = np.repeat(np.arange(5, dtype=np.uint8), 10 * 32 * 32 * 3).reshape(-1, 32, 32, 3)
    for i, block in enumerate(blocks(images, labels, targets)):
        assert np.all(block == i)
    labels[-1] = 0
    with pytest.raises(ValueError):
        blocks(images, labels, targets)


def test_condition_and_seed_pairing(tmp_path):
    targets = np.arange(10)
    names = ["shared", "A", "B", "C"]
    matrices = {key: np.tile(targets, (4, 1)) for key in ["clean", *conditions(FAMILIAR + UNSEEN)]}
    for key in conditions(UNSEEN):
        matrices[key][2, :5] = 9
    tables = {}
    for i, seed in enumerate((42, 123, 456)):
        matrices["clean"][3, :i] = 9
        tables[seed] = summarize(seed, names, matrices, targets, bootstrap=seed == 42)
    combined = across_seeds(tables)
    paired = combined["paired_by_seed"].set_index(["comparison", "metric"])
    assert paired.loc[("C - B", "unseen"), "mean"] == 50
    assert paired.loc[("C - B", "familiar"), "mean"] == 0
    assert paired.loc[("C - B", "clean"), "sample_sd"] == pytest.approx(10)
    assert paired.loc[("C - B", "unseen_high"), "positive_seeds"] == 3
    plot_test(tmp_path, combined)
    assert (tmp_path / "severity.png").stat().st_size > 100
    matrices.pop("fog_s1")
    with pytest.raises(ValueError):
        summarize(42, names, matrices, targets)


def test_validation_objective():
    results = pd.DataFrame(
        [
            {
                "model": m,
                "budget": b,
                "updates": b * 352,
                "clean_accuracy": a,
                "corrupt_accuracy": c,
            }
            for b in [5, 10, 15]
            for m, a, c in [("A", 0.75, 0.6), ("B", 0.73, 0.7), ("C", 0.72, 0.8)]
        ]
    )
    decision = select_duration(results)
    assert decision.query("selected")[["model", "budget"]].values.tolist() == [["B", 5]]
    assert not select_duration(results, limit_pp=1).selected.any()
    with pytest.raises(ValueError):
        select_duration(results.iloc[:-1])
