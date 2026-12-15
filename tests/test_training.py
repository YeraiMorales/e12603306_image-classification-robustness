import numpy as np
import pytest
import torch

from robustness.evaluation import evaluate
from robustness.models import SmallCNN, frozen, initialize, load
from robustness.training import Partitions, Views, loader, run_epoch, selected_epoch, train
from robustness.validation import endpoints, history_table, select_duration

CPU = torch.device("cpu")


@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    return Partitions(
        rng.integers(256, size=(30, 32, 32, 3), dtype=np.uint8),
        np.tile(np.arange(10), 3),
        np.arange(20),
        np.arange(20, 30),
        {"mean": [0.5] * 3, "std": [0.25] * 3},
        np.arange(10),
    )


def test_selection_by_minimum_loss_excludes_epoch_zero():
    rows = [
        {"epoch": i, "clean_validation": {"loss": value}}
        for i, value in enumerate([0, 0.6, 0.4, 0.4, 0.8])
    ]
    assert selected_epoch(rows) == 2


@pytest.mark.training
def test_train_one_cpu_epoch_and_infer(data):
    torch.manual_seed(42)
    model = SmallCNN()
    assert sum(p.numel() for p in model.parameters()) == 113738
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    batches = loader(Views(data, data.train), 43, CPU, 0, True)
    initial = model.classifier.weight.detach().clone()
    result = run_epoch(model, batches, optimizer)
    assert result["images"] == 20 and result["batches"] == 1
    assert np.isfinite(result["loss"]) and result["error"] == 1 - result["accuracy"]
    assert not torch.equal(initial, model.classifier.weight)
    before = model.classifier.weight.detach().clone()
    run_epoch(model, batches)
    assert torch.equal(before, model.classifier.weight) and not model.training
    assert model(next(iter(batches))[0]).shape == (20, 10)


@pytest.mark.training
def test_resume_branches_and_cache(tmp_path, data, monkeypatch):
    base = train(data, tmp_path / "base", CPU, 123, "shared", 2, workers=0)
    state = load(base)
    reference = state["optimizer_state_dict"]["state"][0]["exp_avg"].clone()
    model, optimizer = initialize(CPU, 32, 0.0003, state)
    assert optimizer.param_groups[0]["lr"] == 0.0003
    assert torch.equal(optimizer.state[next(model.parameters())]["exp_avg"], reference)
    run_epoch(model, loader(Views(data, data.train), 1, CPU, 0), optimizer)
    assert torch.equal(reference, state["optimizer_state_dict"]["state"][0]["exp_avg"])

    def fit(folder, branch="B", epochs=15):
        return train(data, tmp_path / folder, CPU, 123, branch, epochs, base_path=base, workers=0)

    path = fit("B")
    final = load(path)
    assert final["epoch"] == 15
    assert not frozen(final, CPU).training
    # Simulate a disconnect directly after a checkpoint has been persisted.
    from robustness import training

    real_save = training.save

    def interrupt(file, state):
        real_save(file, state)
        if state["epoch"] == 2:
            raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(training, "save", interrupt)
        with pytest.raises(InterruptedError):
            fit("restart")
    resumed = load(fit("restart"))
    for name, value in final["model_state_dict"].items():
        assert torch.equal(value, resumed["model_state_dict"][name])
    with pytest.raises(ValueError):
        fit("restart", "C")
    paths = {"shared": base, "B": path}
    arrays = {"clean": data.images}
    args = (tmp_path, tmp_path / "predictions", paths, arrays, data.labels, CPU, 123)
    first = evaluate(*args)
    assert first["clean"].shape == (2, 30)
    monkeypatch.setattr("robustness.evaluation.infer", lambda *a: pytest.fail("cache missed"))
    np.testing.assert_array_equal(evaluate(*args)["clean"], first["clean"])
    arrays["clean"] = data.images[::-1]
    with pytest.raises(ValueError):
        evaluate(*args)


@pytest.mark.training
def test_all_durations(tmp_path, data):
    base = train(data, tmp_path / "base", CPU, 42, "shared", 1, workers=0)
    paths = {
        (m, b): train(data, tmp_path / f"{m}{b}", CPU, 42, m, b, workers=0, base_path=base)
        for m in "ABC"
        for b in (5, 10, 15)
    }
    history = history_table(paths)
    assert len(history) == 90
    results = select_duration(endpoints(history))
    assert len(results) == 9
    for budget in (5, 10, 15):
        assert (results.query("budget==@budget").updates == budget).all()
        assert len({load(paths[m, budget])["config"]["plan_sha256"] for m in "ABC"}) == 1
