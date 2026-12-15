import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter
from torchvision.transforms import Compose, Normalize, ToTensor

from robustness.corruptions import Plan, corrupt, validation_conditions
from robustness.data import check_split, hog_descriptor, normalize


def test_independent_stratified_partitions():
    labels = np.tile(np.arange(10), 5000)
    train, val = np.arange(45000), np.arange(45000, 50000)
    check_split(labels, train, val)
    with pytest.raises(ValueError):
        check_split(labels, train, val - 1)
    labels[0] = 1
    with pytest.raises(ValueError):
        check_split(labels, train, val)
    conditions = validation_conditions(labels[val])
    for label in range(10):
        assert np.all(np.bincount(conditions[labels[val] == label]) == 50)


def test_feature_parity():
    images = np.random.default_rng(1).integers(256, size=(3, 32, 32, 3), dtype=np.uint8)
    stats = {"mean": [0.1, 0.2, 0.3], "std": [0.5, 0.7, 0.9]}
    transform = Compose([ToTensor(), Normalize(**stats)])
    expected = torch.stack([transform(image) for image in images])
    torch.testing.assert_close(normalize(images, stats, "cpu"), expected)
    features = hog_descriptor(images[0])
    assert features.shape == (1764,) and np.isfinite(features).all()
    assert hog_descriptor(images[1], 8).shape == (324,)
    assert not hog_descriptor(np.zeros_like(images[0])).any()
    with pytest.raises(ValueError):
        hog_descriptor(images[0].astype(float))


@pytest.mark.parametrize("level", range(5))
def test_exact_corruption_parameters(level):
    image = np.random.default_rng(5).integers(256, size=(32, 32, 3), dtype=np.uint8)
    original = image.copy()
    pixels = image / 255.0
    sigma = [0.4, 0.6, 0.7, 0.8, 1.0][level]
    noise = [0.04, 0.06, 0.08, 0.09, 0.10][level]
    for kind, expected in enumerate(
        [
            pixels + np.random.default_rng(42).normal(0, noise, pixels.shape),
            gaussian_filter(pixels, (sigma, sigma, 0), mode="nearest", truncate=4.0),
        ]
    ):
        result = corrupt(image, kind, level, 42)
        assert result.shape == image.shape and result.dtype == np.uint8
        np.testing.assert_array_equal(result, (np.clip(expected, 0, 1) * 255).astype(np.uint8))
        np.testing.assert_array_equal(result, corrupt(image, kind, level, 42))
    np.testing.assert_array_equal(original, image)
    with pytest.raises(ValueError):
        corrupt(image, 0, -1, 42)


@pytest.mark.parametrize("epochs", [5, 10, 15])
def test_exposure_for_every_image_slot_and_severity(epochs):
    labels = np.repeat(np.arange(10), 20)
    plan = Plan(labels, epochs)

    def views(branch):
        rows = []
        for epoch in range(1, epochs + 1):
            kinds, levels, slot = plan.at(branch, epoch)
            for label in range(10):
                assert kinds[labels == label].sum() == 10
            if branch == "C":
                assert np.all(levels == (epoch - 1) // (epochs // 5))
            rows.append(slot * 10 + kinds * 5 + levels)
        return np.sort(rows, axis=0)

    np.testing.assert_array_equal(views("B"), views("C"))
    np.testing.assert_array_equal(views("C"), views("reverse"))
    assert plan.at("A", 1)[0] is None
    with pytest.raises(ValueError):
        plan.at("C", epochs + 1)
    with pytest.raises(ValueError):
        Plan(labels, 6)
