import io
import tarfile
from zipfile import ZipFile

import pytest

from robustness import benchmark
from robustness.data import bundle_results, sha, write_json


def test_verified_subset_and_cache_recovery(tmp_path, monkeypatch):
    folder = tmp_path / "drive"
    cache = tmp_path / "cache"
    cache.mkdir()
    path = cache / "CIFAR-10-C.tar"
    with tarfile.open(path, "w") as archive:
        for name in ("fog.npy", "labels.npy", "../../ignore.txt"):
            member = tarfile.TarInfo("CIFAR-10-C/" + name)
            member.size = 3
            archive.addfile(member, io.BytesIO(b"abc"))
    monkeypatch.setattr(benchmark, "MD5", sha(path, "md5"))
    hashes = benchmark.subset(folder, cache, ["fog"], "test")
    assert set(hashes) == {"fog.npy", "labels.npy"}
    (cache / "fog.npy").write_bytes(b"bad")
    monkeypatch.setattr(benchmark, "archive", lambda *a: pytest.fail("unnecessary download"))
    assert benchmark.subset(folder, cache, ["fog"], "test") == hashes
    assert (cache / "fog.npy").read_bytes() == b"abc"
    assert not list(tmp_path.rglob("ignore.txt"))


def test_submission_archive(tmp_path):
    write_json(tmp_path / "reports/old/summary.json", {})
    write_json(tmp_path / "results/new/info.json", {})
    for suffix in ("npz", "pkl", "pt", "joblib", "npy"):
        (tmp_path / f"results/new/dataset.{suffix}").write_bytes(b"excluded")
    write_json(tmp_path / "checkpoints/seed123/B/summary.json", {"sha256": "example"})
    with ZipFile(bundle_results(tmp_path)) as archive:
        assert set(archive.namelist()) == {
            "results/new/info.json",
            "reports/old/summary.json",
            "results/run_metadata/seed123/B/summary.json",
        }
