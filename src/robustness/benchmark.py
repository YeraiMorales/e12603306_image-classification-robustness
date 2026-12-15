"""Verified official test arrays. Kept separate from validation and training."""

import shutil
import subprocess
import tarfile
from urllib.request import urlretrieve

import numpy as np

from .data import FAMILIAR, UNSEEN, array_hash, cifar, read_json, sha, write_json

URL = "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1"
MD5 = "56bf5dcef84df0e2308c6dcbcbbd8499"
TEST_HASH = "e54a434ec35094516eacbaac0f2f9550358d985e9d1f71b47d41d333c15ba304"


def archive(folder, cache):
    local = cache / "CIFAR-10-C.tar"
    for path in (local, folder / local.name):
        if path.is_file() and sha(path, "md5") == MD5:
            return path
    print("Downloading CIFAR-10-C (2.9 GB) to the runtime cache.", flush=True)
    part = local.with_suffix(".tar.part")
    if shutil.which("wget"):
        subprocess.run(
            [
                "wget",
                "--continue",
                "--tries=5",
                "--timeout=60",
                "--progress=dot:giga",
                "-O",
                str(part),
                URL,
            ],
            check=True,
        )
    else:
        urlretrieve(URL, part)
    if sha(part, "md5") != MD5:
        part.unlink()
        raise ValueError("CIFAR-10-C checksum mismatch. Retry the download.")
    part.replace(local)
    return local


def subset(folder, cache, kinds, name):
    destination = folder / name
    destination.mkdir(parents=True, exist_ok=True)
    names = {f"{kind}.npy" for kind in (*kinds, "labels")}
    path = destination / "manifest.json"
    manifest = read_json(path) if path.exists() else {}
    hashes = manifest.get("sha256", {})
    if manifest.get("archive_md5") == MD5 and set(hashes) == names:
        for filename, digest in hashes.items():
            local = cache / filename
            if local.is_file() and sha(local) == digest:
                continue
            if not (destination / filename).is_file():
                break
            shutil.copyfile(destination / filename, local)
            if sha(local) != digest:
                break
        else:
            return hashes
    hashes = {}
    with tarfile.open(archive(folder, cache), "r:") as source:
        for member in source:
            filename = member.name.split("/")[-1]
            if filename not in names:
                continue
            if not member.isfile() or filename in hashes:
                raise ValueError(f"Unexpected member {member.name}")
            local = cache / filename
            with source.extractfile(member) as stream, local.open("wb") as target:
                shutil.copyfileobj(stream, target, 8 * 1024 * 1024)
            hashes[filename] = sha(local)
            temp = destination / (filename + ".tmp")
            shutil.copyfile(local, temp)
            temp.replace(destination / filename)
    if set(hashes) != names:
        raise ValueError(f"Missing files {names - set(hashes)}")
    write_json(path, {"archive_url": URL, "archive_md5": MD5, "sha256": hashes})
    return hashes


def blocks(images, labels, targets):
    size = len(targets)
    if images.shape != (5 * size, 32, 32, 3) or images.dtype != np.uint8:
        raise ValueError("Invalid benchmark array")
    if not np.array_equal(labels, np.tile(targets, 5)):
        raise ValueError("Mismatched test IDs or label order")
    return np.split(images, 5)


def benchmark(root, cache, *, include_familiar):
    clean, targets = cifar(root, cache, train=False)
    if array_hash(clean, targets.astype("<i8")) != TEST_HASH:
        raise ValueError("Unexpected official test set")
    local = cache / "cifar10-c"
    local.mkdir(parents=True, exist_ok=True)
    arrays = {"clean": clean}
    groups = [(FAMILIAR, "verified_subset_v1")] if include_familiar else []
    groups.append((UNSEEN, "verified_unseen_v1"))
    for kinds, name in groups:
        subset(root / "data/cifar10-c", local, kinds, name)
        labels = np.load(local / "labels.npy", allow_pickle=False)
        for kind in kinds:
            images = np.load(local / f"{kind}.npy", mmap_mode="r", allow_pickle=False)
            for level, view in enumerate(blocks(images, labels, targets), 1):
                arrays[f"{kind}_s{level}"] = view
    return arrays, targets
