"""Optional experiments using only notebook 01's training and validation images."""

import warnings
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from .corruptions import VAL_SEED, corrupt
from .data import SVM, hog_descriptor, read_json, write_json
from .training import original_paths, train


def variants(root, folder, data, device, workers):
    paths = original_paths(root)
    runs = {(m, 15): paths[m] for m in ("A", "B", "C")}
    for branch in ("reverse", "mixed", "decay", "cosine"):
        runs[branch, 15] = train(
            data,
            folder / branch,
            device,
            42,
            branch,
            15,
            base_path=paths["shared"],
            workers=workers,
        )
    return runs


def hog_search(root, folder, data):
    baseline = read_json(root / "reports" / SVM / "hog_svm_summary.json")
    rows = [dict(cell=4, **record) for record in baseline["candidates"]]

    def features(ids, conditions=None):
        output = []
        for i, index in enumerate(ids):
            image = data.images[index]
            if conditions is not None:
                kind, level = divmod(int(conditions[i]), 5)
                image = corrupt(image, kind, level, [VAL_SEED, int(index), 0, level])
            output.append(hog_descriptor(image, 8))
        return np.stack(output)

    train_features = features(data.train)
    val_features = features(data.val)
    corrupt_features = features(data.val, data.conditions)
    for value in (0.01, 0.1, 1.0):
        classifier = LinearSVC(C=value, dual=False, random_state=42, max_iter=5000, tol=1e-4)
        with threadpool_limits(limits=2), warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", ConvergenceWarning)
            start = perf_counter()
            classifier.fit(train_features, data.labels[data.train])
            elapsed = perf_counter() - start
            converged = not any(issubclass(w.category, ConvergenceWarning) for w in captured)
            rows.append(
                {
                    "cell": 8,
                    "C": value,
                    "converged": converged,
                    "fit_seconds": elapsed,
                    "clean_validation": {
                        "accuracy": classifier.score(val_features, data.labels[data.val])
                    },
                    "corrupted_validation": {
                        "accuracy": classifier.score(corrupt_features, data.labels[data.val])
                    },
                }
            )
    write_json(folder / "hog_search.json", rows)
    frame = pd.json_normalize(rows)[
        ["cell", "C", "fit_seconds", "converged", "clean_validation.accuracy"]
    ]
    frame["selected"] = False
    best = frame[frame.converged].sort_values(
        ["clean_validation.accuracy", "C", "cell"], ascending=[False, True, False]
    )
    if len(best):
        frame.loc[best.index[0], "selected"] = True
    return frame
