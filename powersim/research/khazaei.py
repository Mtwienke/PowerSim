"""Train a selected Khazaei–Zhao solver on the shared reference labels."""
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from ..core.artifacts import artifact_hash, write_json
from ..instance_generation.active_set_data import load_active_set_split
from ..solvers.active_set_nn.model import fit as fit_nn
from ..solvers.khazaei.classifier import ActiveSetClassifier
from ..solvers.lda.model import fit as fit_lda
from ..solvers.svm.model import fit as fit_svm
from ..solvers.xgboost.model import fit as fit_xgboost

FIT_CLASSIFIERS = {"lda": fit_lda, "svm": fit_svm, "nn": fit_nn, "xgboost": fit_xgboost}
CLASS_LIMITS = {"svm": 134, "xgboost": 71}
DEFAULT_EPOCHS = 200


def training_settings(algorithm, seed, max_classes=None, epochs=DEFAULT_EPOCHS):
    if algorithm not in FIT_CLASSIFIERS:
        raise ValueError(f"Unknown classifier: {algorithm}")
    if max_classes is not None and (type(max_classes) is not int or max_classes < 1):
        raise ValueError("max_classes must be a positive integer")
    if type(seed) is not int or not 0 <= seed < 2**32 or type(epochs) is not int or epochs < 1:
        raise ValueError("seed must be a 32-bit unsigned integer and epochs must be positive")
    return {"algorithm": algorithm, "seed": seed,
            "max_classes": max_classes if max_classes is not None else CLASS_LIMITS.get(algorithm),
            "epochs": epochs if algorithm == "nn" else None}


def train_classifier(dataset, output, *, algorithm="lda", max_classes=None, seed=2026, epochs=DEFAULT_EPOCHS):
    """Fit on the train split only and store a locally trusted joblib artifact."""
    import joblib

    settings = training_settings(algorithm, seed, max_classes, epochs)
    dataset, output = Path(dataset), Path(output)
    if output.exists():
        raise FileExistsError(output)
    manifest, x, labels = load_active_set_split(dataset, "train")
    if not labels:
        raise ValueError("No valid training labels")
    histogram = Counter(labels)
    classes = tuple(sorted(histogram, key=lambda label: (-histogram[label], label))[:settings["max_classes"]])
    ids = {label: i for i, label in enumerate(classes)}
    y = np.array([ids.get(label, -1) for label in labels])
    keep = y >= 0
    started = perf_counter()
    estimator = None
    if len(classes) > 1:
        estimator = FIT_CLASSIFIERS[algorithm](x[keep], y[keep], seed=seed, epochs=epochs)
    fit_seconds = perf_counter() - started
    classifier = ActiveSetClassifier(algorithm, manifest["model_id"], tuple(manifest["bus_ids"]),
                                     tuple(manifest["generator_ids"]), tuple(manifest["branch_ids"]),
                                     classes, estimator, artifact_hash(dataset / "manifest.json"))
    output.mkdir(parents=True, exist_ok=False)
    joblib.dump(classifier, output / "model.joblib")
    report = {
        **settings, "model_id": classifier.model_id, "training_classes": len(histogram),
        "retained_classes": len(classes), "training_samples": len(labels),
        "retained_training_samples": int(keep.sum()), "fit_seconds": fit_seconds,
        "source_manifest_sha256": classifier.source_manifest_hash,
        "model_sha256": artifact_hash(output / "model.joblib"),
        "versions": {"scikit-learn": version("scikit-learn"), "joblib": version("joblib"),
                     "xgboost": version("xgboost") if algorithm == "xgboost" and estimator is not None else None},
    }
    write_json(output / "training.json", report)
    return report
