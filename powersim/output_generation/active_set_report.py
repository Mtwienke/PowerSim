"""Evaluate and compare active-set classifiers on the same held-out labels."""
from pathlib import Path
from time import perf_counter

import numpy as np

from ..core.artifacts import artifact_hash
from ..instance_generation.active_set_data import load_active_set_split
from ..solvers.khazaei.classifier import ActiveSetClassifier, load_classifier, resolve_classifier_path


def _score(classifier, loads, labels, top_k):
    ids = {label: i for i, label in enumerate(classifier.classes)}
    truth = np.array([ids.get(label, -1) for label in labels])
    started = perf_counter()
    ranked = classifier.rank(loads, top_k)
    rank_seconds = perf_counter() - started
    hits = np.logical_or.accumulate(ranked == truth[:, None], axis=1)
    return {
        "algorithm": classifier.algorithm,
        "unrepresented_samples": int((truth == -1).sum()),
        "top_k_accuracy": {k: float(score) for k, score in enumerate(hits.mean(axis=0), 1)},
        "batch_ranking_seconds": rank_seconds,
    }


def _evaluate(dataset, classifiers, split, top_k, dispatch):
    if split in ("train", "validation"):
        raise ValueError("Evaluation requires a held-out test split")
    source = artifact_hash(Path(dataset) / "manifest.json")
    if any(classifier.source_manifest_hash != source for classifier in classifiers):
        raise ValueError("Evaluate on the held-out splits of each classifier's source dataset")
    manifest, x, labels = load_active_set_split(dataset, split)
    if not labels:
        raise ValueError("No valid reference labels in requested split")
    shared = {"split": split, "labeled_samples": len(labels),
              "requested_samples": manifest["splits"][split]["requested"]}
    reports = [_score(classifier, x, labels, top_k) for classifier in classifiers]
    if dispatch:
        from .active_set_dispatch import evaluate_dispatches

        shared["dispatch"] = evaluate_dispatches(dataset, manifest, split, x, labels, classifiers, top_k)
    return shared, reports


def evaluate_classifier(dataset, classifier: ActiveSetClassifier, *, split="iid_test", top_k=15, dispatch=False):
    """Measure top-k class accuracy; unseen classes count as misses."""
    shared, [report] = _evaluate(dataset, (classifier,), split, top_k, dispatch)
    return {**shared, **report}


def compare_classifiers(dataset, model_paths, *, split="iid_test", top_k=15, dispatch=False):
    """Combine scores for saved model artifacts in one report."""
    paths = tuple(resolve_classifier_path(path, dataset=dataset) for path in model_paths)
    if not paths:
        raise ValueError("Provide at least one model to compare")
    classifiers = tuple(load_classifier(path) for path in paths)
    shared, reports = _evaluate(dataset, classifiers, split, top_k, dispatch)
    return {**shared, "models": [{"model": str(path), **report} for path, report in zip(paths, reports, strict=True)]}
