"""Learn ranked active sets from PowerSim's saved DC-OPF labels."""
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from ...core.active_set import ActiveSet
from ...core.artifacts import artifact_hash, read_json, write_json
from ...core.problem import OPFInstance

ALGORITHMS = ("lda", "svm", "nn", "xgboost")
CLASS_LIMITS = {"svm": 134, "xgboost": 71}


@dataclass(frozen=True)
class _LDA:
    coefficients: np.ndarray
    intercepts: np.ndarray

    @classmethod
    def fit(cls, x, y, count):
        """Shared within-class covariance with a small diagonal floor for singular data."""
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        standardized = scaler.fit_transform(x)
        means = np.stack([standardized[y == i].mean(axis=0) for i in range(count)])
        residuals = standardized - means[y]
        covariance = residuals.T @ residuals / len(x)
        covariance.flat[::covariance.shape[0]+1] += 1e-9
        coefficients = np.linalg.solve(covariance, means.T)
        priors = np.bincount(y, minlength=count) / len(y)
        intercepts = np.log(priors) - .5 * (means * coefficients.T).sum(axis=1)
        coefficients = coefficients / scaler.scale_[:, None]
        return cls(coefficients, intercepts - scaler.mean_ @ coefficients)

    def decision_function(self, x):
        return x @ self.coefficients + self.intercepts


@dataclass(frozen=True)
class ActiveSetClassifier:
    algorithm: str
    model_id: str
    bus_ids: tuple[str, ...]
    generator_ids: tuple[str, ...]
    branch_ids: tuple[str, ...]
    classes: tuple[ActiveSet, ...]
    estimator: object
    source_manifest_hash: str

    def check_instance(self, instance: OPFInstance) -> None:
        ctx = instance.context
        if (ctx.physics_mode != "dc" or self.model_id != ctx.network_fingerprint
                or self.bus_ids != ctx.bus_ids or self.generator_ids != ctx.controllable_assets):
            raise ValueError("The classifier requires the same DC grid, limits, and bus/generator ordering")

    def _rank(self, loads, top_k: int) -> np.ndarray:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        x = np.asarray(loads, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.bus_ids) or not np.isfinite(x).all():
            raise ValueError("Expected one finite net load per ordered bus")
        if self.estimator is None:
            return np.zeros((len(x), 1), dtype=int)
        scores = (self.estimator.decision_function(x) if self.algorithm == "lda"
                  else self.estimator.predict_proba(x))
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite active-set classifier scores")
        return np.argsort(-scores, axis=1, kind="stable")[:, :top_k]

    def predict(self, instance: OPFInstance, *, top_k=1) -> tuple[ActiveSet, ...]:
        self.check_instance(instance)
        return tuple(self.classes[i] for i in self._rank([instance.net_load_mw], top_k)[0])


def _labeled_split(dataset, split):
    manifest = read_json(dataset / "manifest.json")
    if manifest["configuration"]["simulation"]["physics_mode"] != "dc":
        raise ValueError("Active-set classifiers require a DC dataset")
    if split not in manifest["splits"]:
        raise ValueError(f"Unknown dataset split: {split}")
    with np.load(dataset / "dataset.npz", allow_pickle=False) as arrays:
        x, lower, upper, active, flows = (arrays[f"{split}_{key}"] for key in
                                         ("x", "lower", "upper", "active_branch", "flows"))
    generator_ids, branch_ids = manifest["generator_ids"], manifest["branch_ids"]
    if (x.shape != (len(x), len(manifest["bus_ids"])) or not np.isfinite(x).all()
            or lower.shape != upper.shape or lower.shape != (len(x), len(generator_ids))
            or active.shape != flows.shape or active.shape != (len(x), len(branch_ids))
            or not np.isfinite(flows).all()):
        raise ValueError(f"Incomplete or non-finite active-set labels for {split}")
    labels = [
        ActiveSet(tuple(gid for gid, flag in zip(generator_ids, lo) if flag),
                  tuple(gid for gid, flag in zip(generator_ids, hi) if flag),
                  tuple(bid for bid, flag, flow in zip(branch_ids, ab, p) if flag and flow < 0),
                  tuple(bid for bid, flag, flow in zip(branch_ids, ab, p) if flag and flow >= 0))
        for lo, hi, ab, p in zip(lower, upper, active, flows, strict=True)
    ]
    return manifest, x, labels


def _fit(algorithm, x, y, count, seed, epochs):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if algorithm == "lda":
        return _LDA.fit(x, y, count)
    if algorithm == "svm":
        from sklearn.svm import SVC
        return make_pipeline(StandardScaler(), SVC(kernel="linear", probability=True, random_state=seed)).fit(x, y)
    if algorithm == "nn":
        from sklearn.neural_network import MLPClassifier
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(810, 810), max_iter=epochs,
                                                             random_state=seed)).fit(x, y)

    from xgboost import XGBClassifier
    return XGBClassifier(tree_method="hist", n_jobs=1, random_state=seed).fit(x, y)


def train_classifier(dataset, output, *, algorithm="lda", max_classes=None, seed=2026, epochs=200):
    """Fit on the train split only and store a locally trusted joblib artifact."""
    import joblib

    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown classifier: {algorithm}")
    if max_classes is not None and (type(max_classes) is not int or max_classes < 1):
        raise ValueError("max_classes must be a positive integer")
    if type(seed) is not int or not 0 <= seed < 2**32 or type(epochs) is not int or epochs < 1:
        raise ValueError("seed must be a 32-bit unsigned integer and epochs must be positive")
    dataset, output = Path(dataset), Path(output)
    if output.exists():
        raise FileExistsError(output)
    manifest, x, labels = _labeled_split(dataset, "train")
    if not labels:
        raise ValueError("No valid training labels")
    histogram = Counter(labels)
    limit = max_classes if max_classes is not None else CLASS_LIMITS.get(algorithm)
    classes = tuple(sorted(histogram, key=lambda label: (-histogram[label], label))[:limit])
    ids = {label: i for i, label in enumerate(classes)}
    y = np.array([ids.get(label, -1) for label in labels])
    keep = y >= 0
    started = perf_counter()
    estimator = None if len(classes) == 1 else _fit(algorithm, x[keep], y[keep], len(classes), seed, epochs)
    fit_seconds = perf_counter() - started
    classifier = ActiveSetClassifier(algorithm, manifest["model_id"], tuple(manifest["bus_ids"]),
                                     tuple(manifest["generator_ids"]), tuple(manifest["branch_ids"]),
                                     classes, estimator, artifact_hash(dataset / "manifest.json"))
    output.mkdir(parents=True, exist_ok=False)
    joblib.dump(classifier, output / "model.joblib")
    report = {
        "algorithm": algorithm, "model_id": classifier.model_id, "seed": seed, "max_classes": limit,
        "epochs": epochs if algorithm == "nn" else None, "training_classes": len(histogram),
        "retained_classes": len(classes), "training_samples": len(labels),
        "retained_training_samples": int(keep.sum()), "fit_seconds": fit_seconds,
        "source_manifest_sha256": classifier.source_manifest_hash,
        "model_sha256": artifact_hash(output / "model.joblib"),
        "versions": {"scikit-learn": version("scikit-learn"), "joblib": version("joblib"),
                     "xgboost": version("xgboost") if algorithm == "xgboost" and estimator is not None else None},
    }
    write_json(output / "training.json", report)
    return report


def load_classifier(path) -> ActiveSetClassifier:
    """Load a PowerSim classifier from a trusted training run."""
    import joblib

    classifier = joblib.load(path)
    if not isinstance(classifier, ActiveSetClassifier):
        raise ValueError("Expected a PowerSim active-set classifier")
    return classifier


def evaluate_classifier(dataset, classifier: ActiveSetClassifier, *, split="iid_test", top_k=15):
    """Measure top-k class accuracy; unseen classes count as misses."""
    dataset = Path(dataset)
    if split in ("train", "validation"):
        raise ValueError("Evaluation requires a held-out test split")
    if artifact_hash(dataset / "manifest.json") != classifier.source_manifest_hash:
        raise ValueError("Evaluate on the held-out splits of the classifier's source dataset")
    manifest, x, labels = _labeled_split(dataset, split)
    if not labels:
        raise ValueError("No valid reference labels in requested split")
    ids = {label: i for i, label in enumerate(classifier.classes)}
    truth = np.array([ids.get(label, -1) for label in labels])
    started = perf_counter()
    ranked = classifier._rank(x, top_k)
    rank_seconds = perf_counter() - started
    hits = np.logical_or.accumulate(ranked == truth[:, None], axis=1)
    return {
        "algorithm": classifier.algorithm, "split": split, "labeled_samples": len(labels),
        "requested_samples": manifest["splits"][split]["requested"],
        "unrepresented_samples": int((truth == -1).sum()),
        "top_k_accuracy": {k: float(score) for k, score in enumerate(hits.mean(axis=0), 1)},
        "batch_ranking_seconds": rank_seconds,
    }
