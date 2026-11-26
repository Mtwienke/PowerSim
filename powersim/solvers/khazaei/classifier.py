"""Shared ranked-active-set model and artifact loading."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...core.active_set import ActiveSet
from ...core.problem import OPFInstance
from ..lda.model import LDAModel

# joblib artifacts created before the solver split refer to this module attribute.
_LDA = LDAModel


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

    def rank(self, loads, top_k: int) -> np.ndarray:
        """Return class indices in score order, one row per input case."""
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        x = np.asarray(loads, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.bus_ids) or not np.isfinite(x).all():
            raise ValueError("Expected one finite net load per ordered bus")
        if self.estimator is None:
            return np.zeros((len(x), 1), dtype=int)
        rank_scores = getattr(self.estimator, "rank_scores", None)
        scores = rank_scores(x) if rank_scores is not None else self.estimator.predict_proba(x)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite active-set classifier scores")
        return np.argsort(-scores, axis=1, kind="stable")[:, :top_k]

    def predict(self, instance: OPFInstance, *, top_k=1) -> tuple[ActiveSet, ...]:
        self.check_instance(instance)
        return tuple(self.classes[i] for i in self.rank([instance.net_load_mw], top_k)[0])


def resolve_classifier_path(path, *, dataset=None) -> Path:
    """Find a model file or training directory, optionally relative to a dataset."""
    path = Path(path)
    candidates = (path, Path(dataset) / path) if dataset is not None and not path.is_absolute() else (path,)
    checked = []
    for candidate in candidates:
        model = candidate / "model.joblib" if candidate.is_dir() else candidate
        if model.is_file():
            return model
        checked.append(str(model))
    raise FileNotFoundError(f"Model not found (checked: {', '.join(checked)}). "
                            "Run `powersim khazaei-train DATASET OUTPUT --algorithm ALGORITHM` "
                            "and pass OUTPUT or OUTPUT/model.joblib.")


def load_classifier(path, *, dataset=None) -> ActiveSetClassifier:
    """Load a PowerSim classifier from a trusted training run."""
    path = resolve_classifier_path(path, dataset=dataset)
    import joblib

    classifier = joblib.load(path)
    if not isinstance(classifier, ActiveSetClassifier):
        raise ValueError("Expected a PowerSim active-set classifier")
    return classifier
