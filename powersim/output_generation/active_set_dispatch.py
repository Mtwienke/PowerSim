"""Evaluate audited DC dispatch, cost and latency at a fixed candidate budget."""
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from ..core.config import SimulationConfig
from ..core.problem import OPFInstance
from ..core.solve import solve_reference
from ..instance_generation.active_set_data import load_active_set_split
from ..instance_generation.data import load_dataset_attempt
from ..instance_generation.network import NodalLoadWriter
from ..solvers.khazaei.recovery import DCDispatchRecovery
from ..solvers.lda.model import fit as fit_lda
from ..solvers.numerical.linear import linear_reference_solver


def _summarize(outcomes, congested):
    gaps = [gap for gap, _, _ in outcomes if gap is not None]
    elapsed = [seconds for _, seconds, _ in outcomes]
    return {
        "audited_feasible": len(gaps),
        "audited_feasible_on_branch_binding_cases": sum(
            gap is not None and binding for (gap, _, _), binding in zip(outcomes, congested, strict=True)
        ),
        "audited_feasible_within_0.01_percent_of_reference": sum(abs(gap) <= .01 for gap in gaps),
        "objective_gap_percent_on_feasible": (
            {"median": float(np.median(gaps)), "p95": float(np.quantile(gaps, .95)), "max": max(gaps)}
            if gaps else None
        ),
        "single_case_latency_seconds": {"median": float(np.median(elapsed)), "p95": float(np.quantile(elapsed, .95))},
    }


def evaluate_dispatches(dataset, manifest, split, loads, labels, classifiers, top_k):
    """Compare fresh numerical solves and ranked candidates on the same labeled cases."""
    net, _, _ = load_dataset_attempt(dataset, split, None)
    config = SimulationConfig(**manifest["configuration"]["simulation"])
    writer = NodalLoadWriter(net)
    initial = OPFInstance(writer.net, config)
    started = perf_counter()
    reference = linear_reference_solver(initial.copy_network(), config)
    reference_setup_seconds = perf_counter() - started
    with np.load(Path(dataset) / "dataset.npz", allow_pickle=False) as arrays:
        objectives = arrays[f"{split}_objective"]

    _, train_x, train_labels = load_active_set_split(dataset, "train")
    histogram = Counter(train_labels)
    by_frequency = tuple(sorted(histogram, key=lambda label: (-histogram[label], label)))
    label_ids = {label: index for index, label in enumerate(by_frequency)}
    target = np.array([label_ids[label] for label in train_labels])
    fit_seconds = 0.
    load_model = None
    if len(by_frequency) > 1:
        started = perf_counter()
        load_model = fit_lda(train_x.sum(axis=1, keepdims=True), target)
        fit_seconds = perf_counter() - started

    def load_only(instance):
        if load_model is None:
            return by_frequency
        scores = load_model.rank_scores(np.array([[sum(instance.net_load_mw)]]))[0]
        return tuple(by_frequency[index] for index in np.argsort(-scores, kind="stable")[:top_k])

    started = perf_counter()
    recovery = DCDispatchRecovery(initial)
    # Compile all learned candidates once. Online timing uses the same warmed
    # cache for all rankings, without compiling from held-out labels.
    known = sorted(set(by_frequency).union(*(model.classes for model in classifiers)))
    for label in known:
        recovery.recover(initial.net_load_mw, label)
    recovery_setup_seconds = perf_counter() - started

    rankings = [
        ("frequency", lambda _: by_frequency[:top_k]),
        ("total_demand_lda", load_only),
        *((model.algorithm, lambda instance, model=model: model.predict(instance, top_k=top_k))
          for model in classifiers),
    ]
    outcomes = [[] for _ in range(len(rankings) + 1)]
    rankers = (None, *(rank for _, rank in rankings))
    oracle_passes = 0
    congested = [bool(label.branch_lower or label.branch_upper) for label in labels]
    for net_load, label, objective in zip(loads, labels, objectives, strict=True):
        writer.apply(net_load)
        instance = OPFInstance(writer.net, config)
        for rank, result_rows in zip(rankers, outcomes, strict=True):
            started = perf_counter()
            candidates = () if rank is None else rank(instance)
            solver = reference if rank is None else lambda case: recovery.dispatch(case.net_load_mw, candidates)
            result = solve_reference(instance, solver=solver)
            elapsed = perf_counter() - started
            gap = 100 * (result.objective - objective) / max(abs(objective), 1e-8) if result.status == "ok" else None
            result_rows.append((None if gap is None else float(gap), elapsed, label in candidates))
        oracle_passes += recovery.recover(instance.net_load_mw, label) is not None

    return {
        "candidate_budget": top_k,
        "labeled_branch_binding_cases": sum(congested),
        "reference_active_sets_recoverable": oracle_passes,
        "total_demand_lda_fit_seconds": fit_seconds,
        "reference_one_time_setup_seconds": reference_setup_seconds,
        "recovery_one_time_setup_seconds": recovery_setup_seconds,
        "latency_scope": "Fresh numerical solve or single-case ranking, cached recovery and independent "
                         "DC power-flow audit, with the same OPFInstance; excludes setup and loading inputs.",
        "numerical_reference": _summarize(outcomes[0], congested),
        "methods": [{"algorithm": name,
                     "exact_active_set_matches": sum(hit for _, _, hit in values),
                     "exact_matches_on_branch_binding_cases": sum(
                         hit and binding for (_, _, hit), binding in zip(values, congested, strict=True)
                     ),
                     **_summarize(values, congested)}
                    for (name, _), values in zip(rankings, outcomes[1:], strict=True)],
    }
