"""Evaluate audited DC dispatch, cost and latency at a fixed candidate budget."""
from collections import Counter
from dataclasses import dataclass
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
from ..solvers.numerical.pandapower import timed_dc_dispatch


@dataclass(frozen=True)
class _DispatchOutcome:
    gap_percent: float | None
    dispatch_seconds: float | None
    ranking_seconds: float
    audited_seconds: float
    exact_match: bool = False


def _timing(seconds):
    if not seconds:
        return None
    return {"median": float(np.median(seconds)), "p95": float(np.quantile(seconds, .95))}


def _summarize(outcomes, congested):
    gaps = [row.gap_percent for row in outcomes if row.gap_percent is not None]
    timed = [row for row in outcomes if row.dispatch_seconds is not None]
    return {
        "audited_feasible": len(gaps),
        "audited_feasible_on_branch_binding_cases": sum(
            row.gap_percent is not None and binding for row, binding in zip(outcomes, congested, strict=True)
        ),
        "audited_feasible_within_0.01_percent_of_reference": sum(abs(gap) <= .01 for gap in gaps),
        "objective_gap_percent_on_feasible": (
            {"median": float(np.median(gaps)), "p95": float(np.quantile(gaps, .95)), "max": max(gaps)}
            if gaps else None
        ),
        "dispatch_timed_cases": len(timed),
        "dispatch_calculation_seconds": _timing([row.dispatch_seconds for row in timed]),
        "ranking_and_dispatch_seconds": _timing([row.ranking_seconds + row.dispatch_seconds for row in timed]),
        "single_case_latency_seconds": _timing([row.audited_seconds for row in outcomes]),
    }


def _numerical_dispatch(instance, linear_solver):
    if linear_solver is None:
        decision, seconds = timed_dc_dispatch(instance)
    else:
        started = perf_counter()
        decision = linear_solver(instance)
        seconds = perf_counter() - started
    return solve_reference(instance, solver=lambda _: decision), seconds


def _objective_gap(result, objective):
    if result.status == "ok":
        return float(100 * (result.objective - objective) / max(abs(objective), 1e-8))
    return None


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
    reference_outcomes = []
    outcomes = [[] for _ in rankings]
    oracle_passes = 0
    congested = [bool(label.branch_lower or label.branch_upper) for label in labels]
    for net_load, label, objective in zip(loads, labels, objectives, strict=True):
        writer.apply(net_load)
        instance = OPFInstance(writer.net, config)
        started = perf_counter()
        result, seconds = _numerical_dispatch(instance, reference)
        audited = perf_counter() - started
        reference_outcomes.append(_DispatchOutcome(_objective_gap(result, objective), seconds, 0., audited))

        for (_, rank), result_rows in zip(rankings, outcomes, strict=True):
            started = perf_counter()
            candidates = rank(instance)
            ranked = perf_counter()
            decision = recovery.dispatch(instance.net_load_mw, candidates)
            recovered = perf_counter()
            result = solve_reference(instance, solver=lambda _: decision)
            audited = perf_counter() - started
            result_rows.append(_DispatchOutcome(_objective_gap(result, objective), recovered - ranked,
                                                ranked - started, audited, label in candidates))
        oracle_passes += recovery.recover(instance.net_load_mw, label) is not None

    return {
        "candidate_budget": top_k,
        "labeled_branch_binding_cases": sum(congested),
        "reference_active_sets_recoverable": oracle_passes,
        "total_demand_lda_fit_seconds": fit_seconds,
        "reference_one_time_setup_seconds": reference_setup_seconds,
        "recovery_one_time_setup_seconds": recovery_setup_seconds,
        "dispatch_calculation_scope": (
            "Per-case HiGHS LP (including load-specific RHS) or pandapower's internal OPF timer "
            "after case conversion, versus cached candidate recovery with feasibility screening and "
            "cost selection. Excludes ranking, network preparation, setup and independent audit."
        ),
        "ranking_and_dispatch_scope": (
            "Adds ranking to dispatch calculation for the learned methods and baselines. "
            "Learned timings include failed attempts; no numerical fallback is timed."
        ),
        "latency_scope": "Fresh numerical solve or single-case ranking and cached recovery, plus independent "
                         "DC power-flow audit, with the same OPFInstance; excludes one-time setup and loading inputs.",
        "numerical_reference": _summarize(reference_outcomes, congested),
        "methods": [{"algorithm": name,
                     "exact_active_set_matches": sum(row.exact_match for row in values),
                     "exact_matches_on_branch_binding_cases": sum(
                         row.exact_match and binding for row, binding in zip(values, congested, strict=True)
                     ),
                     **_summarize(values, congested)}
                    for (name, _), values in zip(rankings, outcomes, strict=True)],
    }
