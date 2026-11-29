"""Repeatable Gaussian DC-OPF scenarios based on Khazaei and Zhao, Section IV."""
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandapower as pp

from ..core.artifacts import artifact_hash, read_json, write_json_atomic
from ..core.config import SimulationConfig
from ..core.dc import dc_relation
from ..core.workers import ordered_pool, validate_workers
from .data import (_dataset_manifest, _write_dataset_arrays, init_reference_worker,
                   solve_scenario, split_record_file, write_scenario_split)
from .ieee162_case import QUADRATIC_MARGINAL_PREMIUM, apply_quadratic_costs
from .network import build_dispatch_inputs, digest, make_case, nodal_power, ordered_buses

KHAZAEI_BASES = {"IEEE14": "case14", "IEEE30": "case30", "IEEE57": "case57",
                 "IEEE118": "case118", "IEEE162": "case162", "IEEE300": "case300"}
KHAZAEI_BENCHMARKS = tuple(KHAZAEI_BASES.values())
COST_PROFILES = ("official", "quadratic")
DEFAULT_INSTANCES = 55276
PROFILE = "khazaei-gaussian-v1"
LOAD_CV = .06
RENEWABLE_CV = .30
MEAN_RENEWABLE_FRACTION = .50
CASE30_RENEWABLE_BUSES = (7, 13, 18, 20, 23, 29)
CASE162_RENEWABLE_FRACTION = .15
CASE162_RENEWABLE_BUSES = (5, 6, 9, 17, 17, 18, 18, 18, 22, 27, 27, 28, 30, 36, 36, 38, 39,
                          47, 50, 57, 73, 74, 79, 82, 84, 87, 90, 91, 103, 108, 111, 114, 120,
                          125, 129, 151, 160)
PLACEMENT_SEED = 162
RECORD_FORMAT = "jsonl.gz"
SPLITS = ("train", "iid_test")
CASE162_SPLITS = ("train", "validation", "iid_test")


def default_renewable_fraction(benchmark):
    return CASE162_RENEWABLE_FRACTION if benchmark == "case162" else MEAN_RENEWABLE_FRACTION


def _renewable_buses(net, benchmark):
    if benchmark == "case30":
        return CASE30_RENEWABLE_BUSES
    if benchmark == "case162":
        return CASE162_RENEWABLE_BUSES
    source_buses = set(net.gen.bus) | set(net.ext_grid.bus)
    pq = [bus for bus in ordered_buses(net) if bus not in source_buses]
    rng = np.random.default_rng(PLACEMENT_SEED)
    return tuple(sorted(map(int, rng.choice(pq, len(CASE30_RENEWABLE_BUSES), replace=False))))


def _scenarios(benchmark, seed, split, count, stream, nominal, fixed, sites, mean_renewable_mw):
    rng = np.random.default_rng(stream)
    for number in range(count):
        gross = rng.normal(nominal, LOAD_CV * nominal)
        renewable = rng.normal(mean_renewable_mw, RENEWABLE_CV * mean_renewable_mw, size=len(sites))
        net_load = gross - fixed
        np.add.at(net_load, sites, -renewable)
        loads = net_load.tolist()
        input_id = digest(loads)
        yield {
            "scenario_id": digest({"profile": PROFILE, "benchmark": benchmark, "seed": seed, "split": split,
                                   "number": number, "input_id": input_id}),
            "number": number, "split": split, "input_id": input_id, "net_load_mw": loads,
            "gross_load_mw": gross.tolist(), "renewable_mw": renewable.tolist(),
            "realized_penetration": float(renewable.sum() / gross.sum()) if gross.sum() else None,
        }


def _artifact_names(directory, manifest):
    return ("network.json", "dataset.npz", *(split_record_file(directory, split, manifest).name
                                           for split in manifest["splits"]))


def _reuse_dataset(directory, configuration, splits):
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"{directory} exists without a completed dataset manifest; use a fresh output directory")
    manifest = read_json(manifest_path)
    if manifest.get("configuration") != configuration:
        raise ValueError(f"{directory} already contains a different dataset configuration; use a fresh output directory")
    if manifest.get("record_format") != RECORD_FORMAT or set(manifest.get("splits", {})) != set(splits):
        raise ValueError(f"{directory} has an incomplete scenario manifest")
    hashes = manifest.get("artifact_sha256", {})
    for name in _artifact_names(directory, manifest):
        path = directory / name
        if not path.is_file() or hashes.get(name) != artifact_hash(path):
            raise ValueError(f"Saved dataset artifact is missing or changed: {path}")
    return manifest


def generate_khazaei_dataset(directory, *, benchmark="case30", instances=DEFAULT_INSTANCES, seed=2026,
                              branch_limit_scale=1., workers=1, renewable_fraction=None, cost_profile=None):
    """Save exactly `instances` draws, or reuse a matching, complete dataset."""
    if benchmark not in KHAZAEI_BENCHMARKS:
        raise ValueError(f"Choose a Khazaei benchmark from {', '.join(KHAZAEI_BENCHMARKS)}")
    splits = CASE162_SPLITS if benchmark == "case162" else SPLITS
    if type(instances) is not int or instances < len(splits):
        raise ValueError(f"instances must be an integer of at least {len(splits)} (one draw per split)")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    validate_workers(workers)
    if cost_profile is None:
        cost_profile = "official"
    if cost_profile not in COST_PROFILES or (cost_profile == "quadratic" and benchmark != "case162"):
        raise ValueError("Choose official costs, or quadratic costs on IEEE162")
    if renewable_fraction is None:
        renewable_fraction = default_renewable_fraction(benchmark)
    if not 0 <= renewable_fraction <= 1:
        raise ValueError("renewable fraction must be in [0, 1]")
    simulation = SimulationConfig(benchmark=benchmark, branch_limit_scale=branch_limit_scale)
    configuration = {
        "profile": PROFILE, "simulation": asdict(simulation), "instances": instances, "seed": seed,
        "load_cv": LOAD_CV, "renewable_cv": RENEWABLE_CV, "mean_renewable_fraction": renewable_fraction,
    }
    if benchmark == "case162":
        configuration["cost_profile"] = cost_profile
    directory = Path(directory)
    try:
        directory.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        return _reuse_dataset(directory, configuration, splits)
    started = perf_counter()

    net = make_case(simulation)
    if cost_profile == "quadratic":
        apply_quadratic_costs(net)
    inputs = build_dispatch_inputs(net, simulation)
    pp.to_json(net, str(directory / "network.json"))
    relation = dc_relation(net)
    nominal = np.asarray(nodal_power(net, "load"))
    fixed = np.asarray(nodal_power(net, "sgen"))
    buses = ordered_buses(net)
    renewable_buses = _renewable_buses(net, benchmark)
    sites = [buses.index(bus) for bus in renewable_buses]
    mean_renewable_mw = float(renewable_fraction * nominal.sum() / len(sites))
    manifest = {
        **_dataset_manifest(net, inputs, relation, configuration, RECORD_FORMAT),
        "nominal_gross_load_mw": nominal.tolist(),
        "retained_benchmark_fixed_injection_mw": fixed.tolist(),
        "renewable_placement_seed": None if benchmark in ("case30", "case162") else PLACEMENT_SEED,
        "installations": [{"bus_id": f"bus:{bus}", "kind": "renewable", "mean_output_mw": mean_renewable_mw,
                           "std_output_mw": mean_renewable_mw * RENEWABLE_CV} for bus in renewable_buses],
        "units": {"x": "MW net load per bus", "y": "MW conventional generation incl. ext_grid",
                   "objective": "PGLib cost units/h" if benchmark == "case162" else "EUR/h", "branch_flows": "MW"},
        "penetration_definition": "Total mean stochastic renewable output / nominal gross demand",
        "realized_penetration_definition": "Sample stochastic renewable output / sample gross demand",
        "assumptions": [
            "Independent, unclipped Gaussian gross demand and renewable outputs.",
            ("37 equal-mean producers at the published IEEE-162 buses; co-located draws are summed."
             if benchmark == "case162" else
             "Six equal-mean renewable sites are an IEEE-grid adaptation, not the paper's IEEE-162 siting."),
            "Benchmark fixed injections remain separate from sampled renewable output.",
        ],
        "sampling_policy": "attempts", "splits": {},
    }
    test_count = (instances + 4) // 5
    counts = (instances - test_count, test_count)
    if benchmark == "case162":
        validation_count = max(1, instances // 10)
        counts = (counts[0] - validation_count, validation_count, test_count)
        manifest["reference_solver"] = "SciPy HiGHS LP" if cost_profile == "official" else "pandapower DC-OPF QP"
        manifest["quadratic_marginal_premium_at_pmax"] = (
            QUADRATIC_MARGINAL_PREMIUM if cost_profile == "quadratic" else 0.
        )
    streams = np.random.SeedSequence(seed).spawn(len(splits))
    arrays = {}
    worker_args = (simulation, net) if cost_profile == "quadratic" else (simulation,)
    with ordered_pool(workers, init_reference_worker, worker_args) as map_cases:
        for split, count, stream in zip(splits, counts, streams, strict=True):
            records = _scenarios(benchmark, seed, split, count, stream, nominal, fixed, sites, mean_renewable_mw)
            stats = write_scenario_split(directory, split, map_cases(solve_scenario, records), arrays,
                                         inputs["generators"], relation, compute_sensitivities=False,
                                         record_format=RECORD_FORMAT, require_valid_train=False)
            manifest["splits"][split] = {**stats, "seed_spawn_key": stream.spawn_key}
    manifest["normalization_fit_split"] = "train" if len(arrays["train_x"]) else None
    _write_dataset_arrays(directory, arrays, net, relation)
    manifest["artifact_sha256"] = {name: artifact_hash(directory / name) for name in _artifact_names(directory, manifest)}
    manifest["execution"] = {"workers": workers, "wall_seconds": perf_counter() - started}
    manifest_path = directory / "manifest.json"
    write_json_atomic(manifest_path, manifest)
    return read_json(manifest_path)
