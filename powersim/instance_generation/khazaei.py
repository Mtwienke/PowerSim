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
from .data import (_dataset_manifest, _init_reference_worker, _solve_scenario,
                   _write_dataset_arrays, _write_split, split_record_file)
from .network import build_dispatch_inputs, digest, make_case, nodal_power, ordered_buses

KHAZAEI_BASES = {"IEEE14": "case14", "IEEE30": "case30", "IEEE57": "case57",
                "IEEE118": "case118", "IEEE300": "case300"}
KHAZAEI_BENCHMARKS = tuple(KHAZAEI_BASES.values())
DEFAULT_INSTANCES = 55276
PROFILE = "khazaei-gaussian-v1"
LOAD_CV = .06
RENEWABLE_CV = .30
MEAN_RENEWABLE_FRACTION = .50
CASE30_RENEWABLE_BUSES = (7, 13, 18, 20, 23, 29)
PLACEMENT_SEED = 162
RECORD_FORMAT = "jsonl.gz"
SPLITS = ("train", "iid_test")


def _renewable_buses(net, benchmark):
    if benchmark == "case30":
        return CASE30_RENEWABLE_BUSES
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
        net_load[sites] -= renewable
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
    return ("network.json", "dataset.npz", *(split_record_file(directory, split, manifest).name for split in SPLITS))


def _reuse_dataset(directory, configuration):
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"{directory} exists without a completed dataset manifest; use a fresh output directory")
    manifest = read_json(manifest_path)
    if manifest.get("configuration") != configuration:
        raise ValueError(f"{directory} already contains a different dataset configuration; use a fresh output directory")
    if manifest.get("record_format") != RECORD_FORMAT or set(manifest.get("splits", {})) != set(SPLITS):
        raise ValueError(f"{directory} has an incomplete scenario manifest")
    hashes = manifest.get("artifact_sha256", {})
    for name in _artifact_names(directory, manifest):
        path = directory / name
        if not path.is_file() or hashes.get(name) != artifact_hash(path):
            raise ValueError(f"Saved dataset artifact is missing or changed: {path}")
    return manifest


def generate_khazaei_dataset(directory, *, benchmark="case30", instances=DEFAULT_INSTANCES, seed=2026,
                             branch_limit_scale=1., workers=1):
    """Save exactly `instances` draws, or reuse a matching, complete dataset."""
    if benchmark not in KHAZAEI_BENCHMARKS:
        raise ValueError(f"Choose a Khazaei benchmark from {', '.join(KHAZAEI_BENCHMARKS)}")
    if type(instances) is not int or instances < 2:
        raise ValueError("instances must be an integer of at least 2 (one draw per split)")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    validate_workers(workers)
    simulation = SimulationConfig(benchmark=benchmark, branch_limit_scale=branch_limit_scale)
    configuration = {
        "profile": PROFILE, "simulation": asdict(simulation), "instances": instances, "seed": seed,
        "load_cv": LOAD_CV, "renewable_cv": RENEWABLE_CV, "mean_renewable_fraction": MEAN_RENEWABLE_FRACTION,
    }
    directory = Path(directory)
    try:
        directory.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        return _reuse_dataset(directory, configuration)
    started = perf_counter()

    net = make_case(simulation)
    inputs = build_dispatch_inputs(net, simulation)
    pp.to_json(net, str(directory / "network.json"))
    relation = dc_relation(net)
    nominal = np.asarray(nodal_power(net, "load"))
    fixed = np.asarray(nodal_power(net, "sgen"))
    buses = ordered_buses(net)
    renewable_buses = _renewable_buses(net, benchmark)
    sites = [buses.index(bus) for bus in renewable_buses]
    mean_renewable_mw = float(MEAN_RENEWABLE_FRACTION * nominal.sum() / len(sites))
    manifest = {
        **_dataset_manifest(net, inputs, relation, configuration, RECORD_FORMAT),
        "nominal_gross_load_mw": nominal.tolist(),
        "retained_benchmark_fixed_injection_mw": fixed.tolist(),
        "renewable_placement_seed": None if benchmark == "case30" else PLACEMENT_SEED,
        "installations": [{"bus_id": f"bus:{bus}", "kind": "renewable", "mean_output_mw": mean_renewable_mw,
                           "std_output_mw": mean_renewable_mw * RENEWABLE_CV} for bus in renewable_buses],
        "units": {"x": "MW net load per bus", "y": "MW conventional generation incl. ext_grid",
                  "objective": "EUR/h", "branch_flows": "MW"},
        "penetration_definition": "Total mean stochastic renewable output / nominal gross demand",
        "realized_penetration_definition": "Sample stochastic renewable output / sample gross demand",
        "assumptions": [
            "Independent, unclipped Gaussian gross demand and renewable outputs.",
            "Six equal-mean renewable sites are an IEEE-grid adaptation, not the paper's IEEE-162 siting.",
            "Benchmark fixed injections remain separate from sampled renewable output.",
        ],
        "sampling_policy": "attempts", "splits": {},
    }
    test_count = (instances + 4) // 5
    counts = (instances - test_count, test_count)
    streams = np.random.SeedSequence(seed).spawn(len(SPLITS))
    arrays = {}
    with ordered_pool(workers, _init_reference_worker, (simulation,)) as map_cases:
        for split, count, stream in zip(SPLITS, counts, streams, strict=True):
            records = _scenarios(benchmark, seed, split, count, stream, nominal, fixed, sites, mean_renewable_mw)
            stats = _write_split(directory, split, map_cases(_solve_scenario, records), arrays, inputs["generators"],
                                 relation, compute_sensitivities=False, record_format=RECORD_FORMAT,
                                 require_valid_train=False)
            manifest["splits"][split] = {**stats, "seed_spawn_key": stream.spawn_key}
    manifest["normalization_fit_split"] = "train" if len(arrays["train_x"]) else None
    _write_dataset_arrays(directory, arrays, net, relation)
    manifest["artifact_sha256"] = {name: artifact_hash(directory / name) for name in _artifact_names(directory, manifest)}
    manifest["execution"] = {"workers": workers, "wall_seconds": perf_counter() - started}
    manifest_path = directory / "manifest.json"
    write_json_atomic(manifest_path, manifest)
    return read_json(manifest_path)
