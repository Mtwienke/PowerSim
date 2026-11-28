import gzip
import json

import numpy as np
import pytest

from powersim.cli import main
from powersim.core.config import SimulationConfig
from powersim.core.dc import dc_relation
from powersim.core.results import SolveResult
from powersim.core.solve import solve_reference
from powersim.instance_generation.active_set_data import load_active_set_split
from powersim.instance_generation.data import load_dataset_attempt, load_dataset_instance, scenario_injections
from powersim.instance_generation.khazaei import DEFAULT_INSTANCES, generate_khazaei_dataset
from powersim.instance_generation.network import make_case
from powersim.output_generation.solution_view import dataset_solution
from powersim.solvers.khazaei.recovery import DCDispatchRecovery


def test_generated_instances_match_gaussian_protocol_and_reuse(tmp_path, monkeypatch):
    output = tmp_path / "ieee30"
    manifest = generate_khazaei_dataset(output, instances=10, branch_limit_scale=.6)
    assert DEFAULT_INSTANCES == 55276
    assert {split: stats["requested"] for split, stats in manifest["splits"].items()} == {"train": 8, "iid_test": 2}
    _, _, record = load_dataset_attempt(output, "train", 0)
    sites = [manifest["bus_ids"].index(site["bus_id"]) for site in manifest["installations"]]
    nominal = np.asarray(manifest["nominal_gross_load_mw"])
    mean_renewable = sum(site["mean_output_mw"] for site in manifest["installations"]) / len(sites)
    assert mean_renewable * len(sites) == pytest.approx(94.6)
    rng = np.random.default_rng(np.random.SeedSequence(2026).spawn(2)[0])
    np.testing.assert_array_equal(record["gross_load_mw"], rng.normal(nominal, .06 * nominal))
    np.testing.assert_array_equal(record["renewable_mw"], rng.normal(mean_renewable, .30 * mean_renewable, len(sites)))
    instance = load_dataset_instance(output, "train", 0)
    assert instance.net_load_mw == pytest.approx(record["net_load_mw"])
    assert instance.config.branch_limit_scale == .6
    _, _, gross, injections = dataset_solution(output, "train", 0)
    np.testing.assert_allclose(np.asarray(gross) - injections, record["net_load_mw"])
    _, inputs, labels = load_active_set_split(output, "train")
    assert len(inputs) == len(labels) == manifest["splits"]["train"]["valid"] > 0

    def unexpected(*args, **kwargs):
        pytest.fail("A saved dataset must be reused")

    monkeypatch.setattr("powersim.instance_generation.khazaei.make_case", unexpected)
    assert generate_khazaei_dataset(output, instances=10, branch_limit_scale=.6, workers=2) == manifest
    with pytest.raises(ValueError, match="different dataset configuration"):
        generate_khazaei_dataset(output, instances=11, branch_limit_scale=.6)
    (output / "train.jsonl.gz").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="artifact is missing or changed"):
        generate_khazaei_dataset(output, instances=10, branch_limit_scale=.6)


def test_chooses_ieee_base_through_cli(tmp_path, capsys):
    output = tmp_path / "ieee14"
    assert main(["khazaei-dataset", str(output), "--benchmark", "case14", "--instances", "5", "--workers", "2"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["train"]["requested"] == 4
    assert summary["iid_test"]["requested"] == 1
    assert len(load_dataset_instance(output).net_load_mw) == 14


def test_ieee162_cost_profiles_pair_inputs_and_recover_official_dispatch(tmp_path, capsys):
    pytest.importorskip("sklearn")
    official = tmp_path / "official"
    quadratic = tmp_path / "quadratic"
    run = tmp_path / "run"
    options = {"benchmark": "case162", "instances": 20, "seed": 8481}
    linear_manifest = generate_khazaei_dataset(official, **options)
    quadratic_manifest = generate_khazaei_dataset(quadratic, **options, cost_profile="quadratic")
    assert linear_manifest["reference_solver"] == "SciPy HiGHS LP"
    assert quadratic_manifest["reference_solver"] == "pandapower DC-OPF QP"
    assert linear_manifest["model_id"] != quadratic_manifest["model_id"]
    assert {key: value["requested"] for key, value in linear_manifest["splits"].items()} == {
        "train": 14, "validation": 2, "iid_test": 4,
    }
    assert len(linear_manifest["installations"]) == 37
    for split in ("train", "validation", "iid_test"):
        _, _, linear = load_dataset_attempt(official, split, 0)
        _, _, curved = load_dataset_attempt(quadratic, split, 0)
        assert linear["scenario_id"] == curved["scenario_id"]
        np.testing.assert_array_equal(linear["net_load_mw"], curved["net_load_mw"])
        np.testing.assert_allclose(
            np.array(linear["gross_load_mw"]) - scenario_injections(linear_manifest, linear), linear["net_load_mw"]
        )
    _, _, labels = load_active_set_split(official, "iid_test")
    instance = load_dataset_instance(official, "iid_test", 0)
    curved = load_dataset_instance(quadratic, "iid_test", 0)
    for raw, generated in zip(instance.generators, curved.generators, strict=True):
        assert raw.cost_quadratic == 0.
        assert generated.marginal_cost_per_mwh == raw.marginal_cost_per_mwh
        assert 2 * generated.cost_quadratic * raw.p_max_mw == pytest.approx(.01 * raw.marginal_cost_per_mwh)
    reference = solve_reference(instance)
    recovery = DCDispatchRecovery(instance)
    audited = solve_reference(instance, solver=lambda case: recovery.dispatch(case.net_load_mw, (labels[0],)))
    assert reference.status == audited.status == "ok"
    assert reference.objective == pytest.approx(audited.objective)
    assert main(["IEEE162", "lda", "--dataset", str(quadratic), "--output", str(run)]) == 0
    assert (run / "report.html").is_file()
    capsys.readouterr()
    linear_run = tmp_path / "linear-run"
    assert main(["IEEE162", "lda", "--dataset", str(official), "--output", str(linear_run)]) == 0
    capsys.readouterr()
    for data, trained in ((quadratic, run), (official, linear_run)):
        assert main(["khazaei-evaluate", str(data), str(trained / "models" / "lda"),
                     "--top-k", "3", "--dispatch"]) == 0
        report = json.loads(capsys.readouterr().out)
        dispatch = report["dispatch"]
        assert dispatch["candidate_budget"] == 3
        numeric = dispatch["numerical_reference"]
        assert numeric["audited_feasible"] == report["labeled_samples"]
        assert numeric["audited_feasible_within_0.01_percent_of_reference"] == report["labeled_samples"]
        assert numeric["dispatch_calculation_seconds"] == numeric["ranking_and_dispatch_seconds"]
        assert [row["algorithm"] for row in dispatch["methods"]] == ["frequency", "total_demand_lda", "lda"]
        for row in (numeric, *dispatch["methods"]):
            assert row["dispatch_timed_cases"] == report["labeled_samples"]
            timing = [row[key]["median"] for key in (
                "dispatch_calculation_seconds", "ranking_and_dispatch_seconds", "single_case_latency_seconds",
            )]
            assert 0. < timing[0] <= timing[1] <= timing[2]


def test_ieee162_dc_equivalent_preserves_tap_and_rating():
    with pytest.raises(ValueError, match="DC-only"):
        SimulationConfig(benchmark="case162", physics_mode="ac")
    net = make_case(SimulationConfig(benchmark="case162"))
    assert list(net.bus.index) == list(range(1, 163))
    assert len(net.gen) == 11 and len(net.ext_grid) == 1 and len(net.line) == 284
    # Published row 5 is 1 -> 6, with X=.0133, a 1.0519 tap and a 900 MVA rating.
    branch = net.line.loc[4]
    assert (branch.from_bus, branch.to_bus) == (1, 6)
    assert branch.x_ohm_per_km / (100.**2 / net.sn_mva) == pytest.approx(.0133 * 1.0519)
    assert dc_relation(net).branch_limits_mw[4] == pytest.approx(900.)


def test_unsolved_instances_are_still_saved(tmp_path, monkeypatch):
    def failed(*args):
        return SolveResult("failed", False, "dc", "opf", 0., ("test failure",))

    monkeypatch.setattr("powersim.instance_generation.data.solve_reference", failed)
    output = tmp_path / "failed"
    manifest = generate_khazaei_dataset(output, instances=2)
    assert manifest["normalization_fit_split"] is None
    assert all(stats["requested"] == 1 and stats["valid"] == 0 for stats in manifest["splits"].values())
    with gzip.open(output / "iid_test.jsonl.gz", "rt") as rows:
        record = json.loads(next(rows))
        assert record["reference"]["diagnostics"] == ["test failure"]
    assert load_dataset_instance(output).net_load_mw == pytest.approx(record["net_load_mw"])
    _, inputs, labels = load_active_set_split(output, "train")
    assert inputs.shape == (0, 30) and not labels
