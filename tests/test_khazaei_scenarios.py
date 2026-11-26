import gzip
import json

import numpy as np
import pytest

from powersim.cli import main
from powersim.core.results import SolveResult
from powersim.instance_generation.active_set_data import load_active_set_split
from powersim.instance_generation.data import load_dataset_attempt, load_dataset_instance
from powersim.instance_generation.khazaei import DEFAULT_INSTANCES, generate_khazaei_dataset
from powersim.output_generation.solution_view import dataset_solution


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
