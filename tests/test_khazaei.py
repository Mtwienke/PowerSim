import json
from math import sqrt

import pandapower as pp
import pytest

from powersim.cli import main
from powersim.core.active_set import ActiveSet
from powersim.core.config import SimulationConfig
from powersim.core.contracts import DispatchFailure
from powersim.core.problem import OPFInstance
from powersim.core.solve import solve_reference
from powersim.instance_generation.data import DatasetConfig, generate_dataset, load_dataset_instance
from powersim.solvers.khazaei.recovery import DCDispatchRecovery, KhazaeiSolver


def _two_bus(loads):
    net = pp.create_empty_network(sn_mva=100)
    first = pp.create_bus(net, vn_kv=110)
    second = pp.create_bus(net, vn_kv=110)
    pp.create_line_from_parameters(net, first, second, 1, .1, .2, 0, 20/(sqrt(3)*110),
                                  max_loading_percent=100)
    grid = pp.create_ext_grid(net, first, min_p_mw=0, max_p_mw=160)
    gen = pp.create_gen(net, second, p_mw=0, min_p_mw=0, max_p_mw=160)
    pp.create_poly_cost(net, grid, "ext_grid", 2, cp2_eur_per_mw2=1)
    pp.create_poly_cost(net, gen, "gen", 5, cp2_eur_per_mw2=3)
    for bus, load in zip((first, second), loads, strict=True):
        pp.create_load(net, bus, p_mw=load)
    return net


@pytest.mark.parametrize("loads,binding,flow", [
    ((20, 40), ActiveSet(branch_upper=["line:0"]), 20),
    ((100, 0), ActiveSet(branch_lower=["line:0"]), -20),
])
def test_signed_branch_recovery_matches_numerical_opf(loads, binding, flow, monkeypatch):
    instance = OPFInstance(_two_bus(loads))
    reference = solve_reference(instance)
    assert reference.status == "ok", reference.diagnostics
    recovery = DCDispatchRecovery(instance)
    assert recovery.recover(loads, ActiveSet()) is None  # unconstrained optimum violates the line rating
    assert isinstance(recovery.dispatch(loads, (ActiveSet(),)), DispatchFailure)

    def unexpected(*args, **kwargs):
        pytest.fail("Dispatch recovery should not call full OPF")

    monkeypatch.setattr(pp, "rundcopp", unexpected)
    solution = solve_reference(instance, solver=lambda case: recovery.dispatch(case.net_load_mw, (ActiveSet(), binding)))
    assert solution.status == "ok", solution.diagnostics
    assert solution.objective == pytest.approx(reference.objective, abs=.01)
    assert solution.generation_mw == pytest.approx(reference.generation_mw, abs=1e-4)
    assert solution.branches[0].p_from_mw == pytest.approx(flow)
    assert solution.branches[0].active
    assert solution.diagnostics == ("Selected active-set candidate 2 of 2",)
    if flow > 0:
        # Both candidates are feasible; the first is much more costly.
        decision = recovery.dispatch(loads, (ActiveSet(branch_lower=["line:0"]), binding))
        assert decision.active_power_mw["ext_grid:0"] == pytest.approx(40)


def test_recovery_handles_dependent_fixed_generator_equalities():
    net = _two_bus((100, 0))
    net.gen.loc[0, ["min_p_mw", "max_p_mw"]] = 20
    recovery = DCDispatchRecovery(OPFInstance(net))
    fixed = {"generator_lower": ["gen:0"], "generator_upper": ["gen:0"]}
    assert recovery.recover((100, 0), ActiveSet(**fixed, branch_lower=["line:0"])) == pytest.approx([80, 20])
    assert recovery.recover((100, 0), ActiveSet(**fixed, branch_upper=["line:0"])) is None


def test_linear_cost_recovery_skips_underdetermined_candidate():
    net = _two_bus((20, 40))
    net.poly_cost.loc[:, "cp2_eur_per_mw2"] = 0.
    instance = OPFInstance(net)
    recovery = DCDispatchRecovery(instance)
    binding = ActiveSet(branch_upper=["line:0"])
    assert recovery.recover(instance.net_load_mw, ActiveSet()) is None
    assert recovery.recover(instance.net_load_mw, binding) == pytest.approx([40, 20])
    audited = solve_reference(instance, solver=lambda case: recovery.dispatch(case.net_load_mw, (ActiveSet(), binding)))
    assert audited.status == "ok"
    assert audited.objective == pytest.approx(180.)
    assert audited.diagnostics == ("Selected active-set candidate 2 of 2",)


def test_train_predict_evaluate_and_plot_saved_case(tmp_path, capsys, monkeypatch):
    pytest.importorskip("sklearn")
    from powersim.solvers.khazaei.classifier import load_classifier

    monkeypatch.chdir(tmp_path)
    dataset = tmp_path / "data"
    generate_dataset(dataset, DatasetConfig(train_cases=32, validation_cases=2, test_cases=8))
    with pytest.raises(SystemExit) as exc:
        main(["khazaei-evaluate", str(dataset), "lda/model.joblib", "svm/model.joblib"])
    assert exc.value.code == 2
    diagnostic = capsys.readouterr().err
    assert "Model not found" in diagnostic and "powersim khazaei-train" in diagnostic
    assert str(dataset / "lda/model.joblib") in diagnostic
    trained = dataset / "lda"
    assert main(["khazaei-train", str(dataset), str(trained)]) == 0
    training = json.loads(capsys.readouterr().out)
    assert training["retained_classes"] > 1
    model = trained / "model.joblib"
    assert main(["khazaei-evaluate", str(dataset), str(model)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert list(report["top_k_accuracy"].values()) == sorted(report["top_k_accuracy"].values())
    assert report["top_k_accuracy"][str(min(15, training["retained_classes"]))] <= 1.
    svm = dataset / "svm"
    assert main(["khazaei-train", str(dataset), str(svm), "--algorithm", "svm"]) == 0
    assert json.loads(capsys.readouterr().out)["retained_classes"] > 1
    svm_model = svm / "model.joblib"
    assert main(["khazaei-evaluate", str(dataset), "lda/model.joblib", "svm"]) == 0
    comparison = json.loads(capsys.readouterr().out)
    assert comparison["labeled_samples"] == report["labeled_samples"]
    assert [(row["model"], row["algorithm"]) for row in comparison["models"]] == [
        (str(model), "lda"), (str(svm_model), "svm"),
    ]
    assert comparison["models"][0]["top_k_accuracy"] == report["top_k_accuracy"]
    args = [str(dataset), "lda", "--split", "train", "--sample", "0"]
    instance = load_dataset_instance(dataset, "train", 0)
    classifier = load_classifier(model)
    solver = KhazaeiSolver(classifier, instance, top_k=training["retained_classes"])
    audit = solve_reference(instance, solver=solver)
    assert audit.status == "ok", audit.diagnostics
    assert main(["khazaei-predict", *args, "--top-k", str(training["retained_classes"])]) == 0
    assert json.loads(capsys.readouterr().out)["dispatch"]["objective"] == pytest.approx(audit.objective)
    wrong = OPFInstance(instance.copy_network(), SimulationConfig(physics_mode="ac"))
    with pytest.raises(ValueError, match="same DC grid"):
        classifier.predict(wrong)

    def unexpected(*args, **kwargs):
        pytest.fail("Active-only prediction and rendering should not run a power flow")

    monkeypatch.setattr(pp, "rundcpp", unexpected)
    assert main(["khazaei-predict", *args, "--active-only"]) == 0
    prediction = json.loads(capsys.readouterr().out)
    assert prediction["active_set"] == prediction["candidates"][0]
    assert "dispatch" not in prediction
    payload, html = tmp_path / "active.json", tmp_path / "active.html"
    payload.write_text(json.dumps(prediction))
    assert main(["plot-solution", str(html), "--dataset", str(dataset), "--split", "train",
                 "--active-set", str(payload)]) == 0
    assert "no power flow shown" in html.read_text()
