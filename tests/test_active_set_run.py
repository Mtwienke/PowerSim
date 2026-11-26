import json
from pathlib import Path
import sys

import pytest

from powersim.cli import main
from powersim.instance_generation.data import load_dataset_attempt
from powersim.instance_generation.khazaei import generate_khazaei_dataset


def test_compare_reuses_dataset_models_and_completed_report(tmp_path, monkeypatch, capsys):
    pytest.importorskip("sklearn")
    from powersim.research import active_set_run
    from powersim.research.khazaei import train_classifier

    monkeypatch.chdir(tmp_path)
    dataset = tmp_path / "data"
    generate_khazaei_dataset(dataset, instances=32, branch_limit_scale=.6)
    train_classifier(dataset, dataset / "lda")
    args = ["IEEE30", "lda", "svm", "--dataset", str(dataset)]
    output = tmp_path / "artifacts" / "IEEE30_ldasvm"

    def interrupt(*args, **kwargs):
        raise RuntimeError("interrupted comparison")

    with monkeypatch.context() as patch:
        patch.setattr(active_set_run, "compare_classifiers", interrupt)
        with pytest.raises(RuntimeError, match="interrupted comparison"):
            main(args)
    partial = json.loads((output / "run.json").read_text())
    assert partial["status"] == "failed" and partial["dataset"]["reused"]
    assert partial["models"]["lda"]["reused"] and not partial["models"]["svm"]["reused"]

    def unexpected(*args, **kwargs):
        pytest.fail("The run should reuse completed stages")

    monkeypatch.setattr(active_set_run, "train_classifier", unexpected)
    monkeypatch.setattr("powersim.instance_generation.khazaei.make_case", unexpected)
    assert main(args) == 0
    stdout = capsys.readouterr().out
    assert "Saved report:" in stdout and "streamlit run app.py -- --run" in stdout
    comparison = json.loads((output / "comparison.json").read_text())
    assert [row["algorithm"] for row in comparison["models"]] == ["lda", "svm"]
    assert all(row["top_k_accuracy"] and row["fit_seconds"] >= 0 for row in comparison["models"])
    example = json.loads((output / "example.json").read_text())
    _, _, record = load_dataset_attempt(dataset, "iid_test", None)
    assert example["scenario_id"] == record["scenario_id"]
    assert example["net_load_mw"] == record["net_load_mw"]
    assert set(example["predictions"]) == {"lda", "svm"}
    report = output / "report.html"
    before = report.read_bytes()
    for text in (b"Numerical OPF reference", b"lda top-1 prediction", b"svm top-1 prediction",
                 b"Top-k accuracy", b"Binding constraints only"):
        assert text in before

    monkeypatch.setattr(active_set_run, "compare_classifiers", unexpected)
    assert main(args) == 0
    assert "Reused report:" in capsys.readouterr().out
    assert report.read_bytes() == before
    assert json.loads((output / "run.json").read_text())["status"] == "complete"


def test_shortcut_generates_a_dataset_for_another_base_and_one_solver(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    monkeypatch.chdir(tmp_path)
    assert main(["IEEE14", "lda", "--instances", "5"]) == 0
    run = json.loads(Path("artifacts/IEEE14_lda/run.json").read_text())
    assert run["status"] == "complete"
    assert run["configuration"]["benchmark"] == "case14" and run["configuration"]["instances"] == 5
    assert not run["dataset"]["reused"]
    assert (Path(run["dataset"]["path"]) / "dataset.npz").is_file()


@pytest.mark.parametrize("args, message", [
    (["IEEE162", "lda"], "Unsupported base"),
    (["IEEE30", "unknown"], "invalid choice"),
    (["IEEE30", "lda", "lda"], "distinct solvers"),
])
def test_invalid_shortcut_fails_before_writing(args, message, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2 and message in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_streamlit_displays_the_saved_html(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    report = "<html><body>Saved active-set comparison</body></html>"
    (tmp_path / "report.html").write_text(report)
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.setattr(sys, "argv", [str(app_path), "--run", str(tmp_path)])
    app = AppTest.from_file(app_path).run()
    assert not app.exception and not app.error
    assert app.get("iframe")[0].proto.srcdoc == report
    assert not app.sidebar.selectbox
