"""Orchestrate a saved comparison without coupling the individual solvers."""
from contextlib import contextmanager
from importlib import import_module
from importlib.metadata import version
from os import getpid
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from ..core.artifacts import artifact_hash, read_json, write_json_atomic
from ..core.config import SimulationConfig
from ..core.workers import validate_workers
from ..instance_generation.khazaei import (DEFAULT_INSTANCES, KHAZAEI_BASES, default_renewable_fraction,
                                          generate_khazaei_dataset)
from ..output_generation.active_set_example import comparison_html, load_example
from ..output_generation.active_set_report import compare_classifiers
from .khazaei import train_classifier, training_settings

DEFAULT_SEED = 2026


def _check_dependencies(solvers):
    try:
        import_module("joblib")
        import_module("sklearn")
    except ImportError as exc:
        raise ValueError("Active-set runs require `pip install -e '.[khazaei]'`") from exc
    if "xgboost" in solvers:
        try:
            import_module("xgboost")
        except Exception as exc:
            raise ValueError("Could not load XGBoost. Install `pip install -e '.[khazaei,khazaei-xgboost]'` "
                             "and, on macOS, `brew install libomp`. "
                             f"Details: {str(exc).strip().splitlines()[0] or type(exc).__name__}") from exc


@contextmanager
def _lock(path):
    try:
        stream = path.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise ValueError(f"Another process may be working here: {path}") from exc
    try:
        with stream:
            stream.write(f"{getpid()}\n")
        yield
    finally:
        path.unlink()


def _dataset_path(base, options):
    path = Path("artifacts") / f"khazaei-{base.lower()}"
    if (options["instances"], options["seed"], options["branch_limit_scale"]) != (DEFAULT_INSTANCES, DEFAULT_SEED, 1.):
        path = path.with_name(f"{path.name}-n{options['instances']}-seed{options['seed']}-limit{options['branch_limit_scale']}")
    if "renewable_fraction" in options:
        path = path.with_name(f"{path.name}-renew{options['renewable_fraction']}")
    if options.get("cost_profile") == "quadratic":
        path = path.with_name(f"{path.name}-quadratic")
    return path


def _ensure_dataset(dataset, options, workers):
    if dataset.exists():
        return generate_khazaei_dataset(dataset, **options, workers=workers), True
    dataset.parent.mkdir(parents=True, exist_ok=True)
    with _lock(dataset.with_name(f".{dataset.name}.lock")):
        if dataset.exists():
            return generate_khazaei_dataset(dataset, **options, workers=workers), True
        with TemporaryDirectory(prefix=f".{dataset.name}-", dir=dataset.parent) as staging:
            temporary = Path(staging) / "dataset"
            manifest = generate_khazaei_dataset(temporary, **options, workers=workers)
            temporary.rename(dataset)
    return manifest, False


def _matching_training(directory, expected):
    report_path, model_path = directory / "training.json", directory / "model.joblib"
    if not report_path.is_file() or not model_path.is_file():
        return None
    try:
        report = read_json(report_path)
    except ValueError:
        return None
    if not isinstance(report, dict) or any(report.get(key) != value for key, value in expected.items()):
        return None
    versions = report.get("versions", {})
    if not isinstance(versions, dict):
        return None
    for package in ("joblib", "scikit-learn", "xgboost"):
        if versions.get(package) is not None and versions[package] != version(package):
            return None
    if (not isinstance(report.get("fit_seconds"), (float, int))
            or report.get("model_sha256") != artifact_hash(model_path)):
        return None
    return report


def _ensure_model(dataset, destination, settings, model_id, manifest_hash):
    solver, seed = settings["algorithm"], settings["seed"]
    expected = {**settings, "model_id": model_id, "source_manifest_sha256": manifest_hash}
    if destination.exists():
        report = _matching_training(destination, expected)
        if report is None:
            raise ValueError(f"Saved model does not match the run: {destination}")
        return report, str(destination)
    original = dataset / solver
    report = _matching_training(original, expected)
    source = str(original) if report is not None else None
    destination.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=f".{solver}-", dir=destination.parent) as staging:
        temporary = Path(staging) / "model"
        if report is None:
            report = train_classifier(dataset, temporary, algorithm=solver, seed=seed)
        else:
            temporary.mkdir()
            for name in ("model.joblib", "training.json"):
                copy2(original / name, temporary / name)
            if _matching_training(temporary, expected) is None:
                raise ValueError(f"Source model changed while copying: {original}")
        temporary.rename(destination)
    return report, source


def _verify_files(directory, files):
    for name, checksum in files.items():
        path = directory / name
        if not path.is_file() or artifact_hash(path) != checksum:
            raise ValueError(f"Saved run artifact is missing or changed: {path}")


def run_comparison(benchmark, solvers, *, output=None, dataset=None, instances=None, seed=None,
                   branch_limit_scale=None, workers=1, top_k=15, sample=None, renewable_fraction=None,
                   cost_profile=None, progress=print):
    """Run or reuse a benchmark and solver list. Return the directory and reuse status."""
    base = next((base for base, case in KHAZAEI_BASES.items() if benchmark.upper() in (base, case.upper())), None)
    if base is None:
        raise ValueError(f"Unsupported base {benchmark!r}; choose from {', '.join(KHAZAEI_BASES)}")
    solvers = list(solvers)
    if not solvers or len(set(solvers)) != len(solvers):
        raise ValueError("Choose one or more distinct solvers")
    if top_k < 1 or (sample is not None and sample < 0):
        raise ValueError("--top-k must be positive and --sample must be nonnegative")
    validate_workers(workers)
    benchmark = KHAZAEI_BASES[base]
    manifest_path = Path(dataset) / "manifest.json" if dataset is not None else None
    known = read_json(manifest_path)["configuration"] if manifest_path is not None and manifest_path.is_file() else {}
    options = {
        "benchmark": benchmark,
        "instances": instances if instances is not None else known.get("instances", DEFAULT_INSTANCES),
        "seed": seed if seed is not None else known.get("seed", DEFAULT_SEED),
        "branch_limit_scale": (branch_limit_scale if branch_limit_scale is not None else
                               known.get("simulation", {}).get("branch_limit_scale", 1.)),
    }
    default_fraction = default_renewable_fraction(benchmark)
    fraction = known.get("mean_renewable_fraction", default_fraction) if renewable_fraction is None else renewable_fraction
    if fraction != default_fraction:
        options["renewable_fraction"] = fraction
    if benchmark == "case162" or cost_profile not in (None, "official"):
        options["cost_profile"] = known.get("cost_profile", "official") if cost_profile is None else cost_profile
    if type(options["instances"]) is not int or options["instances"] < 2:
        raise ValueError("--instances must be at least 2")
    SimulationConfig(benchmark=benchmark, branch_limit_scale=options["branch_limit_scale"])
    settings = {solver: training_settings(solver, options["seed"]) for solver in solvers}
    dataset = (Path(dataset) if dataset is not None else _dataset_path(base, options)).resolve()
    cost_suffix = "_quadratic" if options.get("cost_profile") == "quadratic" else ""
    output = (Path(output) if output is not None else Path("artifacts") / f"{base}_{''.join(solvers)}{cost_suffix}").resolve()
    if output == dataset or (not dataset.exists() and output.is_relative_to(dataset)):
        raise ValueError("Use separate dataset and output directories")
    configuration = {**options, "base": base, "solvers": solvers, "dataset": str(dataset),
                     "top_k": top_k, "sample": sample}
    run_file = output / "run.json"
    try:
        output.mkdir(parents=True, exist_ok=False)
        created = True
    except FileExistsError:
        created = False
    with _lock(output / ".run.lock"):
        if created:
            state = {"schema_version": "1.0", "configuration": configuration, "status": "running", "models": {}}
        else:
            if not run_file.is_file():
                raise ValueError(f"{output} is not a saved comparison; choose another --output")
            state = read_json(run_file)
            if state.get("configuration") != configuration:
                raise ValueError(f"{output} has a different run configuration; choose another --output")
        if "dataset" in state:
            _verify_files(dataset, {"manifest.json": state["dataset"]["manifest_sha256"]})
        if state["status"] == "complete":
            _verify_files(output, state["artifacts"])
            generate_khazaei_dataset(dataset, **options, workers=workers)
            return output, True
        state["status"] = "running"
        state.pop("error", None)
        write_json_atomic(run_file, state)
        try:
            _check_dependencies(solvers)
            progress(f"Preparing shared dataset: {dataset}")
            manifest, reused = _ensure_dataset(dataset, options, workers)
            manifest_hash = artifact_hash(dataset / "manifest.json")
            state.setdefault("dataset", {"path": str(dataset), "manifest_sha256": manifest_hash, "reused": reused})
            write_json_atomic(run_file, state)
            paths, reports = {}, {}
            for solver in solvers:
                directory = output / "models" / solver
                progress(f"Preparing {solver} model")
                report, source = _ensure_model(dataset, directory, settings[solver], manifest["model_id"], manifest_hash)
                paths[solver] = directory / "model.joblib"
                reports[solver] = report
                state["models"].setdefault(solver, {"path": str(paths[solver].relative_to(output)),
                                                    "reused": source is not None, "source": source})
                write_json_atomic(run_file, state)
            progress("Evaluating classifiers and rendering the report")
            comparison = compare_classifiers(dataset, paths.values(), top_k=top_k)
            for model in comparison["models"]:
                model["fit_seconds"] = reports[model["algorithm"]]["fit_seconds"]
            net, example = load_example(dataset, paths, sample, top_k)
            write_json_atomic(output / "comparison.json", comparison)
            write_json_atomic(output / "example.json", example)
            temporary = output / "report.html.tmp"
            temporary.write_text(comparison_html(base, comparison, net, example), encoding="utf-8")
            temporary.replace(output / "report.html")
            files = [output / name for name in ("report.html", "comparison.json", "example.json")]
            for path in paths.values():
                files.extend((path, path.with_name("training.json")))
            state["artifacts"] = {str(path.relative_to(output)): artifact_hash(path) for path in files}
            state["status"] = "complete"
            write_json_atomic(run_file, state)
        except BaseException as exc:
            state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            write_json_atomic(run_file, state)
            raise
    return output, False
