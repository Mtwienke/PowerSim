"""Headless research commands. ML imports are intentionally lazy."""
import argparse
from importlib import import_module
import json
from pathlib import Path
import shlex
import sys

from .core.config import BENCHMARKS, SimulationConfig
from .core.solve import solve_reference
from .instance_generation.data import DatasetConfig, generate_dataset, load_dataset_instance
from .instance_generation.khazaei import (COST_PROFILES, DEFAULT_INSTANCES, KHAZAEI_BASES, KHAZAEI_BENCHMARKS,
                                          generate_khazaei_dataset)
from .instance_generation.network import make_case
from .research.khazaei import DEFAULT_EPOCHS, FIT_CLASSIFIERS


def _hidden_widths(value):
    try:
        widths = tuple(int(part) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use comma-separated positive hidden widths") from exc
    if not widths or min(widths) < 1:
        raise argparse.ArgumentTypeError("Hidden widths must be positive")
    return widths


def _learning_rates(value):
    try:
        return tuple(float(part) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use comma-separated learning rates") from exc


def _solver_callable(value):
    module, _, name = value.partition(":")
    if not module or not name:
        raise argparse.ArgumentTypeError("Use MODULE:CALLABLE for an alternative solver")
    try:
        solver = getattr(import_module(module), name)
    except (ImportError, AttributeError) as exc:
        raise argparse.ArgumentTypeError(f"Cannot import solver {value!r}: {exc}") from exc
    if not callable(solver):
        raise argparse.ArgumentTypeError(f"Solver {value!r} must be callable")
    return solver


def _parser():
    parser = argparse.ArgumentParser(prog="powersim", epilog="Shortcut: powersim IEEE30 lda svm xgboost")
    commands = parser.add_subparsers(dest="command", required=True)
    _add_data_commands(commands)
    _add_training_commands(commands)
    _add_prediction_commands(commands)
    return parser


def _add_data_commands(commands):
    run = commands.add_parser("run", help="Generate, train, evaluate, and save a base/solver comparison")
    run.set_defaults(handler=_run_data_command, error_parser=run)
    run.add_argument("base", help=f"Choose from: {', '.join(KHAZAEI_BASES)}")
    run.add_argument("solvers", metavar="solver", nargs="+", choices=FIT_CLASSIFIERS,
                     help=f"One or more of: {', '.join(FIT_CLASSIFIERS)}")
    run.add_argument("--dataset", type=Path, help="Use or create a dataset at this path")
    run.add_argument("--output", type=Path, help="Run directory (default: artifacts/BASE_solvers)")
    run.add_argument("--instances", type=int, help=f"Scenario draws (default: {DEFAULT_INSTANCES:,})")
    run.add_argument("--seed", type=int, help="Scenario and training seed (default: 2026)")
    run.add_argument("--branch-limit-scale", type=float, help="Branch limit multiplier (default: 1)")
    run.add_argument("--renewable-fraction", type=float, help="Mean renewable output / nominal gross demand")
    run.add_argument("--cost-profile", choices=COST_PROFILES, help="IEEE162 cost profile (default: official)")
    run.add_argument("--workers", type=int, default=1, help="Parallel reference solver workers (default: 1)")
    run.add_argument("--top-k", type=int, default=15)
    run.add_argument("--sample", type=int, help="Original held-out attempt number (default: first valid reference)")
    solve = commands.add_parser("reference", help="Solve and validate numerical OPF")
    solve.set_defaults(handler=_run_data_command)
    solve.add_argument("--physics", choices=["dc", "ac"], help="Physics for a bundled case (default: dc)")
    solve.add_argument("--benchmark", choices=BENCHMARKS, help="Bundled case (default: case30)")
    solve.add_argument("--branch-limit-scale", type=float, help="Branch limit multiplier (default: 1)")
    solve.add_argument("--solver", type=_solver_callable, metavar="MODULE:CALLABLE",
                       help="Alternative OPF dispatch solver (default: pandapower)")
    solve.add_argument("--dataset", type=Path, help="Solve a saved attempt using the dataset's network/configuration")
    solve.add_argument("--split", help="Saved split (default: iid_test)")
    solve.add_argument("--sample", type=int, help="Original zero-based attempt number (default: 0)")
    data = commands.add_parser("dataset", help="Generate seeded DC-OPF labels")
    data.set_defaults(handler=_run_data_command)
    data.add_argument("directory")
    data.add_argument("--preset", choices=["smoke", "paper"], default="smoke")
    data.add_argument("--seed", type=int, default=2026)
    data.add_argument("--benchmark", choices=BENCHMARKS, default="case30")
    data.add_argument("--branch-limit-scale", type=float, default=.9)
    data.add_argument("--workers", type=int, default=1, help="Independent OPF processes (default: 1)")
    data.add_argument("--config", help="JSON DatasetConfig overrides, including renewable conversion parameters")
    active_data = commands.add_parser("khazaei-dataset", help="Generate or reuse Gaussian IEEE DC-OPF scenarios")
    active_data.set_defaults(handler=_run_data_command)
    active_data.add_argument("directory", type=Path)
    active_data.add_argument("--benchmark", choices=KHAZAEI_BENCHMARKS, default="case30")
    active_data.add_argument("--instances", type=int, default=DEFAULT_INSTANCES,
                             help=f"Total scenario draws across all splits (default: {DEFAULT_INSTANCES:,})")
    active_data.add_argument("--seed", type=int, default=2026)
    active_data.add_argument("--branch-limit-scale", type=float, default=1.)
    active_data.add_argument("--renewable-fraction", type=float, help="Mean renewable output / nominal gross demand")
    active_data.add_argument("--cost-profile", choices=COST_PROFILES, help="IEEE162 cost profile (default: official)")
    active_data.add_argument("--workers", type=int, default=1, help="Independent OPF processes (default: 1)")


def _add_training_commands(commands):
    train = commands.add_parser("train", help="Train baseline or configurable physics-guided DC network")
    train.set_defaults(handler=_run_training_command)
    train.add_argument("dataset")
    train.add_argument("output")
    train.add_argument("--method", choices=["baseline", "physics-guided", "M1", "M2", "M3-example", "M4", "M5"], default="baseline")
    train.add_argument("--epochs", type=int, default=100)
    train.add_argument("--hidden", type=_hidden_widths, default=(200, 200, 200))
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--activation", choices=["tanh", "relu", "silu"], default="tanh")
    train.add_argument("--seed", type=int, default=2026)
    train.add_argument("--learning-rate", type=float, default=.001)
    train.add_argument("--checkpoint-selection", choices=["best_validation", "last"], default="best_validation")
    train.add_argument("--initialize-from", help="Compatible model checkpoint; weights only, with fresh Adam state")
    train.add_argument("--loss-weights", help='JSON overrides, e.g. \'{"L1":0,"L5":0.1}\'')
    train.add_argument("--config", help="JSON TrainConfig overrides (learning rate, perturbation, etc.)")
    decoder = commands.add_parser("decoder", help="Train frozen-network decoder and calibrate on validation only")
    decoder.set_defaults(handler=_run_training_command)
    decoder.add_argument("dataset")
    decoder.add_argument("model")
    decoder.add_argument("output")
    decoder.add_argument("--epochs", type=int, default=100)
    decoder.add_argument("--batch-size", type=int, default=64)
    decoder.add_argument("--hidden", type=_hidden_widths, default=(128,), help="One or more hidden widths, e.g. 128,128")
    decoder.add_argument("--learning-rate", type=float, default=.001)
    decoder.add_argument("--quantile", type=float, default=.95)
    decoder.add_argument("--error-units", choices=["normalized", "mw2", "mae_mw", "rmse_mw", "l1_mw", "linf_mw"], default="normalized")
    decoder.add_argument("--threshold", type=float, help="Explicit fixed threshold in the chosen score units (not an accuracy guarantee)")
    decoder.add_argument("--seed", type=int, default=2026)
    decoder.add_argument("--config", help="JSON decoder overrides, including activation, feature layer and optimizer numerics")
    calibration = commands.add_parser("calibrate", help="Recalibrate a decoder threshold on validation only")
    calibration.set_defaults(handler=_run_calibration)
    calibration.add_argument("dataset")
    calibration.add_argument("model")
    calibration.add_argument("decoder")
    calibration.add_argument("output")
    calibration.add_argument("--quantile", type=float, default=.95)
    calibration.add_argument("--error-units", choices=["normalized", "mw2", "mae_mw", "rmse_mw", "l1_mw", "linf_mw"])
    calibration.add_argument("--threshold", type=float, help="Explicit fixed threshold instead of a validation quantile")
    pilot = commands.add_parser("pilot", help="Shared-M1, warm-started Gao training pilot on an existing DC dataset")
    pilot.set_defaults(handler=_run_training_command)
    pilot.add_argument("dataset")
    pilot.add_argument("output")
    pilot.add_argument("--pretrain-epochs", type=int, default=1000)
    pilot.add_argument("--fine-tune-epochs", type=int, default=200)
    pilot.add_argument("--learning-rates", type=_learning_rates, default=(.01,), help="Add 0.001 as an explicit stability control")
    pilot.add_argument("--hidden", type=_hidden_widths, default=(200, 200, 200))
    pilot.add_argument("--activation", choices=["tanh", "relu", "silu"], default="tanh")
    pilot.add_argument("--batch-size", type=int, default=64)
    pilot.add_argument("--seed", type=int, default=2027)
    pilot.add_argument("--checkpoint-selection", choices=["last", "best_validation"], default="last")
    pilot.add_argument("--perturb-std-normalized", type=float, default=.1)
    execution = pilot.add_mutually_exclusive_group()
    execution.add_argument("--plan", action="store_true", help="Validate and print the plan without writing or training")
    execution.add_argument("--resume", action="store_true", help="Verify and reuse completed stages; preserve interrupted attempts")
    evaluation = commands.add_parser("evaluate", help="Evaluate raw learned and optional decoder/OPF hybrid")
    evaluation.set_defaults(handler=_run_training_command)
    evaluation.add_argument("dataset")
    evaluation.add_argument("model")
    evaluation.add_argument("output")
    evaluation.add_argument("--split", default="iid_test")
    evaluation.add_argument("--decoder")
    evaluation.add_argument("--workers", type=int, default=1, help="Independent scenario processes (default: 1)")
    evaluation.add_argument("--prediction-format", choices=["jsonl", "jsonl.gz"], default="jsonl")
    evaluation.add_argument("--decoder-norm-sensitivity", action="store_true")


def _add_prediction_commands(commands):
    active_train = commands.add_parser("khazaei-train", help="Train a DC-OPF active-set classifier")
    active_train.set_defaults(handler=_run_active_set_command)
    active_train.add_argument("dataset", type=Path)
    active_train.add_argument("output", type=Path)
    active_train.add_argument("--algorithm", choices=FIT_CLASSIFIERS, default="lda")
    active_train.add_argument("--max-classes", type=int, help="Keep only the most frequent training classes")
    active_train.add_argument("--seed", type=int, default=2026)
    active_train.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Maximum epochs for the neural classifier")
    active_evaluate = commands.add_parser("khazaei-evaluate", help="Compare held-out top-k accuracy of one or more classifiers")
    active_evaluate.set_defaults(handler=_run_active_set_command, error_parser=active_evaluate)
    active_evaluate.add_argument("dataset", type=Path)
    active_evaluate.add_argument("model", type=Path, nargs="+",
                                 help="Model files or training directories (relative to cwd or the dataset)")
    active_evaluate.add_argument("--split", default="iid_test")
    active_evaluate.add_argument("--top-k", type=int, default=15)
    active_evaluate.add_argument("--dispatch", action="store_true",
                                 help="Audit dispatch and compare cost, dispatch calculation time and latency at the requested k")
    active_predict = commands.add_parser("khazaei-predict", help="Predict active sets and optionally recover DC dispatch")
    active_predict.set_defaults(handler=_run_active_set_command, error_parser=active_predict)
    active_predict.add_argument("dataset", type=Path)
    active_predict.add_argument("model", type=Path,
                                help="Model file or training directory (relative to cwd or the dataset)")
    active_predict.add_argument("--split", default="iid_test")
    active_predict.add_argument("--sample", type=int, default=0, help="Original zero-based attempt number")
    active_predict.add_argument("--top-k", type=int, default=15)
    active_predict.add_argument("--active-only", action="store_true", help="Skip dispatch recovery and power flow")
    view = commands.add_parser("plot-solution", help="Export a dispatch or active constraints as standalone HTML")
    view.set_defaults(handler=_plot_solution)
    view.add_argument("output", type=Path)
    view.add_argument("--benchmark", choices=BENCHMARKS, default="case30")
    view.add_argument("--physics", choices=["dc", "ac"], default="dc")
    view.add_argument("--branch-limit-scale", type=float, default=1.)
    view.add_argument("--dataset", type=Path, help="Replay the saved reference instead of solving a new case")
    view.add_argument("--split", default="iid_test")
    view.add_argument("--sample", type=int, default=0, help="Original zero-based attempt number (not filtered row)")
    view.add_argument("--active-set", type=Path, help="Plot binding asset IDs from JSON without solving")
    infer = commands.add_parser("infer", help="Online DC hybrid prediction; rejected cases logged separately")
    infer.set_defaults(handler=_infer)
    infer.add_argument("dataset", help="Source manifest/configuration (not held-out inputs)")
    infer.add_argument("model")
    infer.add_argument("decoder")
    infer.add_argument("input", help="JSON file containing the ordered net_load_mw array")
    infer.add_argument("--production-log", required=True)


def _run_data_command(args, parser):
    if args.command == "run":
        from .research.active_set_run import run_comparison

        try:
            output, reused = run_comparison(
                args.base, args.solvers, output=args.output, dataset=args.dataset, instances=args.instances,
                seed=args.seed, branch_limit_scale=args.branch_limit_scale, workers=args.workers, top_k=args.top_k,
                sample=args.sample, renewable_fraction=args.renewable_fraction, cost_profile=args.cost_profile,
                progress=lambda message: print(message, file=sys.stderr, flush=True),
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(f"{'Reused' if reused else 'Saved'} report: {output / 'report.html'}")
        print(f"Streamlit: streamlit run app.py -- --run {shlex.quote(str(output))}")
        return 0
    if args.command == "reference":
        choices = {"physics_mode": args.physics, "benchmark": args.benchmark,
                   "branch_limit_scale": args.branch_limit_scale}
        overrides = {name: value for name, value in choices.items() if value is not None}
        if args.dataset is not None:
            if overrides:
                parser.error("--dataset uses its saved physics, benchmark and branch limits")
            instance = load_dataset_instance(args.dataset, args.split or "iid_test", args.sample or 0)
            result = solve_reference(instance, solver=args.solver)
        else:
            if args.split is not None or args.sample is not None:
                parser.error("--split and --sample require --dataset")
            config = SimulationConfig(**overrides)
            result = solve_reference(make_case(config), config, solver=args.solver)
        print(json.dumps(result.to_dict(), indent=2, allow_nan=False))
        return 0 if result.status == "ok" else 1
    if args.command == "dataset":
        values = {"seed": args.seed, "simulation": SimulationConfig(benchmark=args.benchmark,
                                                                   branch_limit_scale=args.branch_limit_scale)}
        if args.config:
            from .instance_generation.data import RenewableConfig
            overrides = json.loads(Path(args.config).read_text())
            if "simulation" in overrides:
                overrides["simulation"] = SimulationConfig(**overrides["simulation"])
            if "renewable" in overrides:
                overrides["renewable"] = RenewableConfig(**overrides["renewable"])
            values.update(overrides)
        manifest = generate_dataset(args.directory, DatasetConfig.preset(args.preset, **values), workers=args.workers)
        print(json.dumps(manifest["splits"], indent=2))
        return 0
    if args.command == "khazaei-dataset":
        try:
            manifest = generate_khazaei_dataset(args.directory, benchmark=args.benchmark, instances=args.instances,
                                                seed=args.seed, branch_limit_scale=args.branch_limit_scale,
                                                workers=args.workers, renewable_fraction=args.renewable_fraction,
                                                cost_profile=args.cost_profile)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps({split: {key: stats[key] for key in ("requested", "valid", "samples_with_active_branch")}
                          for split, stats in manifest["splits"].items()}, indent=2))
        return 0

def _run_training_command(args, _parser):
    if args.command == "train":
        from .solvers.gao_double_neural.ml import METHOD_WEIGHTS, TrainConfig, train_model
        weights = dict(METHOD_WEIGHTS[args.method])
        if args.loss_weights:
            weights.update(json.loads(args.loss_weights))
        values = {"hidden": args.hidden, "activation": args.activation,
                  "epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed, "loss_weights": weights,
                  "learning_rate": args.learning_rate, "checkpoint_selection": args.checkpoint_selection}
        if args.config:
            values.update(json.loads(Path(args.config).read_text()))
        report = train_model(args.dataset, args.output, TrainConfig(**values), initialize_from=args.initialize_from)
        print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))
        return 0
    if args.command == "decoder":
        from .solvers.gao_double_neural.ml import train_decoder
        values = {"epochs": args.epochs, "batch_size": args.batch_size, "hidden": args.hidden,
                  "quantile": args.quantile, "units": args.error_units, "seed": args.seed,
                  "threshold": args.threshold, "learning_rate": args.learning_rate}
        if args.config:
            values.update(json.loads(Path(args.config).read_text()))
        report = train_decoder(args.dataset, args.model, args.output, **values)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "pilot":
        from .research.pilot import PilotConfig, pilot_plan, run_pilot
        config = PilotConfig(seed=args.seed, pretrain_epochs=args.pretrain_epochs,
                             fine_tune_epochs=args.fine_tune_epochs, learning_rates=args.learning_rates,
                             hidden=args.hidden, activation=args.activation, batch_size=args.batch_size,
                             checkpoint_selection=args.checkpoint_selection,
                             perturb_std_normalized=args.perturb_std_normalized)
        report = (pilot_plan(args.dataset, config) if args.plan else
                  run_pilot(args.dataset, args.output, config, resume=args.resume))
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "evaluate":
        from .research.experiments import evaluate_model
        report = evaluate_model(args.dataset, args.model, args.output, split=args.split,
                                 decoder_path=args.decoder, workers=args.workers,
                                 prediction_format=args.prediction_format,
                                 decoder_norm_sensitivity=args.decoder_norm_sensitivity)
        print(json.dumps(report, indent=2))
        return 0

def _run_active_set_command(args, parser):
    if args.command == "khazaei-train":
        from .research.khazaei import train_classifier

        report = train_classifier(args.dataset, args.output, algorithm=args.algorithm, max_classes=args.max_classes,
                                  seed=args.seed, epochs=args.epochs)
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    if args.command == "khazaei-evaluate":
        from .output_generation.active_set_report import compare_classifiers, evaluate_classifier
        from .solvers.khazaei.classifier import load_classifier

        try:
            if len(args.model) == 1:
                classifier = load_classifier(args.model[0], dataset=args.dataset)
                report = evaluate_classifier(args.dataset, classifier, split=args.split, top_k=args.top_k,
                                             dispatch=args.dispatch)
            else:
                report = compare_classifiers(args.dataset, args.model, split=args.split, top_k=args.top_k,
                                             dispatch=args.dispatch)
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    if args.command == "khazaei-predict":
        from .solvers.khazaei.classifier import load_classifier

        try:
            classifier = load_classifier(args.model, dataset=args.dataset)
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        instance = load_dataset_instance(args.dataset, args.split, args.sample)
        candidates = classifier.predict(instance, top_k=args.top_k)
        status = "ok"
        output = {
            "physics_mode": "dc", "model_id": classifier.model_id, "bus_ids": classifier.bus_ids,
            "active_set": candidates[0].to_dict(), "candidates": [candidate.to_dict() for candidate in candidates],
        }
        if not args.active_only:
            from .solvers.khazaei.recovery import KhazaeiSolver

            solver = KhazaeiSolver(classifier, instance, top_k=args.top_k)
            result = solve_reference(instance, solver=lambda case: solver.recovery.dispatch(case.net_load_mw, candidates))
            status = result.status
            output["dispatch"] = result.to_dict()
        print(json.dumps({"status": status, **output}, indent=2, allow_nan=False))
        return 0 if status == "ok" else 1


def _plot_solution(args, parser):
    from .output_generation.solution_view import dataset_solution, solution_figure

    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.dataset:
        net, result, demand, renewables = dataset_solution(args.dataset, args.split, args.sample)
        label = f"{net.name or 'Saved reference'} · {args.split}, attempt {args.sample}"
    else:
        config = SimulationConfig(args.physics, args.benchmark, branch_limit_scale=args.branch_limit_scale)
        net = make_case(config)
        result = {} if args.active_set else solve_reference(net, config).to_dict()
        demand = renewables = label = None
    if args.active_set:
        payload = json.loads(args.active_set.read_text())
        if not isinstance(payload, dict):
            parser.error("--active-set expects a JSON object of binding asset IDs")
        result = payload if "active_set" in payload else {"active_set": payload}
        if result["active_set"] is None:
            parser.error("No active set in the supplied result")
    figure = solution_figure(net, result, demand=demand, renewables=renewables, label=label)
    with args.output.open("x", encoding="utf-8") as output:
        figure.write_html(output, include_plotlyjs=True)
    status = "ok" if args.active_set else result["status"]
    print(f"{status}: {args.output}")
    return 0 if status == "ok" else 1


def _run_calibration(args, _parser):
    from .solvers.gao_double_neural.ml import recalibrate_decoder

    report = recalibrate_decoder(args.dataset, args.model, args.decoder, args.output,
                                 quantile=args.quantile, units=args.error_units, threshold=args.threshold)
    print(json.dumps(report, indent=2))
    return 0


def _infer(args, _parser):
    from dataclasses import asdict
    from .instance_generation.data import load_dataset
    from .instance_generation.network import apply_nodal_loads
    from .solvers.gao_double_neural.hybrid import HybridPredictor
    from .solvers.gao_double_neural.ml import load_decoder, load_model

    manifest, _ = load_dataset(args.dataset)
    if Path(args.production_log).resolve().is_relative_to(Path(args.dataset).resolve()):
        raise ValueError("Production rejection log must be separate from dataset/held-out artifacts")
    model, checkpoint = load_model(args.model)
    if checkpoint["model_id"] != manifest["model_id"]:
        raise ValueError("Model/configuration mismatch")
    if manifest["configuration"]["simulation"]["physics_mode"] != "dc":
        raise ValueError("DC-trained inference cannot be used as an AC method")
    decoder, meta = load_decoder(args.decoder, args.model, model)
    values = json.loads(Path(args.input).read_text())

    def fallback():
        config = SimulationConfig(**manifest["configuration"]["simulation"])
        net = make_case(config)
        apply_nodal_loads(net, values)
        return solve_reference(net, config)

    result = HybridPredictor(model, decoder, meta, manifest["generator_ids"]).predict(
        values, fallback, production_log=args.production_log)
    print(json.dumps(asdict(result), indent=2, allow_nan=False))
    return 1 if result.status == "failed" else 0


def main(argv: list[str] | tuple[str, ...] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and (argv[0].upper() in KHAZAEI_BASES or argv[0].lower().startswith(("ieee", "case"))):
        argv.insert(0, "run")
    parser = _parser()
    args = parser.parse_args(argv)
    return args.handler(args, getattr(args, "error_parser", parser))


if __name__ == "__main__":
    raise SystemExit(main())
