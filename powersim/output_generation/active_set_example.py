"""Save one held-out active-set example and an offline comparison report."""
from html import escape

from ..core.active_set import ActiveSet
from ..core.config import SimulationConfig
from ..core.problem import OPFInstance
from ..instance_generation.data import load_dataset_attempt, scenario_injections
from ..instance_generation.network import apply_nodal_loads
from ..solvers.khazaei.classifier import load_classifier
from .solution_view import solution_figure


def load_example(dataset, model_paths, sample, top_k):
    split = "iid_test"
    net, manifest, record = load_dataset_attempt(dataset, split, sample)
    ref = record["reference"]
    if ref["status"] != "ok" or not ref["metrics"].get("feasible"):
        raise ValueError(f"{split} attempt {sample} has no valid numerical reference; choose another --sample")
    branches = ref["branches"]
    reference = ActiveSet.from_masks(
        ref["generator_ids"], ref["active_lower"], ref["active_upper"],
        [b["asset_id"] for b in branches], [b["active"] for b in branches], [b["p_from_mw"] for b in branches],
    )
    apply_nodal_loads(net, record["net_load_mw"])
    instance = OPFInstance(net, SimulationConfig(**manifest["configuration"]["simulation"]))
    predictions = {}
    for solver, path in model_paths.items():
        ranked = load_classifier(path).predict(instance, top_k=top_k)
        predictions[solver] = {"active_set": ranked[0].to_dict(), "matches_reference": ranked[0] == reference,
                               "candidates": [candidate.to_dict() for candidate in ranked]}
    example = {
        "split": split, "sample": record["number"], "scenario_id": record["scenario_id"],
        "model_id": manifest["model_id"], "bus_ids": manifest["bus_ids"],
        "gross_load_mw": record["gross_load_mw"], "injections_mw": scenario_injections(manifest, record),
        "net_load_mw": record["net_load_mw"], "reference": reference.to_dict(), "predictions": predictions,
    }
    return net, example


def comparison_html(base, comparison, net, example):
    """Render the held-out metrics and all example plots in one offline HTML document."""
    rows = []
    for model in comparison["models"]:
        for k, accuracy in model["top_k_accuracy"].items():
            rows.append(f"<tr><td>{escape(model['algorithm'])}</td><td>{int(k)}</td><td>{accuracy:.2%}</td>"
                        f"<td>{model['unrepresented_samples']}</td><td>{model['fit_seconds']:.4g}</td>"
                        f"<td>{model['batch_ranking_seconds']:.4g}</td></tr>")
    sections = {"Numerical OPF reference": example["reference"]}
    for solver, prediction in example["predictions"].items():
        verdict = "matches reference" if prediction["matches_reference"] else "differs from reference"
        sections[f"{solver} top-1 prediction ({verdict})"] = prediction["active_set"]
    plots = []
    for i, (label, active_set) in enumerate(sections.items()):
        figure = solution_figure(net, {"active_set": active_set, "model_id": example["model_id"],
                                       "bus_ids": example["bus_ids"], "physics_mode": "dc"},
                                 demand=example["gross_load_mw"], renewables=example["injections_mw"], label=label)
        plots.append(figure.to_html(full_html=False, include_plotlyjs=(i == 0)))
    title = f"{escape(base)} active-set comparison"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{font: 16px system-ui, sans-serif; margin: 2rem auto; padding: 0 1rem; max-width: 90rem;}}
table {{border-collapse: collapse;}} th, td {{padding: .35rem .65rem; border-bottom: 1px solid #ddd; text-align: left;}}
</style></head><body>
<h1>{title}</h1>
<p>{comparison['labeled_samples']:,} valid references out of {comparison['requested_samples']:,} held-out attempts.
Accuracy is an exact active-set match. Batch times cover ranking only.</p>
<table><thead><tr><th>Solver</th><th>k</th><th>Top-k accuracy</th><th>Unrepresented cases</th>
<th>Training (s)</th><th>Batch ranking (s)</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<h2>Example: {escape(example['split'])} attempt {example['sample']}</h2>
<p>Red indicates a binding branch or generator bound. All plots show the same saved scenario.
Scenario ID: <code>{escape(example['scenario_id'])}</code>.</p>
{''.join(plots)}
</body></html>
"""
