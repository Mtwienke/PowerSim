# Khazaei–Zhao DC-OPF active-set solvers

This implementation follows Sections II–IV of Hossein Khazaei and Yue Zhao,
*Physics-Aware Fast Learning and Inference for Predicting Active Set of DC-OPF*.
It uses the same dataset and instance formats as the other PowerSim solvers.
The Gaussian scenario generator supports the paper's IEEE-162-dtc grid and
smaller bundled IEEE controls. The [IEEE-162 study](#ieee-162-cost-comparison)
documents the cost and scenario assumptions that differ from the paper.

## Code layout

Each classifier has its own directory in `powersim/solvers/`:
[`lda`](../powersim/solvers/lda/), [`svm`](../powersim/solvers/svm/),
[`active_set_nn`](../powersim/solvers/active_set_nn/), and
[`xgboost`](../powersim/solvers/xgboost/). They use the same model artifact and
dispatch recovery in [`solvers/khazaei/`](../powersim/solvers/khazaei/).
[`research/khazaei.py`](../powersim/research/khazaei.py) selects and trains a
classifier. [`output_generation/active_set_report.py`](../powersim/output_generation/active_set_report.py)
evaluates saved models on the same held-out cases.

## Run a comparison in one command

```sh
pip install -e '.[khazaei,khazaei-xgboost]'
powersim IEEE30 lda svm xgboost
streamlit run app.py -- --run artifacts/IEEE30_ldasvmxgboost
```

You can also open `artifacts/IEEE30_ldasvmxgboost/report.html` directly in a
browser. The self-contained report includes held-out top-*k* metrics and
interactive plots for the numerical reference and each model's top-ranked
active set, all on one example. Reports also save `comparison.json`,
`example.json`, `run.json`, and `models/<solver>/` for later inspection.

The shortcut accepts `IEEE14`, `IEEE30`, `IEEE57`, `IEEE118`, `IEEE162`, or `IEEE300`
and one or more of `lda`, `svm`, `nn`, and `xgboost`. On macOS XGBoost requires
`libomp` (`brew install libomp`). For a quick run:

```sh
powersim IEEE14 lda --instances 128 --output artifacts/ieee14-quick
```

The default IEEE-30 dataset is `artifacts/khazaei-ieee30`. Use `--dataset PATH`
to select a different saved dataset; unspecified scenario settings then come
from its manifest. `--seed`, `--workers`, and `--branch-limit-scale` let you
configure generation; `--top-k` and `--sample` control the report. The default
example is the first valid held-out attempt, and `--sample` uses the original
zero-based attempt number.

Matching datasets and models are reused. The runner can also import compatible
models already saved in `<dataset>/<solver>/`. Repeat the same command to
reuse the report or continue after a failed stage; use a new `--output` to change
the configuration. If a hard kill leaves a lock, confirm the PID recorded in
it has stopped before removing that lock.

## Generate scenarios

```sh
# Paper-scale count on IEEE-30: 44,220 training and 11,056 held-out draws.
powersim khazaei-dataset artifacts/khazaei-ieee30 --workers 4
# Smaller congestion study with the same sampling assumptions.
powersim khazaei-dataset artifacts/khazaei-stress --benchmark case30 \
  --instances 500 --seed 2026 --branch-limit-scale .6
```

Choose `case14`, `case30`, `case57`, `case118`, `case162`, or `case300` with `--benchmark`.
The default is `case30` with the original branch limits. All cases use independent,
unclipped Gaussian draws: gross bus demand has a 6% coefficient of variation
around the benchmark load; renewable output has a 30% coefficient of variation.
Except for IEEE-162, six equally weighted sites default to a total mean output of
50% of nominal gross demand (94.6 MW on IEEE‑30). IEEE‑30 uses PowerSim bus indices
7, 13, 18, 20, 23, and 29. The other six-site cases use reproducibly selected
buses without conventional generators. Fixed benchmark injections are retained separately.

`--instances` counts scenario draws across all splits. The six-site cases use
`train` and `iid_test` (80/20, with test rounded up). Compressed records preserve
all draws and any failed numerical references. `dataset.npz` contains only valid
labels; it does not compute KKT sensitivities. Repeating the command with the
same settings reuses the saved files after checking their hashes. Use a
different directory to change those settings.

## IEEE-162 cost comparison

PowerSim bundles the [PGLib v23.07 IEEE-162-dtc case](https://github.com/power-grid-lib/pglib-opf/blob/v23.07/pglib_opf_case162_ieee_dtc.m)
with [source attribution](../powersim/instance_generation/benchmarks/ieee162.LICENSE.md).
The DC equivalent preserves the 162 source bus numbers, 12 generator bounds, and
284 directed branch rows, including parallel branches. It folds transformer
tap magnitudes into DC reactance. At the original ratings, all published angle
limits are redundant; if ratings are increased, the equivalent retains those
angle limits.

IEEE-162 defaults to **15%** mean renewable output relative to positive gross
load. Negative published demands are fixed injections. The paper's 37 producer
placements are used, including independent draws at co-located producers. The
attempted splits are approximately 70% train, 10% validation, and 20% test.
Change the fraction with `--renewable-fraction`. The paper's 50% is an explicit
experiment option; it produced very few feasible cases in preflight with the
public data and limits. The 15% protocol is a paper-inspired adaptation.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for profile in official quadratic; do
  run="artifacts/ieee162-course-$profile"
  powersim IEEE162 lda svm xgboost --instances 4096 --seed 2026 --workers 4 \
    --cost-profile "$profile" --dataset "$run-data" --output "$run"
  powersim khazaei-evaluate "$run-data" "$run/models/lda" "$run/models/svm" \
    "$run/models/xgboost" --top-k 3 --dispatch > "$run/dispatch-k3.json"
done
```

- **`official`** retains the published linear costs and labels dispatches
  with a HiGHS LP, independently audited by pandapower DC power flow.
- **`quadratic`** keeps each published linear coefficient \(b_g\) and sets
  \(a_g = 0.01 b_g / (2 P_{g,\max})\) in \(a_g P_g^2 + b_g P_g\). This raises
  marginal cost by 1% at \(P_{g,\max}\). Labels are solved independently by
  pandapower's numerical DC-OPF.

Using the same seed and attempt count yields matching scenario IDs and inputs
across profiles. Join by scenario ID if either numerical solver omits a label.
Each report measures cost gaps against that profile's own numerical objective.
The optional `--dispatch` evaluation compares frequency ranking, LDA using only
total net demand, and the trained classifiers at the same candidate budget. It
reports exact matches, independently audited feasibility before any fallback,
and feasible-only objective gaps. Median and p95 are saved separately for
dispatch calculation, ranking plus dispatch calculation, and latency including
the independent DC power-flow audit. Fixed-network solver and recovery setup
are excluded from all three measurements. Repeat with a different `--top-k` to
evaluate another candidate budget.

In the 4,096-draw study above, both profiles yielded valid references and
binding branches on every draw. All paired active-set labels agreed. The test
set contained 15 classes and 11 distinct signed branch patterns; the largest
class held 403 of 820 cases. This isolates the effect of a 1% cost perturbation
at 15% renewables on one scenario seed. It does not reproduce the paper's
50%-renewable class distribution or accuracy/runtime results.

| Ranking | Exact top-1 | Exact top-3 | Audited feasible and within 0.01% of reference cost at `k=3` |
| --- | ---: | ---: | ---: |
| Training frequency | 403 / 820 | 762 / 820 | 763 / 820 |
| Total-demand LDA | 404 / 820 | 762 / 820 | 763 / 820 |
| Nodal LDA | 686 / 820 | 803 / 820 | 803 / 820 |
| Nodal linear SVM | 730 / 820 | 805 / 820 | 805 / 820 |
| Nodal XGBoost | 587 / 820 | 785 / 820 | 785 / 820 |

These counts were identical across the cost profiles. True active sets
recovered all 820 references for each profile.

On an Apple M2 Pro with the thread settings above, the official LP took
**2.657 ms median / 2.934 ms p95** per case for dispatch calculation, including
the per-case right-hand side. LDA's cached recovery, feasibility screening,
and cost selection took **0.176 / 0.221 ms**, a **15.1×** median speedup.
With ranking included, LDA took **0.205 ms** at the median (**12.9×**),
linear SVM **0.548 ms** (**4.8×**), and XGBoost **0.501 ms** (**5.3×**).
The respective official LP and LDA medians including the independent audit
were **23.99 ms** and **21.26 ms**. Timings include unsuccessful attempts and
exclude fallback: LDA returned no audited dispatch on 17 cases and SVM on 15.

For the quadratic profile, PYPOWER's internal median/p95 time on the prepared
case was **46.27 / 50.47 ms**, versus **0.175 / 0.219 ms** for LDA recovery.
This comparison uses another reference solver and formulation; it is not an
estimate of the isolated effect of quadratic costs.

## Train, compare, and plot

```sh
pip install -e '.[khazaei]'
powersim khazaei-dataset artifacts/khazaei-data --instances 128 --branch-limit-scale .6
powersim khazaei-train artifacts/khazaei-data artifacts/khazaei-lda --algorithm lda
powersim khazaei-evaluate artifacts/khazaei-data artifacts/khazaei-lda/model.joblib --top-k 15
powersim khazaei-predict artifacts/khazaei-data artifacts/khazaei-lda/model.joblib \
  --split iid_test --sample 0 --top-k 15
```

Generating a dataset does not train models. Use a new output directory for
each model. Evaluation and prediction accept the training directory or its
`model.joblib` file. Relative paths are checked in the working directory first,
then inside the dataset directory. Load models only from trusted training runs.
For `--algorithm xgboost`, install
`pip install -e '.[khazaei,khazaei-xgboost]'`. XGBoost's macOS wheel requires
the OpenMP runtime (`brew install libomp`).

Pass several saved models to get one comparison report. Each model is evaluated
independently on the same split, and the report includes its top-*k* accuracy
and batch ranking time.

```sh
DATASET=artifacts/khazaei-ieee30
powersim khazaei-train "$DATASET" "$DATASET/lda" --algorithm lda
powersim khazaei-train "$DATASET" "$DATASET/svm" --algorithm svm
powersim khazaei-evaluate "$DATASET" lda/model.joblib svm/model.joblib --top-k 15
```

Use `--active-only` to skip dispatch recovery and the power-flow audit:

```sh
powersim khazaei-predict artifacts/khazaei-data artifacts/khazaei-lda/model.joblib \
  --split iid_test --sample 0 --top-k 5 --active-only > active.json
powersim plot-solution active.html --dataset artifacts/khazaei-data \
  --split iid_test --sample 0 --active-set active.json
```

The JSON `active_set` is the highest-ranked prediction; `candidates` lists
the alternatives in rank order. A full run also returns a standard PowerSim
`dispatch` result, whose diagnostics identify which candidate was selected.
The active-only plot uses red for binding lines, transformers, and buses with
a binding generator; hover text identifies the bound. It shows no flow arrows
or inferred generation values. `plot-solution --active-set` also accepts a
standalone JSON object with any of the keys `generator_lower`, `generator_upper`,
`branch_lower`, and `branch_upper`, each an array of PowerSim asset IDs.

In Python, use the same instance as other solver backends:

```python
from powersim.core.solve import solve_reference
from powersim.instance_generation.data import load_dataset_instance
from powersim.output_generation.solution_view import solution_figure
from powersim.solvers.khazaei.classifier import load_classifier
from powersim.solvers.khazaei.recovery import KhazaeiSolver

case = load_dataset_instance("artifacts/khazaei-data")
classifier = load_classifier("artifacts/khazaei-lda/model.joblib")
solver = KhazaeiSolver(classifier, case, top_k=15)
dispatch = solve_reference(case, solver=solver)
binding = classifier.predict(case, top_k=1)[0]
figure = solution_figure(case.copy_network(), binding)
```

## Modeling choices

- **Labels:** each distinct combination of binding generator limits and
  signed branch limits is one class. Branch sign is taken from the saved
  from-end flow. Power balance is implicit in every class. Fits use only valid
  training labels; evaluation reports exact top-*k* matches on valid held-out
  labels, with unseen or excluded classes counted as misses. `requested_samples`
  includes attempts that did not yield a valid label. The ranking depth is
  capped by the number of classes the model learned.
- **Classifiers:** `lda` uses empirical priors and pooled covariance with a
  `1e-9` diagonal floor in standardized coordinates. `svm` uses one-vs-one
  linear SVMs with pairwise Platt probabilities, maintaining the 134-class
  limit given in Table I and Section IV's runtime discussion (its prose also
  says 124). `nn` has two 810-unit ReLU hidden layers and a multiclass output;
  the default training budget is 200 epochs. `xgboost` uses histogram-based
  gradient boosting and defaults to the top 71 classes. Where training
  settings are unspecified in the paper, these are implementation choices.
- **Recovery:** for each candidate, use a cached affine map from its binding
  equalities or KKT system. The map retains offsets from linear
  costs, generator bounds, and fixed shunt/phase-shift terms. Candidates must
  satisfy all original bounds, including those absent from the predicted set.
  Choose the least-cost feasible candidate, then run PowerSim's independent
  DC power-flow audit. Recovery supports convex costs (including linear) on a
  single-slack DC network. If the equalities and objective do not determine a
  unique recovery, skip that candidate. If none passes, the solver returns a
  failure. A feasible prediction can still be suboptimal.
