# Khazaei–Zhao DC-OPF active-set solvers

This implementation follows Sections II–IV of Hossein Khazaei and Yue Zhao,
*Physics-Aware Fast Learning and Inference for Predicting Active Set of DC-OPF*.
It uses the same dataset and instance formats as the other PowerSim solvers.
The Gaussian scenario generator adapts the paper's IEEE-162-dtc experiment to
the bundled IEEE grids.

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

The shortcut accepts any of `IEEE14`, `IEEE30`, `IEEE57`, `IEEE118`, or `IEEE300`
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

Choose `case14`, `case30`, `case57`, `case118`, or `case300` with `--benchmark`.
The default is `case30` with the original branch limits. The generator uses
independent, unclipped Gaussian draws: gross bus demand has a 6% coefficient
of variation around the benchmark load; renewable output has a 30% coefficient
of variation. Six equally weighted sites have total mean output equal to 50%
of nominal gross demand (94.6 MW on IEEE‑30). IEEE‑30 uses PowerSim bus indices
7, 13, 18, 20, 23, and 29. Other grids use six reproducibly selected buses without
conventional generators. Any fixed benchmark injections are retained separately.
These siting and allocation choices adapt the paper's 37-producer setup.

`--instances` counts scenario draws across `train` and `iid_test` (80/20, with
test rounded up). Compressed records preserve all draws and any failed numerical
references. `dataset.npz` contains only valid labels; it does not compute KKT
sensitivities. Repeating the command in the same directory with the same
benchmark, count, seed, and branch limits reuses the saved files after checking
their hashes. Use a different directory to change those settings.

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
- **Recovery:** for each candidate, solve the equality-constrained quadratic
  problem using a cached affine KKT map. The map retains offsets from linear
  costs, generator bounds, and fixed shunt/phase-shift terms. Candidates must
  satisfy all original bounds, including those absent from the predicted set.
  Choose the least-cost feasible candidate, then run PowerSim's independent
  DC power-flow audit. Recovery requires strictly convex generator costs and
  a supported single-slack DC network. If no predicted candidate is feasible,
  the solver returns a failure. A feasible prediction can still be suboptimal.
