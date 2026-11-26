# Khazaei–Zhao DC-OPF active-set solvers

This implementation follows Sections II–IV of Hossein Khazaei and Yue Zhao,
*Physics-Aware Fast Learning and Inference for Predicting Active Set of DC-OPF*.
It uses existing PowerSim DC datasets and instances. It does not reproduce the
paper's IEEE-162-dtc network, 37 renewable placements, or the 55,276-sample run.

## Code layout

Each classifier has its own directory in `powersim/solvers/`:
[`lda`](../powersim/solvers/lda/), [`svm`](../powersim/solvers/svm/),
[`active_set_nn`](../powersim/solvers/active_set_nn/), and
[`xgboost`](../powersim/solvers/xgboost/). They use the same model artifact and
dispatch recovery in [`solvers/khazaei/`](../powersim/solvers/khazaei/).
[`research/khazaei.py`](../powersim/research/khazaei.py) selects and trains a
classifier. [`output_generation/active_set_report.py`](../powersim/output_generation/active_set_report.py)
evaluates saved models on the same held-out cases.

## Train, compare, and plot

```sh
pip install -e '.[khazaei]'
powersim dataset artifacts/khazaei-data --preset smoke
powersim khazaei-train artifacts/khazaei-data artifacts/khazaei-lda --algorithm lda
powersim khazaei-evaluate artifacts/khazaei-data artifacts/khazaei-lda/model.joblib --top-k 15
powersim khazaei-predict artifacts/khazaei-data artifacts/khazaei-lda/model.joblib \
  --split iid_test --sample 0 --top-k 15
```

Use a new output directory for each model. Load `model.joblib` only from a
trusted training run. For `--algorithm xgboost`, install
`pip install -e '.[khazaei,khazaei-xgboost]'`. XGBoost's macOS wheel requires
the OpenMP runtime (`brew install libomp`).

Pass several saved models to get one comparison report. Each model is evaluated
independently on the same split, and the report includes its top-*k* accuracy
and batch ranking time.

```sh
powersim khazaei-train artifacts/khazaei-data artifacts/khazaei-svm --algorithm svm
powersim khazaei-evaluate artifacts/khazaei-data \
  artifacts/khazaei-lda/model.joblib artifacts/khazaei-svm/model.joblib \
  --split iid_test --top-k 15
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
