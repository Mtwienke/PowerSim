"""Histogram-based XGBoost active-set classifier."""


def fit(x, y, *, seed=2026, epochs=200):
    from xgboost import XGBClassifier

    return XGBClassifier(tree_method="hist", n_jobs=1, random_state=seed).fit(x, y)
