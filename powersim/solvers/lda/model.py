"""Pooled-covariance linear discriminant classifier."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LDAModel:
    coefficients: np.ndarray
    intercepts: np.ndarray

    def rank_scores(self, x):
        return x @ self.coefficients + self.intercepts


def fit(x, y, *, seed=2026, epochs=200):
    """Fit empirical priors and a shared covariance with a diagonal floor."""
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    standardized = scaler.fit_transform(x)
    count = y.max() + 1
    means = np.stack([standardized[y == i].mean(axis=0) for i in range(count)])
    residuals = standardized - means[y]
    covariance = residuals.T @ residuals / len(x)
    covariance.flat[::covariance.shape[0]+1] += 1e-9
    coefficients = np.linalg.solve(covariance, means.T)
    priors = np.bincount(y, minlength=count) / len(y)
    intercepts = np.log(priors) - .5 * (means * coefficients.T).sum(axis=1)
    coefficients = coefficients / scaler.scale_[:, None]
    return LDAModel(coefficients, intercepts - scaler.mean_ @ coefficients)
