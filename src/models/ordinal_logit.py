"""Ordinal (proportional-odds) and regularized multinomial logistic models
(plan section 11.2).

Both are core estimators for :class:`src.models.model_pipeline.FoldPipeline`:
``fit(X, y)`` / ``predict_proba(X)`` over the ordered move-bucket grid.

* :class:`ProportionalOddsOrdinal` exploits the ORDER of target-rate
  outcomes: one coefficient vector beta plus monotone cutpoints c_1 < ... <
  c_{K-1}, with P(y <= k) = sigma(c_k - x beta). Implemented directly (exact
  likelihood, ridge on beta, monotone cutpoints via log-gap parametrization)
  so probabilities cover the FULL grid - buckets unseen in training get the
  small mass the cutpoint geometry implies rather than crashing.
* :class:`RegularizedMultinomialLogit` is the clean interpretable baseline:
  sklearn multinomial logistic with L2 (C), seen-class probabilities embedded
  into the full grid.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from src.models.market_calibration import validate_rows
from src.models.model_pipeline import N_OUTCOMES, expand_to_grid
from src.utils.logging import get_logger
from src.utils.validation import require

#: Tiny ridge on cutpoint gaps - keeps unseen-bucket gaps from collapsing to
#: exactly zero width (numerical stability, not a modeling choice).
GAP_STABILITY = 1e-3

log = get_logger("models.ordinal_logit")


def _check_xy(X: np.ndarray, y: np.ndarray, n_outcomes: int) -> tuple[np.ndarray, np.ndarray]:
    design = np.asarray(X, dtype=float)
    labels = np.asarray(y, dtype=int)
    require(design.ndim == 2, "X must be 2-D")
    require(len(labels) == design.shape[0], "X and y must align")
    require(
        bool((labels >= 0).all() and (labels < n_outcomes).all()),
        "labels outside the outcome grid",
    )
    require(bool(np.isfinite(design).all()), "X contains non-finite values")
    return design, labels


class ProportionalOddsOrdinal:
    """Proportional-odds ordinal logistic with ridge-penalized coefficients."""

    def __init__(self, ridge_lambda: float = 0.1, n_outcomes: int = N_OUTCOMES) -> None:
        require(ridge_lambda >= 0, "ridge_lambda must be non-negative")
        self.ridge_lambda = ridge_lambda
        self.n_outcomes = n_outcomes
        self.beta_: np.ndarray | None = None
        self.cutpoints_: np.ndarray | None = None

    # -- parametrization: c_1 = a; c_{j+1} = c_j + exp(d_j) (monotone) --------
    def _cutpoints(self, theta: np.ndarray) -> np.ndarray:
        anchor, gaps = theta[0], theta[1 : self.n_outcomes - 1]
        return anchor + np.concatenate([[0.0], np.cumsum(np.exp(gaps))])

    def _class_probs(self, eta: np.ndarray, cutpoints: np.ndarray) -> np.ndarray:
        cdf = expit(cutpoints[None, :] - eta[:, None])  # (n, K-1)
        ones = np.ones((len(eta), 1))
        zeros = np.zeros((len(eta), 1))
        return np.diff(np.hstack([zeros, cdf, ones]), axis=1)

    def _initial_theta(self, labels: np.ndarray, n_features: int) -> np.ndarray:
        counts = np.bincount(labels, minlength=self.n_outcomes) + 0.5
        cumulative = np.clip(np.cumsum(counts)[:-1] / counts.sum(), 1e-4, 1 - 1e-4)
        cutpoints = np.log(cumulative / (1 - cumulative))
        gaps = np.log(np.clip(np.diff(cutpoints), GAP_STABILITY, None))
        return np.concatenate([[cutpoints[0]], gaps, np.zeros(n_features)])

    def fit(self, X: np.ndarray, y: np.ndarray) -> ProportionalOddsOrdinal:
        design, labels = _check_xy(X, y, self.n_outcomes)
        n_features = design.shape[1]
        n_cut_params = self.n_outcomes - 1  # anchor + (K-2) log-gaps

        def objective(theta: np.ndarray) -> float:
            cutpoints = self._cutpoints(theta[:n_cut_params])
            beta = theta[n_cut_params:]
            probs = self._class_probs(design @ beta, cutpoints)
            picked = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
            nll = float(-np.log(picked).sum())
            penalty = self.ridge_lambda * float(beta @ beta)
            stability = GAP_STABILITY * float(theta[1:n_cut_params] @ theta[1:n_cut_params])
            return nll + penalty + stability

        initial = self._initial_theta(labels, n_features)
        result = minimize(objective, initial, method="L-BFGS-B")
        require(
            np.isfinite(result.fun) and result.fun <= objective(initial) + 1e-9,
            f"ordinal fit failed to improve on its initialization: {result.message}",
        )
        if not result.success:
            log.warning("ordinal fit stopped early (%s) - using best iterate", result.message)
        self.cutpoints_ = self._cutpoints(result.x[:n_cut_params])
        self.beta_ = result.x[n_cut_params:]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        require(self.beta_ is not None, "fit() before predict_proba()")
        design = np.asarray(X, dtype=float)
        probs = self._class_probs(design @ self.beta_, self.cutpoints_)
        probs = np.clip(probs, 1e-12, None)
        return validate_rows(probs / probs.sum(axis=1, keepdims=True))


class RegularizedMultinomialLogit:
    """Clean interpretable baseline: L2 multinomial logistic (plan section 11.2)."""

    def __init__(self, C: float = 1.0, n_outcomes: int = N_OUTCOMES) -> None:
        require(C > 0, "C must be positive")
        self.C = C
        self.n_outcomes = n_outcomes
        self.model_: LogisticRegression | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> RegularizedMultinomialLogit:
        design, labels = _check_xy(X, y, self.n_outcomes)
        self.model_ = LogisticRegression(C=self.C, max_iter=5000)
        self.model_.fit(design, labels)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        require(self.model_ is not None, "fit() before predict_proba()")
        seen = self.model_.predict_proba(np.asarray(X, dtype=float))
        return expand_to_grid(seen, self.model_.classes_, self.n_outcomes)
