"""The section 11.2 preferred structure: start from the market, learn a small
disciplined adjustment.

    logit(p_model) = alpha + beta * logit(p_market) + gamma * X

Multiclass concretization over the ordered move-bucket grid:

    score_k = alpha_k + beta * log(p_market,k) + (Gamma x)_k
    p_model = softmax(score)

with a SCALAR beta shared across outcomes, per-outcome intercepts alpha, and
a (K x p) feature-loading matrix Gamma for the macro/SEP/communication
features x. At ``alpha = 0, beta = 1, Gamma = 0`` the model reproduces
``p_market`` EXACTLY (softmax of log-probabilities is the identity) - the
market is literally the model's starting point, and the offline tests pin
that identity.

Discipline comes from the penalties (all fit by MAP / penalized MLE):

    alpha_penalty * ||alpha||^2  +  beta_penalty * (beta - 1)^2
    +  gamma_penalty * ||Gamma||_F^2

which shrink toward "trust the market, adjust nothing" - exactly the plan's
"small, disciplined adjustment". Estimator protocol is market-aware:
``fit(X, y, market)`` / ``predict_proba(X, market)`` for
:class:`src.models.model_pipeline.FoldPipeline`.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from src.models.market_calibration import validate_rows
from src.models.model_pipeline import N_OUTCOMES
from src.utils.logging import get_logger
from src.utils.validation import require

PROBABILITY_FLOOR = 1e-10

log = get_logger("models.market_logit_adjustment")


class MarketLogitAdjustment:
    """logit(p_model) = alpha + beta * logit(p_market) + gamma * X (section 11.2)."""

    def __init__(
        self,
        alpha_penalty: float = 1.0,
        beta_penalty: float = 1.0,
        gamma_penalty: float = 1.0,
        n_outcomes: int = N_OUTCOMES,
    ) -> None:
        for name, value in (
            ("alpha_penalty", alpha_penalty),
            ("beta_penalty", beta_penalty),
            ("gamma_penalty", gamma_penalty),
        ):
            require(value >= 0, f"{name} must be non-negative")
        self.alpha_penalty = alpha_penalty
        self.beta_penalty = beta_penalty
        self.gamma_penalty = gamma_penalty
        self.n_outcomes = n_outcomes
        self.alpha_: np.ndarray | None = None
        self.beta_: float | None = None
        self.gamma_: np.ndarray | None = None

    @staticmethod
    def scores(
        market: np.ndarray, features: np.ndarray, alpha: np.ndarray, beta: float, gamma: np.ndarray
    ) -> np.ndarray:
        log_market = np.log(np.clip(market, PROBABILITY_FLOOR, 1.0))
        return alpha[None, :] + beta * log_market + features @ gamma.T

    @classmethod
    def probabilities(
        cls,
        market: np.ndarray,
        features: np.ndarray,
        alpha: np.ndarray,
        beta: float,
        gamma: np.ndarray,
    ) -> np.ndarray:
        """softmax(alpha + beta*log p_market + Gamma x). With alpha=0, beta=1,
        Gamma=0 this returns ``market`` exactly (up to renormalization of the
        floor) - the identity the section 11.2 structure is built on."""
        return softmax(cls.scores(market, features, alpha, beta, gamma), axis=1)

    def _unpack(self, theta: np.ndarray, n_features: int):
        alpha = theta[: self.n_outcomes]
        beta = float(theta[self.n_outcomes])
        gamma = theta[self.n_outcomes + 1 :].reshape(self.n_outcomes, n_features)
        return alpha, beta, gamma

    def fit(self, X: np.ndarray, y: np.ndarray, market: np.ndarray) -> MarketLogitAdjustment:
        features = np.asarray(X, dtype=float)
        labels = np.asarray(y, dtype=int)
        market = validate_rows(market)
        require(features.ndim == 2 and len(labels) == features.shape[0], "X and y must align")
        require(market.shape == (len(labels), self.n_outcomes), "market matrix shape mismatch")
        require(
            bool((labels >= 0).all() and (labels < self.n_outcomes).all()),
            "labels outside the outcome grid",
        )
        n_features = features.shape[1]
        rows = np.arange(len(labels))

        def objective(theta: np.ndarray) -> float:
            alpha, beta, gamma = self._unpack(theta, n_features)
            scores = self.scores(market, features, alpha, beta, gamma)
            nll = float(-(scores[rows, labels] - logsumexp(scores, axis=1)).sum())
            penalty = (
                self.alpha_penalty * float(alpha @ alpha)
                + self.beta_penalty * (beta - 1.0) ** 2
                + self.gamma_penalty * float((gamma**2).sum())
            )
            return nll + penalty

        # start AT the market: alpha=0, beta=1, Gamma=0
        initial = np.concatenate(
            [np.zeros(self.n_outcomes), [1.0], np.zeros(self.n_outcomes * n_features)]
        )
        result = minimize(objective, initial, method="L-BFGS-B")
        require(
            np.isfinite(result.fun) and result.fun <= objective(initial) + 1e-9,
            f"market-logit fit failed to improve on the market start: {result.message}",
        )
        if not result.success:
            log.warning("market-logit fit stopped early (%s) - using best iterate", result.message)
        self.alpha_, self.beta_, self.gamma_ = self._unpack(result.x, n_features)
        return self

    def predict_proba(self, X: np.ndarray, market: np.ndarray) -> np.ndarray:
        require(self.beta_ is not None, "fit() before predict_proba()")
        features = np.asarray(X, dtype=float)
        return validate_rows(
            self.probabilities(
                validate_rows(market), features, self.alpha_, self.beta_, self.gamma_
            )
        )
