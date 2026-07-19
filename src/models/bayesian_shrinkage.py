"""Bayesian shrinkage multinomial model (plan section 11.2).

Small-sample-friendly: multinomial logistic regression estimated at the MAP
under independent Gaussian priors ``w ~ N(0, prior_scale^2)`` on every
feature coefficient. The MAP of that posterior is EXACTLY L2-regularized
maximum likelihood with ``C = prior_scale**2`` in sklearn's convention -
stated openly rather than dressed up: this is principled shrinkage toward
"the features change nothing", not a full posterior.

Intercepts are NOT shrunk (sklearn leaves them unpenalized), so with strong
shrinkage the model collapses toward the training base rates - the honest
small-sample prior. Tighter prior_scale = stronger shrinkage.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.models.model_pipeline import N_OUTCOMES, expand_to_grid
from src.utils.validation import require


class ShrinkageMultinomial:
    """MAP multinomial logistic under N(0, prior_scale^2) coefficient priors."""

    def __init__(self, prior_scale: float = 1.0, n_outcomes: int = N_OUTCOMES) -> None:
        require(prior_scale > 0, "prior_scale must be positive")
        self.prior_scale = prior_scale
        self.n_outcomes = n_outcomes
        self.model_: LogisticRegression | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> ShrinkageMultinomial:
        design = np.asarray(X, dtype=float)
        labels = np.asarray(y, dtype=int)
        require(design.ndim == 2 and len(labels) == design.shape[0], "X and y must align")
        require(
            bool((labels >= 0).all() and (labels < self.n_outcomes).all()),
            "labels outside the outcome grid",
        )
        # MAP under N(0, tau^2) priors == sklearn L2 with C = tau^2.
        self.model_ = LogisticRegression(C=self.prior_scale**2, max_iter=5000)
        self.model_.fit(design, labels)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        require(self.model_ is not None, "fit() before predict_proba()")
        seen = self.model_.predict_proba(np.asarray(X, dtype=float))
        return expand_to_grid(seen, self.model_.classes_, self.n_outcomes)
