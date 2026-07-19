"""Constrained gradient-boosting challenger (plan section 11.3) - NOT the star.

LightGBM multiclass with the section 11.3 constraint table enforced as HARD
CAPS at construction time (violations raise before any tree is grown):

    shallow trees            max_depth <= 3
    high min samples/leaf    min_child_samples >= 20
    few estimators           n_estimators <= 100
    small feature set        <= 15 features at fit time
    hyperparameters          chosen inside folds (FoldPipeline + model_grid)
    always compared against  the calibrated market-only baseline (section 16)

LightGBM is an OPTIONAL dependency (``pip install -e ".[gbm]"``) imported
lazily; without it, fit fails loudly with the install hint. No transformer
fine-tuning anywhere (plan section 23).
"""

from __future__ import annotations

import numpy as np

from src.models.model_pipeline import N_OUTCOMES, expand_to_grid
from src.utils.validation import ValidationError, require

#: Section 11.3 hard caps.
MAX_DEPTH_CAP = 3
MIN_CHILD_SAMPLES_FLOOR = 20
N_ESTIMATORS_CAP = 100
MAX_GBM_FEATURES = 15


class ConstrainedGBM:
    """LightGBM challenger locked inside the section 11.3 constraint box."""

    def __init__(
        self,
        max_depth: int = 3,
        min_child_samples: int = 20,
        n_estimators: int = 100,
        learning_rate: float = 0.05,
        n_outcomes: int = N_OUTCOMES,
    ) -> None:
        require(
            1 <= max_depth <= MAX_DEPTH_CAP,
            f"max_depth={max_depth} violates the shallow-tree cap (<= {MAX_DEPTH_CAP}, "
            "plan section 11.3: avoid regime memorization)",
        )
        require(
            min_child_samples >= MIN_CHILD_SAMPLES_FLOOR,
            f"min_child_samples={min_child_samples} below the floor "
            f"(>= {MIN_CHILD_SAMPLES_FLOOR}: avoid fitting individual meetings)",
        )
        require(
            1 <= n_estimators <= N_ESTIMATORS_CAP,
            f"n_estimators={n_estimators} violates the few-estimators cap "
            f"(<= {N_ESTIMATORS_CAP}: control variance)",
        )
        require(0 < learning_rate <= 0.3, "learning_rate must be in (0, 0.3]")
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.n_outcomes = n_outcomes
        self.model_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> ConstrainedGBM:
        design = np.asarray(X, dtype=float)
        labels = np.asarray(y, dtype=int)
        require(design.ndim == 2 and len(labels) == design.shape[0], "X and y must align")
        require(
            design.shape[1] <= MAX_GBM_FEATURES,
            f"{design.shape[1]} features exceed the GBM small-feature-set cap "
            f"(<= {MAX_GBM_FEATURES}, plan section 11.3: avoid spurious signal)",
        )
        try:
            from lightgbm import LGBMClassifier
        except ImportError as error:
            raise ValidationError(
                "lightgbm is not installed - the constrained GBM challenger is optional: "
                'pip install -e ".[gbm]"'
            ) from error
        self.model_ = LGBMClassifier(
            max_depth=self.max_depth,
            min_child_samples=self.min_child_samples,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=2**self.max_depth,
            verbose=-1,
        )
        self.model_.fit(design, labels)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        require(self.model_ is not None, "fit() before predict_proba()")
        seen = self.model_.predict_proba(np.asarray(X, dtype=float))
        return expand_to_grid(seen, self.model_.classes_, self.n_outcomes)
