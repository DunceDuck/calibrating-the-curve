"""Shared fold-pipeline machinery for the section 11.2-11.3 model stack.

Wraps a core estimator (``fit(X, y[, market])`` / ``predict_proba(X[, market])``)
into the walk-forward Pipeline protocol (plan section 13), with the fold
discipline built in:

* preprocessing (explicit median imputation + standardization) is fit on
  TRAIN only - imputation is an estimation-side choice, applied openly and
  logged, never silent data fabrication;
* hyperparameters come from ``configs/model_grid.yaml`` and are selected by
  VALIDATION log loss (small grids - plan section 11.3);
* the section 12 calibrator (temperature by default) is fit on VALIDATION
  predictions of the selected model;
* the runner shows the pipeline test rows only at ``predict_proba``.

Every prediction is a calibrated probability vector on the shared move-bucket
grid (``src.features.market_features.MOVE_GRID_BP``). No transformer is
fine-tuned anywhere in this stack (plan section 23).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluation.scoring import per_meeting_log_loss
from src.features.market_features import MOVE_GRID_BP, PROB_COLUMNS
from src.models.market_calibration import make_calibrator, validate_rows
from src.utils.logging import get_logger
from src.utils.validation import require, require_columns, require_file_exists

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_GRID_PATH = REPO_ROOT / "configs" / "model_grid.yaml"

N_OUTCOMES = len(MOVE_GRID_BP)
#: Plan section 10: the feature set stays deliberately small.
MAX_FEATURES = 40
#: Smoothing when embedding seen-class probabilities into the full grid.
GRID_SMOOTHING = 1e-6

log = get_logger("models.model_pipeline")


def expand_to_grid(
    probabilities: np.ndarray, classes: np.ndarray, n_outcomes: int = N_OUTCOMES
) -> np.ndarray:
    """Seen-class probabilities -> full ordered grid, lightly smoothed.

    Estimators trained on a fold may never have seen some outcome buckets;
    their columns get zero mass plus ``GRID_SMOOTHING`` (renormalized) so log
    loss stays finite without pretending the model learned anything there.
    """
    matrix = np.asarray(probabilities, dtype=float)
    class_index = np.asarray(classes, dtype=int)
    require(
        bool((class_index >= 0).all() and (class_index < n_outcomes).all()),
        "estimator classes outside the outcome grid",
    )
    full = np.zeros((matrix.shape[0], n_outcomes))
    full[:, class_index] = matrix
    full = (full + GRID_SMOOTHING) / (1.0 + n_outcomes * GRID_SMOOTHING)
    return validate_rows(full)


def load_model_grid(name: str, config_path: Path = MODEL_GRID_PATH) -> list[dict]:
    """Hyperparameter grid for one model from configs/model_grid.yaml.

    Every value list is expanded into the cartesian product - grids are meant
    to stay SMALL (plan section 11.3: hyperparameters chosen inside folds).
    """
    config = yaml.safe_load(require_file_exists(config_path).read_text(encoding="utf-8"))
    models = config.get("models") or {}
    require(name in models, f"{config_path.name}: no grid for model {name!r}")
    entry = {
        key: value if isinstance(value, list) else [value]
        for key, value in (models[name] or {}).items()
    }
    keys = sorted(entry)
    combos = [
        dict(zip(keys, values, strict=True))
        for values in itertools.product(*(entry[k] for k in keys))
    ]
    require(len(combos) <= 32, f"{name}: grid of {len(combos)} combinations is not 'small'")
    return combos


@dataclass
class _Preprocessor:
    """Median imputation + standardization, fit on the training fold only."""

    medians: pd.Series
    means: pd.Series
    scales: pd.Series

    @classmethod
    def fit(cls, features: pd.DataFrame) -> _Preprocessor:
        require(
            bool(features.notna().any().all()),
            f"feature columns entirely NaN in training fold: "
            f"{features.columns[features.isna().all()].tolist()}",
        )
        medians = features.median()
        filled = features.fillna(medians)
        scales = filled.std(ddof=0).replace(0.0, 1.0)
        return cls(medians=medians, means=filled.mean(), scales=scales)

    def transform(self, features: pd.DataFrame) -> np.ndarray:
        missing = int(features.isna().sum().sum())
        if missing:
            log.info("imputing %d missing feature values with training medians", missing)
        filled = features.fillna(self.medians)
        return ((filled - self.means) / self.scales).to_numpy(dtype=float)


class FoldPipeline:
    """One model + grid + calibrator, packaged for the walk-forward runner."""

    def __init__(
        self,
        name: str,
        estimator_factory: Callable[..., object],
        grid: list[dict],
        feature_columns: list[str],
        market_aware: bool = False,
        label_column: str = "outcome_idx",
        calibrator_name: str = "temperature",
    ) -> None:
        require(bool(grid), f"{name}: empty hyperparameter grid")
        require(
            len(feature_columns) <= MAX_FEATURES,
            f"{name}: {len(feature_columns)} features - keep the set deliberately small "
            f"(<= {MAX_FEATURES}, plan section 10)",
        )
        self.name = name
        self.estimator_factory = estimator_factory
        self.grid = grid
        self.feature_columns = list(feature_columns)
        self.market_aware = market_aware
        self.label_column = label_column
        self.calibrator_name = calibrator_name
        self.preprocessor_: _Preprocessor | None = None
        self.estimator_ = None
        self.best_params_: dict | None = None
        self.calibrator_ = None

    def _design(self, frame: pd.DataFrame) -> np.ndarray:
        require_columns(frame, self.feature_columns + [self.label_column], self.name)
        return self.preprocessor_.transform(frame[self.feature_columns])

    def _market(self, frame: pd.DataFrame) -> np.ndarray:
        require_columns(frame, list(PROB_COLUMNS), f"{self.name} (market columns)")
        return validate_rows(frame[list(PROB_COLUMNS)].to_numpy(dtype=float))

    def _estimator_probs(self, estimator, design: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
        if self.market_aware:
            probabilities = estimator.predict_proba(design, self._market(frame))
        else:
            probabilities = estimator.predict_proba(design)
        matrix = validate_rows(probabilities)
        require(
            matrix.shape[1] == N_OUTCOMES,
            f"{self.name}: estimator returned {matrix.shape[1]} outcome columns, "
            f"expected {N_OUTCOMES}",
        )
        return matrix

    def fit(self, train: pd.DataFrame, validation: pd.DataFrame) -> FoldPipeline:
        require_columns(train, self.feature_columns + [self.label_column], self.name)
        self.preprocessor_ = _Preprocessor.fit(train[self.feature_columns])
        design_train = self._design(train)
        design_val = self._design(validation)
        y_train = train[self.label_column].to_numpy(dtype=int)
        y_val = validation[self.label_column].to_numpy(dtype=int)

        best_loss, best_estimator, best_params, best_val_probs = np.inf, None, None, None
        for params in self.grid:
            estimator = self.estimator_factory(**params)
            if self.market_aware:
                estimator.fit(design_train, y_train, self._market(train))
            else:
                estimator.fit(design_train, y_train)
            val_probs = self._estimator_probs(estimator, design_val, validation)
            loss = float(per_meeting_log_loss(val_probs, y_val).mean())
            if loss < best_loss:
                best_loss, best_estimator, best_params, best_val_probs = (
                    loss,
                    estimator,
                    params,
                    val_probs,
                )
        self.estimator_, self.best_params_ = best_estimator, best_params
        self.calibrator_ = make_calibrator(self.calibrator_name).fit(best_val_probs, y_val)
        log.info("%s: selected %s (validation log loss %.4f)", self.name, best_params, best_loss)
        return self

    def predict_proba(self, test: pd.DataFrame) -> np.ndarray:
        require(self.estimator_ is not None, f"{self.name}: fit() before predict_proba()")
        raw = self._estimator_probs(self.estimator_, self._design(test), test)
        return validate_rows(self.calibrator_.predict_proba(raw))


def make_model_pipeline(
    name: str,
    feature_columns: list[str],
    config_path: Path = MODEL_GRID_PATH,
    calibrator_name: str = "temperature",
) -> FoldPipeline:
    """Registry factory: model name (as in configs/model_grid.yaml) -> pipeline."""
    from src.models.bayesian_shrinkage import ShrinkageMultinomial
    from src.models.constrained_gbm import ConstrainedGBM
    from src.models.market_logit_adjustment import MarketLogitAdjustment
    from src.models.ordinal_logit import ProportionalOddsOrdinal, RegularizedMultinomialLogit

    registry: dict[str, tuple[Callable[..., object], bool]] = {
        "multinomial_logit": (RegularizedMultinomialLogit, False),
        "ordinal_logit": (ProportionalOddsOrdinal, False),
        "bayesian_shrinkage": (ShrinkageMultinomial, False),
        "market_logit_adjustment": (MarketLogitAdjustment, True),
        "constrained_gbm": (ConstrainedGBM, False),
    }
    require(name in registry, f"unknown model {name!r}; choose from {sorted(registry)}")
    factory, market_aware = registry[name]
    return FoldPipeline(
        name=name,
        estimator_factory=factory,
        grid=load_model_grid(name, config_path),
        feature_columns=feature_columns,
        market_aware=market_aware,
        calibrator_name=calibrator_name,
    )
