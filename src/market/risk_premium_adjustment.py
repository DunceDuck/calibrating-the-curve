"""Risk-premium-adjusted market benchmark - the THIRD benchmark layer (plan section 9).

Motivation (rationale, not data): Piazzesi & Swanson ("Futures prices as
risk-adjusted forecasts of monetary policy", JME 2008) document that federal
funds futures embed time-varying risk premia that comove with the business
cycle, so futures-implied rates are BIASED forecasts of policy precisely when
cyclical conditions are one-sided. The standard correction is to regress
realized futures forecast errors on LAGGED cycle predictors and remove the
predictable component. That is what this benchmark does:

1. on TRAINING meetings, regress the realized futures error
   ``realized_move_bp - market_expected_delta_bp`` on lagged, point-in-time
   macro/curve predictors (ridge, tiny predictor set);
2. shift the market's expected move by the FITTED predictable component
   (the estimated risk premium);
3. convert the adjusted expected move back into a probability vector with
   the SAME binary 25 bp machinery as the FedWatch replication (two-point
   bracket, ZLB floor, edge-clipped move grid) - so the output is always a
   valid distribution over the shared label space.

Interpretation gate (section 9, section 24 criterion 4): if a model's
apparent edge over the RAW market survives against the calibrated market but
dies against THIS benchmark, the "alpha" was harvestable risk premium, not
information. It is a robustness benchmark and interpretation layer only -
deliberately small (ridge over <= 5 predictors, 3-point alpha grid), never a
second thesis.

Pipeline protocol: plugs into src.evaluation.walk_forward (fit on train +
validation, alpha chosen on validation log loss, test seen once).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.evaluation.scoring import per_meeting_log_loss
from src.features.market_features import MOVE_GRID_BP
from src.market.fedwatch_replication import ZLB_FLOOR_MID, binary_move_distribution
from src.models.market_calibration import validate_rows
from src.models.model_pipeline import _Preprocessor
from src.utils.logging import get_logger
from src.utils.validation import require, require_columns

K = len(MOVE_GRID_BP)
#: Keep the premium model small (plan section 9: not a second thesis).
MAX_PREDICTORS = 5
DEFAULT_ALPHAS = (0.1, 1.0, 10.0)
#: binary_move_distribution's own sanity bound, minus one bracket step.
MAX_ABS_MOVE_BP = 375.0

log = get_logger("market.risk_premium_adjustment")


def move_vector_from_delta(expected_delta_bp: float, current_mid: float) -> np.ndarray:
    """Expected move (bp) -> probability vector on the move-bucket grid.

    Same mechanics as the replication: two-point bracket on 25 bp multiples,
    floored at the ZLB midpoint (mass below the floor moves to it), buckets
    outside +/-100 bp clipped into the edge buckets. Always sums to 1.
    """
    move_floor = (ZLB_FLOOR_MID - current_mid) * 100.0
    clipped = float(np.clip(expected_delta_bp, max(move_floor, -MAX_ABS_MOVE_BP), MAX_ABS_MOVE_BP))
    vector = np.zeros(K)
    for move, probability in binary_move_distribution(clipped).items():
        floored = max(move, move_floor)
        bucket = int(np.clip(np.round(floored / 25.0) * 25, MOVE_GRID_BP[0], MOVE_GRID_BP[-1]))
        vector[MOVE_GRID_BP.index(bucket)] += probability
    return vector


class RiskPremiumAdjustedMarket:
    """Section 9 benchmark: de-premium the futures-implied expected move."""

    REQUIRED = ("market_expected_delta_bp", "current_mid")

    def __init__(
        self,
        predictor_columns: list[str],
        alphas: tuple[float, ...] = DEFAULT_ALPHAS,
        label_column: str = "outcome_idx",
    ) -> None:
        require(
            1 <= len(predictor_columns) <= MAX_PREDICTORS,
            f"risk-premium benchmark takes 1..{MAX_PREDICTORS} lagged predictors "
            "(plan section 9: robustness benchmark, not a second thesis)",
        )
        require(bool(alphas), "empty ridge alpha grid")
        self.predictor_columns = list(predictor_columns)
        self.alphas = alphas
        self.label_column = label_column
        self.preprocessor_: _Preprocessor | None = None
        self.premium_model_: Ridge | None = None
        self.alpha_: float | None = None

    def _check(self, frame: pd.DataFrame) -> None:
        require_columns(
            frame,
            list(self.REQUIRED) + self.predictor_columns + [self.label_column],
            "risk-premium frame",
        )

    def _realized_move_bp(self, frame: pd.DataFrame) -> np.ndarray:
        outcomes = frame[self.label_column].to_numpy(dtype=int)
        require(
            bool((outcomes >= 0).all() and (outcomes < K).all()),
            "outcome indices outside the move grid",
        )
        return np.array(MOVE_GRID_BP, dtype=float)[outcomes]

    def _vectors(self, frame: pd.DataFrame, premium_hat: np.ndarray) -> np.ndarray:
        adjusted = frame["market_expected_delta_bp"].to_numpy(dtype=float) + premium_hat
        vectors = np.vstack(
            [
                move_vector_from_delta(delta, mid)
                for delta, mid in zip(
                    adjusted, frame["current_mid"].to_numpy(dtype=float), strict=True
                )
            ]
        )
        return validate_rows(vectors)

    def fit(self, train: pd.DataFrame, validation: pd.DataFrame) -> RiskPremiumAdjustedMarket:
        self._check(train)
        self._check(validation)
        self.preprocessor_ = _Preprocessor.fit(train[self.predictor_columns])
        design_train = self.preprocessor_.transform(train[self.predictor_columns])
        design_val = self.preprocessor_.transform(validation[self.predictor_columns])
        target = self._realized_move_bp(train) - train["market_expected_delta_bp"].to_numpy(
            dtype=float
        )
        y_val = validation[self.label_column].to_numpy(dtype=int)

        best_loss, best_model, best_alpha = np.inf, None, None
        for alpha in self.alphas:
            model = Ridge(alpha=alpha).fit(design_train, target)
            val_vectors = self._vectors(validation, model.predict(design_val))
            loss = float(per_meeting_log_loss(val_vectors, y_val).mean())
            if loss < best_loss:
                best_loss, best_model, best_alpha = loss, model, alpha
        self.premium_model_, self.alpha_ = best_model, best_alpha
        log.info(
            "risk-premium benchmark: ridge alpha %s (validation log loss %.4f)",
            best_alpha,
            best_loss,
        )
        return self

    def predict_proba(self, test: pd.DataFrame) -> np.ndarray:
        require(self.premium_model_ is not None, "fit() before predict_proba()")
        self._check(test)
        design = self.preprocessor_.transform(test[self.predictor_columns])
        return self._vectors(test, self.premium_model_.predict(design))
