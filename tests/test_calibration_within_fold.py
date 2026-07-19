"""Prove calibration never sees the test period (plan sections 12, 13, 20),
and exercise the full section 12 calibration menu on synthetic distributions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from src.evaluation.calibration import calibration_summary, reliability_curve
from src.evaluation.scoring import per_meeting_log_loss
from src.evaluation.walk_forward import (
    load_fold_definitions,
    run_walk_forward,
)
from src.features.market_features import MOVE_GRID_BP, PROB_COLUMNS
from src.models.market_calibration import (
    CALIBRATORS,
    DirichletCalibration,
    IsotonicCalibration,
    RidgeLogitCalibration,
    TemperatureScaling,
    make_calibrator,
)
from src.utils.validation import ValidationError

K = len(MOVE_GRID_BP)
HOLD = MOVE_GRID_BP.index(0)
CUT = HOLD - 1


def overconfident_market(n: int, hit_rate: float = 0.7, seed: int = 7):
    """Market says 90/10 hold-vs-cut; the favorite wins only ``hit_rate``."""
    rng = np.random.default_rng(seed)
    market = np.zeros((n, K))
    market[:, HOLD] = 0.9
    market[:, CUT] = 0.1
    outcomes = np.where(rng.uniform(size=n) < hit_rate, HOLD, CUT)
    return market, outcomes


# ---------------------------------------------------------------------------
# THE section 20 guarantee: calibration is fit on train/validation only.
# ---------------------------------------------------------------------------


class RecordingCalibratedPipeline:
    """Temperature-calibrates market columns; records every meeting it fit on."""

    def __init__(self, fold, fit_log: dict) -> None:
        self.fold = fold
        self.fit_log = fit_log
        self.calibrator = TemperatureScaling()
        self.fitted = False

    @staticmethod
    def _market(frame: pd.DataFrame) -> np.ndarray:
        return frame[list(PROB_COLUMNS)].to_numpy()

    def fit(self, train: pd.DataFrame, validation: pd.DataFrame) -> RecordingCalibratedPipeline:
        fit_frame = pd.concat([train, validation])
        self.fit_log[self.fold.index] = set(fit_frame["meeting_id"])
        self.calibrator.fit(self._market(fit_frame), fit_frame["outcome_idx"].to_numpy())
        self.fitted = True
        return self

    def predict_proba(self, test: pd.DataFrame) -> np.ndarray:
        assert self.fitted, "predict before fit - fold discipline broken"
        return self.calibrator.predict_proba(self._market(test))


def calibration_walk_forward_frame() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    rows = []
    for year in range(2008, 2026):
        for month_day in ("03-15", "06-15", "09-15", "12-15"):
            market = np.zeros(K)
            market[HOLD], market[CUT] = 0.9, 0.1
            rows.append(
                {
                    "meeting_id": f"{year}-{month_day}",
                    "outcome_idx": HOLD if rng.uniform() < 0.7 else CUT,
                    **dict(zip(PROB_COLUMNS, market, strict=True)),
                }
            )
    return pd.DataFrame(rows)


def test_calibration_never_sees_the_test_period() -> None:
    frame = calibration_walk_forward_frame()
    folds = load_fold_definitions()
    fit_log: dict = {}
    calibrators: list[TemperatureScaling] = []

    def factory(fold) -> RecordingCalibratedPipeline:
        pipeline = RecordingCalibratedPipeline(fold, fit_log)
        calibrators.append(pipeline.calibrator)
        return pipeline

    results = run_walk_forward(frame, folds, factory)

    for fold, result in zip(folds, results, strict=True):
        test_ids = set(result.test_meeting_ids)
        assert fit_log[fold.index].isdisjoint(test_ids), (
            f"fold {fold.index}: calibration was fit on test meetings"
        )
        fit_years = {pd.Timestamp(m).year for m in fit_log[fold.index]}
        assert max(fit_years) < min(fold.test_years)
    # one freshly fitted calibrator per fold - no reuse across folds
    assert len(calibrators) == len(folds)
    assert all(calibrator.temperature_ is not None for calibrator in calibrators)


# ---------------------------------------------------------------------------
# The section 12 menu itself.
# ---------------------------------------------------------------------------


def test_temperature_and_ridge_improve_or_tie_nll_in_sample() -> None:
    market, outcomes = overconfident_market(200)
    raw_nll = per_meeting_log_loss(market, outcomes).mean()
    for calibrator in (TemperatureScaling(), RidgeLogitCalibration(alpha=1.0)):
        calibrated = calibrator.fit(market, outcomes).predict_proba(market)
        assert np.allclose(calibrated.sum(axis=1), 1.0, atol=1e-9)
        assert per_meeting_log_loss(calibrated, outcomes).mean() <= raw_nll + 1e-9


def test_ridge_anchors_unseen_classes_to_identity() -> None:
    """Outcome classes never realized in training keep near-raw probabilities:
    the ridge penalty pins their parameters to the identity map."""
    market, outcomes = overconfident_market(200)  # only HOLD and CUT ever realized
    calibrator = RidgeLogitCalibration(alpha=10.0).fit(market, outcomes)
    unseen = np.zeros((1, K))
    unseen[0, K - 1] = 0.9  # mass on a never-realized hike bucket
    unseen[0, HOLD] = 0.1
    calibrated = calibrator.predict_proba(unseen)
    assert calibrated[0, K - 1] == pytest.approx(0.9, abs=0.05)
    assert calibrated[0, HOLD] == pytest.approx(0.1, abs=0.05)


def test_isotonic_requires_enough_validation_data() -> None:
    market, outcomes = overconfident_market(10)
    with pytest.raises(ValidationError, match="enough validation data"):
        IsotonicCalibration(min_samples=50).fit(market, outcomes)
    market, outcomes = overconfident_market(200)
    calibrated = IsotonicCalibration(min_samples=50).fit(market, outcomes).predict_proba(market)
    assert np.allclose(calibrated.sum(axis=1), 1.0, atol=1e-9)
    raw_nll = per_meeting_log_loss(market, outcomes).mean()
    assert per_meeting_log_loss(calibrated, outcomes).mean() <= raw_nll + 1e-9


def test_dirichlet_is_appendix_only_and_warns() -> None:
    market, outcomes = overconfident_market(120)
    with pytest.warns(UserWarning, match="appendix-only"):
        calibrator = DirichletCalibration(alpha=1.0).fit(market, outcomes)
    calibrated = calibrator.predict_proba(market)
    assert np.allclose(calibrated.sum(axis=1), 1.0, atol=1e-9)


def test_registry_matches_model_grid_config() -> None:
    grid = yaml.safe_load(open("configs/model_grid.yaml", encoding="utf-8"))
    calibration_config = grid["calibration"]
    assert calibration_config["primary"] in CALIBRATORS
    assert calibration_config["primary_alternative"] in CALIBRATORS
    assert {"isotonic", "dirichlet"} <= set(CALIBRATORS)
    assert isinstance(make_calibrator("temperature"), TemperatureScaling)
    with pytest.raises(ValidationError, match="unknown calibrator"):
        make_calibrator("platt")


# ---------------------------------------------------------------------------
# Reliability curves and ECE (evaluation side).
# ---------------------------------------------------------------------------


def test_reliability_curve_flags_overconfidence() -> None:
    market, outcomes = overconfident_market(400, hit_rate=0.7)
    curve = reliability_curve(market, outcomes)
    top_bin = curve.iloc[-1]
    assert top_bin["confidence"] == pytest.approx(0.9, abs=1e-9)
    assert top_bin["accuracy"] == pytest.approx(0.7, abs=0.05)
    assert top_bin["gap"] < -0.1  # accuracy below confidence = overconfident
    summary = calibration_summary(market, outcomes)
    assert summary["ece"] == pytest.approx(abs(top_bin["gap"]), abs=1e-9)
    assert summary["max_abs_gap"] >= summary["ece"]


def test_reliability_curve_is_flat_for_calibrated_forecasts() -> None:
    rng = np.random.default_rng(3)
    n = 4000
    market = np.zeros((n, K))
    market[:, HOLD], market[:, CUT] = 0.7, 0.3
    outcomes = np.where(rng.uniform(size=n) < 0.7, HOLD, CUT)
    curve = reliability_curve(market, outcomes)
    assert curve["gap"].abs().max() < 0.05
    assert calibration_summary(market, outcomes)["ece"] < 0.05
