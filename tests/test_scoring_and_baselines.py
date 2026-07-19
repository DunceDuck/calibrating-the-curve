"""Offline tests for the section 14 scoring rules and section 11.1 baseline
tiers, on synthetic distributions with hand-computed answers.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.evaluation.scoring import (
    brier_score,
    delta_log_loss,
    expected_calibration_error,
    nats_to_bits,
    per_meeting_log_loss,
    ranked_probability_score,
    scoring_summary,
    summarize_delta_log_loss,
)
from src.features.market_features import MOVE_GRID_BP
from src.models.baselines import (
    HistoricalFrequencyBaseline,
    RawMarketBaseline,
    RegimeFrequencyBaseline,
    TemperatureCalibratedMarket,
    bucket_index,
    previous_move_regime,
)
from src.utils.validation import ValidationError

K = len(MOVE_GRID_BP)
HOLD = MOVE_GRID_BP.index(0)


def one_hot(indices: list[int]) -> np.ndarray:
    matrix = np.zeros((len(indices), K))
    matrix[np.arange(len(indices)), indices] = 1.0
    return matrix


def rows_with(prob_on_outcome: float, indices: list[int]) -> np.ndarray:
    """Each row: ``prob_on_outcome`` on the realized bucket, remainder on hold
    (or on the -25 bucket when the outcome IS hold)."""
    matrix = np.zeros((len(indices), K))
    for row, idx in enumerate(indices):
        matrix[row, idx] = prob_on_outcome
        other = HOLD if idx != HOLD else HOLD - 1
        matrix[row, other] += 1.0 - prob_on_outcome
    return matrix


# ---------------------------------------------------------------------------
# Scoring rules (section 14).
# ---------------------------------------------------------------------------


def test_perfect_forecast_scores_zero_everywhere() -> None:
    outcomes = [0, 3, HOLD, K - 1]
    perfect = one_hot(outcomes)
    assert per_meeting_log_loss(perfect, outcomes).tolist() == [0.0, 0.0, 0.0, 0.0]
    assert brier_score(perfect, outcomes) == 0.0
    assert ranked_probability_score(perfect, outcomes) == 0.0
    assert expected_calibration_error(perfect, outcomes) == pytest.approx(0.0)


def test_uniform_forecast_log_loss_is_log_k() -> None:
    uniform = np.full((3, K), 1.0 / K)
    ll = per_meeting_log_loss(uniform, [0, 4, 8])
    assert np.allclose(ll, math.log(K))


def test_half_probability_is_one_bit() -> None:
    probs = rows_with(0.5, [2])
    ll = per_meeting_log_loss(probs, [2])
    assert ll[0] == pytest.approx(math.log(2.0), abs=1e-12)
    assert nats_to_bits(ll[0]) == pytest.approx(1.0, abs=1e-12)


def test_delta_log_loss_and_units() -> None:
    outcomes = [1, 1]
    model = one_hot(outcomes)  # LL = 0
    benchmark = rows_with(0.5, outcomes)  # LL = ln 2
    delta = delta_log_loss(model, benchmark, outcomes)
    assert np.allclose(delta, -math.log(2.0))
    summary = summarize_delta_log_loss(delta)
    assert summary["mean_nats"] == pytest.approx(-math.log(2.0))
    assert summary["mean_bits"] == pytest.approx(-1.0)  # negative = beats benchmark


def test_brier_hand_calculation() -> None:
    probs = rows_with(0.7, [0])  # 0.7 on outcome 0, 0.3 on hold
    assert brier_score(probs, [0]) == pytest.approx(0.3**2 + 0.3**2, abs=1e-12)


def test_rps_rewards_near_misses_over_far_misses() -> None:
    outcome = [0]
    near = one_hot([1])  # one bucket away from the realized outcome
    far = one_hot([3])  # three buckets away
    assert ranked_probability_score(near, outcome) == pytest.approx(1.0)
    assert ranked_probability_score(far, outcome) == pytest.approx(3.0)
    assert ranked_probability_score(near, outcome) < ranked_probability_score(far, outcome)


def test_ece_measures_overconfidence() -> None:
    # Confidence 0.8 on every meeting but only half are right: |0.5 - 0.8| = 0.3.
    probs = rows_with(0.8, [0, 0])
    outcomes = [0, HOLD]  # second meeting realized where the 0.2 mass sits
    assert expected_calibration_error(probs, outcomes) == pytest.approx(0.3, abs=1e-9)


def test_zero_probability_outcome_is_floored_not_infinite() -> None:
    probs = one_hot([0])  # zero mass on the realized bucket below
    ll = per_meeting_log_loss(probs, [5])
    assert np.isfinite(ll[0])
    assert ll[0] == pytest.approx(-math.log(1e-10))


def test_broken_probability_matrix_is_rejected() -> None:
    bad = np.full((2, K), 0.2)  # rows sum to 1.8
    with pytest.raises(ValidationError, match="sum to 1"):
        per_meeting_log_loss(bad, [0, 1])
    with pytest.raises(ValidationError, match="outcome indices"):
        per_meeting_log_loss(one_hot([0]), [K])


def test_scoring_summary_produces_core_table_row() -> None:
    outcomes = [HOLD, HOLD - 1]
    model = rows_with(0.9, outcomes)
    raw = rows_with(0.6, outcomes)
    calibrated = rows_with(0.7, outcomes)
    row = scoring_summary(model, outcomes, raw_market=raw, calibrated_market=calibrated)
    assert row["log_loss"] == pytest.approx(-math.log(0.9))
    assert row["delta_ll_vs_raw_nats"] == pytest.approx(math.log(0.6) - math.log(0.9))
    assert row["delta_ll_vs_calibrated_bits"] == pytest.approx(
        nats_to_bits(math.log(0.7) - math.log(0.9))
    )
    assert set(row) >= {"brier", "rps", "ece"}


# ---------------------------------------------------------------------------
# Baseline tiers (section 11.1).
# ---------------------------------------------------------------------------


def test_tier0_historical_frequency_with_smoothing() -> None:
    baseline = HistoricalFrequencyBaseline(smoothing=0.5).fit([-25.0, -25.0, 0.0])
    probs = baseline.predict_proba(2)
    assert probs.shape == (2, K)
    assert np.allclose(probs.sum(axis=1), 1.0)
    total = K * 0.5 + 3
    assert probs[0, bucket_index(-25.0)] == pytest.approx(2.5 / total)
    assert probs[0, HOLD] == pytest.approx(1.5 / total)
    assert (probs > 0).all()  # smoothing keeps log loss finite everywhere


def test_tier1_regime_frequency_conditions_and_falls_back() -> None:
    moves = [-25.0, -50.0, 0.0, 25.0]
    regimes = ["easing", "easing", "hold", "hold"]
    baseline = RegimeFrequencyBaseline(smoothing=0.5).fit(moves, regimes)
    easing, hold = baseline.predict_proba(["easing", "hold"])
    assert easing[bucket_index(-25.0)] > hold[bucket_index(-25.0)]
    assert hold[HOLD] > easing[HOLD]
    unseen = baseline.predict_proba(["tightening"])[0]
    assert np.allclose(unseen, baseline.pooled.distribution_)  # logged fallback


def test_previous_move_regime_is_point_in_time() -> None:
    deltas = pd.Series(
        [0.0, -25.0, 0.0, 25.0, 25.0],
        index=pd.to_datetime(
            ["2019-01-30", "2019-07-31", "2019-10-30", "2022-03-16", "2022-05-04"]
        ),
    )
    regimes = previous_move_regime(deltas)
    assert regimes.tolist() == ["hold", "hold", "easing", "hold", "tightening"]


def test_tier2_raw_market_is_validated_passthrough() -> None:
    market = rows_with(0.7, [HOLD, HOLD])
    out = RawMarketBaseline().predict_proba(market)
    assert np.array_equal(out, market)
    with pytest.raises(ValidationError):
        RawMarketBaseline().predict_proba(np.full((1, K), 0.2))


def test_tier3_temperature_flattens_an_overconfident_market() -> None:
    # Market says 90/10 but the favorite wins only 70% of the time.
    market = np.tile(rows_with(0.9, [0]), (100, 1))
    outcomes = [0] * 70 + [HOLD] * 30
    model = TemperatureCalibratedMarket().fit(market, outcomes)
    assert model.temperature_ > 1.0  # flattening
    calibrated = model.predict_proba(market)
    assert np.allclose(calibrated.sum(axis=1), 1.0)
    raw_ll = per_meeting_log_loss(market, outcomes).mean()
    calibrated_ll = per_meeting_log_loss(calibrated, outcomes).mean()
    assert calibrated_ll < raw_ll  # in-sample NLL can only improve


def test_tier3_sharpens_an_underconfident_market() -> None:
    market = np.tile(rows_with(0.6, [0]), (100, 1))
    outcomes = [0] * 95 + [HOLD] * 5
    model = TemperatureCalibratedMarket().fit(market, outcomes)
    assert model.temperature_ < 1.0  # sharpening
    calibrated = model.predict_proba(market)
    assert calibrated[0, 0] > market[0, 0]


def test_tier3_keeps_identity_when_market_is_calibrated() -> None:
    market = np.tile(rows_with(0.7, [0]), (100, 1))
    outcomes = [0] * 70 + [HOLD] * 30
    model = TemperatureCalibratedMarket().fit(market, outcomes)
    raw_ll = per_meeting_log_loss(market, outcomes).mean()
    calibrated_ll = per_meeting_log_loss(model.predict_proba(market), outcomes).mean()
    assert calibrated_ll <= raw_ll + 1e-9
    assert model.temperature_ == pytest.approx(1.0, abs=0.1)
