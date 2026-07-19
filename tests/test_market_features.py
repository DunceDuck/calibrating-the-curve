"""Offline tests for the section 10.1 market feature block: bucketing, moments,
entropy, tail-move masses, vector-shift features, and the next-meeting path
passthrough (synthetic replication tables; plus one end-to-end path check
through the replication engine on hand-priced contracts).
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest

from src.features.market_features import (
    MOVE_GRID_BP,
    bucket_move_bp,
    build_market_features,
    entropy_nats,
    total_variation,
    wide_probabilities,
)
from src.market.fedwatch_replication import market_probabilities
from src.utils.dates import et_timestamp


def table_rows(
    meeting: str,
    horizon: str,
    timestamp: dt.datetime,
    probs: dict[float, float],
    current_mid: float = 4.375,
    next_delta: float | None = None,
) -> list[dict]:
    expected_mid = sum(mid * p for mid, p in probs.items())
    return [
        {
            "meeting_id": meeting,
            "horizon": horizon,
            "forecast_timestamp_et": timestamp,
            "outcome_mid": mid,
            "probability": p,
            "current_mid": current_mid,
            "expected_post_mid": expected_mid,
            "expected_delta_bp": (expected_mid - current_mid) * 100.0,
            "next_meeting_expected_delta_bp": next_delta,
        }
        for mid, p in probs.items()
    ]


def synthetic_table() -> pd.DataFrame:
    meeting = "2025-06-18"
    rows = (
        table_rows(
            meeting,
            "T-30d",
            et_timestamp(dt.date(2025, 5, 19), dt.time(16, 0)),
            {4.375: 0.8, 4.125: 0.2},
            next_delta=-10.0,
        )
        + table_rows(
            meeting,
            "T-14d",
            et_timestamp(dt.date(2025, 6, 4), dt.time(16, 0)),
            {4.375: 0.6, 4.125: 0.4},
            next_delta=-12.0,
        )
        + table_rows(
            meeting,
            "T-7d",
            et_timestamp(dt.date(2025, 6, 11), dt.time(16, 0)),
            {4.375: 0.4, 4.125: 0.6},
            next_delta=-15.0,
        )
        + table_rows(
            meeting,
            "T-1d",
            et_timestamp(dt.date(2025, 6, 17), dt.time(16, 0)),
            {4.375: 0.3, 4.125: 0.7},
            next_delta=-7.5,
        )
    )
    return pd.DataFrame(rows)


def features_by_horizon() -> pd.DataFrame:
    return build_market_features(synthetic_table()).set_index("horizon")


def test_probability_columns_are_move_bucketed_and_sum_to_one() -> None:
    features = features_by_horizon()
    t1d = features.loc["T-1d"]
    assert t1d["market_prob_hold"] == pytest.approx(0.3)
    assert t1d["market_prob_down_25"] == pytest.approx(0.7)
    assert t1d["market_prob_down_100"] == 0.0  # explicit zero-mass label
    prob_columns = [c for c in features.columns if c.startswith("market_prob_")]
    assert len(prob_columns) == len(MOVE_GRID_BP)
    assert np.allclose(features[prob_columns].sum(axis=1), 1.0)


def test_expected_mid_delta_entropy_max_prob_and_tail_masses() -> None:
    t1d = features_by_horizon().loc["T-1d"]
    assert t1d["market_expected_mid"] == pytest.approx(4.2, abs=1e-9)
    assert t1d["market_expected_delta_bp"] == pytest.approx(-17.5, abs=1e-9)
    assert t1d["market_entropy"] == pytest.approx(
        -(0.3 * math.log(0.3) + 0.7 * math.log(0.7)), abs=1e-9
    )
    assert t1d["market_max_prob"] == pytest.approx(0.7)
    assert t1d["prob_25bp_or_larger_move"] == pytest.approx(0.7)
    assert t1d["prob_50bp_or_larger_move"] == pytest.approx(0.0)


def test_prob_mass_shift_windows() -> None:
    features = features_by_horizon()
    # T-7d vs T-14d: 7 days apart -> TV = 0.5*(|0.4-0.6| + |0.6-0.4|) = 0.2
    assert features.loc["T-7d", "prob_mass_shift_1w"] == pytest.approx(0.2, abs=1e-9)
    # T-1d vs T-7d: 6 days apart -> TV = 0.1
    assert features.loc["T-1d", "prob_mass_shift_1w"] == pytest.approx(0.1, abs=1e-9)
    # T-14d's only earlier horizon is T-30d, 16 days back: outside [5, 10] -> NaN
    assert np.isnan(features.loc["T-14d", "prob_mass_shift_1w"])
    # T-1d vs T-30d: 29 days apart -> the 1m shift = 0.5
    assert features.loc["T-1d", "prob_mass_shift_1m"] == pytest.approx(0.5, abs=1e-9)
    assert np.isnan(features.loc["T-30d", "prob_mass_shift_1m"])


def test_next_meeting_expected_delta_passthrough_and_absence() -> None:
    features = features_by_horizon()
    assert features.loc["T-1d", "next_meeting_expected_delta"] == pytest.approx(-7.5)
    legacy = synthetic_table().drop(columns=["next_meeting_expected_delta_bp"])
    legacy_features = build_market_features(legacy).set_index("horizon")
    assert legacy_features["next_meeting_expected_delta"].isna().all()


def test_off_grid_zlb_outcome_is_bucketed_not_dropped() -> None:
    rows = table_rows(
        "2008-12-16",
        "T-1d",
        et_timestamp(dt.date(2008, 12, 15), dt.time(16, 0)),
        {0.125: 0.9, 1.0: 0.1},
        current_mid=1.0,
    )
    vectors = wide_probabilities(pd.DataFrame(rows))
    assert vectors.iloc[0].sum() == pytest.approx(1.0)
    assert vectors.iloc[0][-100] == pytest.approx(0.9)  # -87.5 clipped into -100
    assert bucket_move_bp(0.125, 1.0) == -100


def test_entropy_and_tv_helpers() -> None:
    assert entropy_nats(np.array([1.0, 0.0])) == 0.0
    uniform = np.full(4, 0.25)
    assert entropy_nats(uniform) == pytest.approx(math.log(4))
    assert total_variation(np.array([0.6, 0.4]), np.array([0.4, 0.6])) == pytest.approx(0.2)


def test_replication_end_to_end_next_meeting_path() -> None:
    """Hand-priced contracts through the replication: the August contract
    (meeting-free month after the July meeting) gives the next-meeting read."""
    calendar = [dt.date(2025, 6, 18), dt.date(2025, 7, 30), dt.date(2025, 10, 29)]
    policy = pd.DataFrame(
        {"lower": 4.25, "upper": 4.50},
        index=pd.date_range("2025-01-01", "2025-12-31", freq="D"),
        dtype=float,
    )
    settlements = pd.DataFrame(
        [
            {
                "contract_year": 2025,
                "contract_month": 5,
                "date": pd.Timestamp("2025-05-30"),
                "settle": 95.625,
            },
            {
                "contract_year": 2025,
                "contract_month": 6,
                "date": pd.Timestamp("2025-06-17"),
                "settle": 95.695,
            },  # E[EFFR post June] = 4.20
            {
                "contract_year": 2025,
                "contract_month": 8,
                "date": pd.Timestamp("2025-06-17"),
                "settle": 95.875,
            },  # meeting-free August: E[EFFR post July] = 4.125
        ]
    )
    result = market_probabilities(
        dt.date(2025, 6, 18), "T-1d", settlements, policy, calendar, wedge_version="zero"
    )
    assert result.next_meeting_expected_delta_bp == pytest.approx(4.125 * 100 - 420.0, abs=1e-6)
    assert result.next_meeting_expected_delta_bp == pytest.approx(-7.5, abs=1e-6)
