"""Offline synthetic tests for the SEP feature block (plan section 10.3 - latest
SEP before the forecast timestamp only) and the section 9 risk-premium-adjusted
market benchmark (adjusted vectors must remain valid distributions).
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src.evaluation.scoring import per_meeting_log_loss
from src.features.market_features import MOVE_GRID_BP
from src.features.sep_features import (
    build_sep_features,
    usable_sep_releases,
    year_end_market_rate,
)
from src.market.risk_premium_adjustment import (
    RiskPremiumAdjustedMarket,
    move_vector_from_delta,
)
from src.utils.dates import ET, et_timestamp
from src.utils.validation import ValidationError

K = len(MOVE_GRID_BP)
HOLD = MOVE_GRID_BP.index(0)

MARCH_SEP = pd.Timestamp("2025-03-19")
JUNE_SEP = pd.Timestamp("2025-06-18")


def sep_fixture() -> pd.DataFrame:
    rows = [
        # March 2025 SEP
        (MARCH_SEP, "2025", 4.125, 3.875, 4.375),
        (MARCH_SEP, "2026", 3.625, 3.375, 3.875),
        (MARCH_SEP, "longer_run", 3.000, 2.750, 3.250),
        # June 2025 SEP: current-year median cut by 25 bp, wider dispersion
        (JUNE_SEP, "2025", 3.875, 3.625, 4.125),
        (JUNE_SEP, "2026", 3.375, 3.125, 3.750),
        (JUNE_SEP, "longer_run", 3.000, 2.750, 3.250),
    ]
    return pd.DataFrame(
        rows, columns=["release_date", "target_year", "median_rate", "p25_rate", "p75_rate"]
    )


def forecast_row(meeting: str, timestamp: dt.datetime) -> pd.DataFrame:
    return pd.DataFrame({"meeting_id": [meeting], "forecast_timestamp_et": [timestamp]})


def build_single(
    meeting: str, timestamp: dt.datetime, settlements: pd.DataFrame | None = None, **kwargs
):
    features, report = build_sep_features(
        forecast_row(meeting, timestamp),
        sep_fixture(),
        sep_meeting_ids={"2025-06-18", "2025-09-17"},
        settlements=settlements,
        **kwargs,
    )
    return features.iloc[0], report


# ---------------------------------------------------------------------------
# Latest SEP BEFORE the forecast timestamp - the section 10.3 hard rule.
# ---------------------------------------------------------------------------


def test_only_the_latest_usable_sep_is_seen() -> None:
    # T-1d before the June meeting: the June SEP does not exist yet.
    row, _ = build_single("2025-06-18", et_timestamp(dt.date(2025, 6, 17), dt.time(16, 0)))
    assert row["sep_current_year_median"] == pytest.approx(4.125)  # March SEP
    # After the June SEP becomes usable, it takes over.
    row, _ = build_single("2025-07-30", et_timestamp(dt.date(2025, 6, 30), dt.time(16, 0)))
    assert row["sep_current_year_median"] == pytest.approx(3.875)  # June SEP


def test_release_day_sep_is_not_usable_without_exact_timestamp() -> None:
    """Date-only release -> next business day (section 6): at 16:00 on SEP day
    the MARCH SEP still rules."""
    release_day_close = et_timestamp(dt.date(2025, 6, 18), dt.time(16, 0))
    row, _ = build_single("2025-07-30", release_day_close)
    assert row["sep_current_year_median"] == pytest.approx(4.125)
    releases = usable_sep_releases(sep_fixture(), release_day_close)
    assert JUNE_SEP not in releases


def test_exact_release_timestamp_makes_sep_usable_same_day() -> None:
    """Post-2011 SEPs are released 14:00 ET with the statement - with the exact
    timestamp recorded, the 16:00 forecast the same day may use it."""
    sep = sep_fixture()
    sep["release_timestamp_et"] = None
    sep.loc[sep["release_date"] == JUNE_SEP, "release_timestamp_et"] = dt.datetime(
        2025, 6, 18, 14, 0, tzinfo=ET
    )
    features, _ = build_sep_features(
        forecast_row("2025-07-30", et_timestamp(dt.date(2025, 6, 18), dt.time(16, 0))),
        sep,
        sep_meeting_ids=set(),
    )
    assert features.iloc[0]["sep_current_year_median"] == pytest.approx(3.875)


def test_no_usable_sep_raises_in_strict_mode_and_reports_otherwise() -> None:
    early = et_timestamp(dt.date(2025, 1, 15), dt.time(16, 0))
    with pytest.raises(ValidationError, match="no usable SEP"):
        build_single("2025-01-29", early, strict=True)
    row, report = build_single("2025-01-29", early, strict=False)
    assert np.isnan(row["sep_current_year_median"])
    assert any("unavailable point-in-time" in reason for reason in report.values())
    assert row["sep_meeting_flag"] == 0.0  # flag still known from the calendar


# ---------------------------------------------------------------------------
# The section 10.3 feature values themselves.
# ---------------------------------------------------------------------------


def test_medians_resolve_by_literal_year_and_dispersion_is_iqr() -> None:
    row, _ = build_single("2025-07-30", et_timestamp(dt.date(2025, 6, 30), dt.time(16, 0)))
    assert row["sep_current_year_median"] == pytest.approx(3.875)  # 2025 row
    assert row["sep_next_year_median"] == pytest.approx(3.375)  # 2026 row
    assert row["sep_longer_run_median"] == pytest.approx(3.000)
    assert row["sep_dispersion_iqr"] == pytest.approx(4.125 - 3.625)
    assert row["sep_meeting_flag"] == 0.0  # July meeting has no SEP


def test_shift_since_prior_compares_same_target_year() -> None:
    row, _ = build_single("2025-07-30", et_timestamp(dt.date(2025, 6, 30), dt.time(16, 0)))
    assert row["sep_shift_since_prior"] == pytest.approx(3.875 - 4.125)  # June vs March, 2025 dots
    # Only one usable SEP -> no prior -> explicit NaN, never a guess.
    early_row, report = build_single(
        "2025-06-18", et_timestamp(dt.date(2025, 5, 19), dt.time(16, 0))
    )
    assert np.isnan(early_row["sep_shift_since_prior"])
    assert "sep_shift_since_prior" in report


def test_sep_meeting_flag_uses_the_calendar() -> None:
    row, _ = build_single("2025-06-18", et_timestamp(dt.date(2025, 6, 17), dt.time(16, 0)))
    assert row["sep_meeting_flag"] == 1.0


# ---------------------------------------------------------------------------
# The SEP-vs-market residual (Fed path minus market path).
# ---------------------------------------------------------------------------


def january_settlements(price: float, poison: bool = True) -> pd.DataFrame:
    rows = [
        {
            "contract_year": 2026,
            "contract_month": 1,
            "date": pd.Timestamp("2025-06-27"),
            "settle": price,
        }
    ]
    if poison:  # announcement-day settlement that must never be readable
        rows.append(
            {
                "contract_year": 2026,
                "contract_month": 1,
                "date": pd.Timestamp("2025-07-30"),
                "settle": 99.0,
            }
        )
    return pd.DataFrame(rows)


def test_sep_market_gap_reads_january_contract_through_the_chokepoint() -> None:
    timestamp = et_timestamp(dt.date(2025, 6, 30), dt.time(16, 0))
    row, _ = build_single("2025-07-30", timestamp, settlements=january_settlements(96.25))
    # Fed 2025 median 3.875 minus market year-end (100 - 96.25) = +0.125:
    assert row["sep_market_gap_current_year"] == pytest.approx(3.875 - 3.75)
    with_poison, _ = build_single("2025-07-30", timestamp, settlements=january_settlements(96.25))
    without_poison, _ = build_single(
        "2025-07-30", timestamp, settlements=january_settlements(96.25, poison=False)
    )
    assert with_poison["sep_market_gap_current_year"] == pytest.approx(
        without_poison["sep_market_gap_current_year"]
    )


def test_year_end_market_rate_prefers_january_and_reports_estimator() -> None:
    timestamp = et_timestamp(dt.date(2025, 6, 30), dt.time(16, 0))
    rate, label = year_end_market_rate(
        january_settlements(96.25), 2025, dt.date(2025, 7, 30), timestamp
    )
    assert rate == pytest.approx(3.75)
    assert label == "january_next_year_contract"
    december_only = january_settlements(96.25).assign(contract_year=2025, contract_month=12)
    rate, label = year_end_market_rate(december_only, 2025, dt.date(2025, 7, 30), timestamp)
    assert label == "december_contract"


def test_gap_is_explicit_nan_without_settlements() -> None:
    row, report = build_single("2025-07-30", et_timestamp(dt.date(2025, 6, 30), dt.time(16, 0)))
    assert np.isnan(row["sep_market_gap_current_year"])
    assert "no settlement data" in report["sep_market_gap_current_year"]


# ---------------------------------------------------------------------------
# Risk-premium-adjusted market benchmark (section 9).
# ---------------------------------------------------------------------------


def premium_frame(n: int = 200, seed: int = 9) -> pd.DataFrame:
    """Market expected move = true expected move + planted premium 20*z."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    true_expected = -12.5  # true process: half cuts, half holds
    outcomes = np.where(rng.uniform(size=n) < 0.5, HOLD - 1, HOLD)
    years = 2008 + (np.arange(n) % 18)
    return pd.DataFrame(
        {
            "meeting_id": [f"{year}-06-15" for year in years],
            "outcome_idx": outcomes,
            "market_expected_delta_bp": true_expected + 20.0 * z,
            "current_mid": 4.375,
            "z_cycle": z,
        }
    )


def split(frame: pd.DataFrame):
    n = len(frame)
    return (
        frame.iloc[: int(0.6 * n)],
        frame.iloc[int(0.6 * n) : int(0.8 * n)],
        frame.iloc[int(0.8 * n) :],
    )


def test_adjusted_vectors_remain_valid_distributions() -> None:
    train, validation, test = split(premium_frame())
    benchmark = RiskPremiumAdjustedMarket(["z_cycle"]).fit(train, validation)
    vectors = benchmark.predict_proba(test)
    assert vectors.shape == (len(test), K)
    assert np.allclose(vectors.sum(axis=1), 1.0, atol=1e-9)
    assert (vectors >= 0).all()


def test_premium_model_recovers_the_planted_premium() -> None:
    train, validation, test = split(premium_frame())
    benchmark = RiskPremiumAdjustedMarket(["z_cycle"]).fit(train, validation)
    # realized - market = -20*z + noise: the fitted coefficient must be
    # strongly negative (standardized z has unit scale).
    assert benchmark.premium_model_.coef_[0] < -10.0
    raw_vectors = np.vstack(
        [
            move_vector_from_delta(delta, 4.375)
            for delta in test["market_expected_delta_bp"].to_numpy()
        ]
    )
    y_test = test["outcome_idx"].to_numpy(dtype=int)
    adjusted_loss = per_meeting_log_loss(benchmark.predict_proba(test), y_test).mean()
    raw_loss = per_meeting_log_loss(raw_vectors, y_test).mean()
    assert adjusted_loss < raw_loss  # de-premiumed benchmark beats the raw read


def test_zlb_floor_and_edge_clipping_keep_vectors_valid() -> None:
    near_zlb = move_vector_from_delta(-80.0, current_mid=0.375)
    assert near_zlb.sum() == pytest.approx(1.0)
    assert near_zlb[: MOVE_GRID_BP.index(-25)].sum() == pytest.approx(0.0)  # floored at -25
    huge = move_vector_from_delta(-300.0, current_mid=4.375)
    assert huge.sum() == pytest.approx(1.0)
    assert huge[0] == pytest.approx(1.0)  # clipped into the -100 edge bucket


def test_predictor_count_is_capped() -> None:
    with pytest.raises(ValidationError, match="not a second thesis"):
        RiskPremiumAdjustedMarket([f"z{i}" for i in range(6)])


def test_sep_rows_normalizes_alfred_vintages() -> None:
    """The ALFRED SEP fetcher's pure normalizer: vintage date -> release,
    observation year -> literal target year, longer-run series -> its label,
    quartiles honestly NaN, exact timestamps only where a meeting matches."""
    from src.data.fetch_alfred import sep_rows

    median = pd.DataFrame(
        {
            "vintage_date": ["2024-06-12", "2024-06-12", "2024-09-18"],
            "obs_date": ["2024-12-31", "2025-12-31", "2024-12-31"],
            "value": [5.125, 4.125, 4.375],
        }
    )
    longer_run = pd.DataFrame(
        {
            "vintage_date": ["2024-06-12"],
            "obs_date": ["2039-12-31"],
            "value": [2.75],
        }
    )
    frame = sep_rows(
        {"FEDTARMD": median, "FEDTARMDLR": longer_run},
        {"2024-06-12": "2024-06-12 14:00:00-04:00"},
    )
    assert len(frame) == 4
    june = frame[frame["release_date"] == "2024-06-12"].set_index("target_year")
    assert june.loc["2024", "median_rate"] == 5.125
    assert june.loc["longer_run", "median_rate"] == 2.75
    assert june["release_timestamp_et"].notna().all()
    september = frame[frame["release_date"] == "2024-09-18"]
    assert september["release_timestamp_et"].isna().all()  # no match -> conservative rule
    assert frame["p25_rate"].isna().all() and frame["p75_rate"].isna().all()
