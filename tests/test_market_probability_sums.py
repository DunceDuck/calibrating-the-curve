"""Every market-implied probability vector sums to 1 within tolerance
(plan sections 8, 20) - plus the section 8.2 inversion, multi-increment moves,
ZLB flooring, estimator fallbacks, and the section 6 no-leakage guarantee.

Entirely OFFLINE on synthetic fixtures: a flat 4.25-4.50 policy regime, a
synthetic meeting calendar, and hand-priced ZQ contracts whose implied
distributions are known analytically.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src.market.fedwatch_replication import (
    binary_move_distribution,
    build_market_probability_table,
    market_probabilities,
    outcome_vector,
    tree_distributions,
)
from src.utils.dates import et_timestamp
from src.utils.validation import ValidationError

MEETING = dt.date(2025, 6, 18)
CALENDAR = [
    dt.date(2025, 6, 18),
    dt.date(2025, 7, 30),
    dt.date(2025, 10, 29),
    dt.date(2025, 12, 10),
]

TOL = 1e-9


def policy_flat(lower: float = 4.25, upper: float = 4.50) -> pd.DataFrame:
    index = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    return pd.DataFrame({"lower": lower, "upper": upper}, index=index, dtype=float)


def make_settlements(contracts: dict[tuple[int, int], list[tuple[str, float]]]) -> pd.DataFrame:
    rows = []
    for (year, month), quotes in contracts.items():
        for date, price in quotes:
            rows.append(
                {
                    "contract_year": year,
                    "contract_month": month,
                    "date": pd.Timestamp(date),
                    "settle": price,
                }
            )
    return pd.DataFrame(rows)


def june_settlements(june_price: float, include_poison: bool = True) -> pd.DataFrame:
    """Prior (meeting-free) May contract reads EFFR_pre = 4.375; June contract
    carries the meeting signal. Optionally includes announcement-day and
    post-announcement 'poison' settlements that must never influence results."""
    june_quotes = [
        ("2025-06-10", june_price + 0.03),
        ("2025-06-11", june_price + 0.025),
        ("2025-06-13", june_price + 0.02),
        ("2025-06-16", june_price + 0.01),
        ("2025-06-17", june_price),
    ]
    if include_poison:
        june_quotes += [("2025-06-18", 96.50), ("2025-06-19", 96.60)]
    return make_settlements(
        {
            (2025, 5): [("2025-05-28", 95.630), ("2025-05-29", 95.628), ("2025-05-30", 95.625)],
            (2025, 6): june_quotes,
        }
    )


def replicate(june_price: float, **kwargs):
    return market_probabilities(
        MEETING,
        "T-1d",
        june_settlements(june_price, include_poison=kwargs.pop("include_poison", True)),
        policy_flat(),
        CALENDAR,
        wedge_version="zero",
        **kwargs,
    )


# ---------------------------------------------------------------------------
# The headline requirement: vectors sum to 1.
# ---------------------------------------------------------------------------


def test_worked_example_sums_to_one_and_matches_hand_calculation() -> None:
    """price 95.695 -> R=4.305 -> E[EFFR_post]=(30*4.305-18*4.375)/12=4.20
    -> expected move -17.5 bp -> P(hold)=0.3, P(-25)=0.7."""
    result = replicate(95.695)
    probabilities = result.probabilities
    assert abs(sum(probabilities.values()) - 1.0) < TOL
    assert probabilities[4.375] == pytest.approx(0.3, abs=1e-9)
    assert probabilities[4.125] == pytest.approx(0.7, abs=1e-9)
    assert result.expected_effr_post == pytest.approx(4.20, abs=1e-9)
    assert result.expected_delta_bp == pytest.approx(-17.5, abs=1e-6)
    assert result.start_rate_estimator == "prior_month_contract"
    assert result.post_rate_estimator == "meeting_month_inversion"


def test_probability_sums_across_random_price_sweep() -> None:
    rng = np.random.default_rng(42)
    for price in rng.uniform(95.40, 96.10, size=60):
        result = replicate(round(float(price), 4))
        values = list(result.probabilities.values())
        assert abs(sum(values) - 1.0) < TOL
        assert all(-TOL <= p <= 1.0 + TOL for p in values)
        implied_mean = sum(level * p for level, p in result.probabilities.items())
        assert implied_mean == pytest.approx(result.expected_post_mid, abs=1e-9)


def test_on_grid_expected_move_collapses_to_certain_outcome() -> None:
    """price 95.725 -> R=4.275 -> E[EFFR_post]=4.125 -> exactly -25 bp."""
    result = replicate(95.725)
    assert result.probabilities[4.125] == pytest.approx(1.0, abs=1e-9)
    assert abs(sum(result.probabilities.values()) - 1.0) < TOL


def test_large_move_uses_multiple_25bp_increments() -> None:
    """price 95.865 -> E[EFFR_post]=3.775 -> expected move -60 bp
    -> represented on the -50/-75 increments (plan section 8.1)."""
    result = replicate(95.865)
    assert result.probabilities[3.875] == pytest.approx(0.6, abs=1e-9)  # -50 bp
    assert result.probabilities[3.625] == pytest.approx(0.4, abs=1e-9)  # -75 bp
    assert abs(sum(result.probabilities.values()) - 1.0) < TOL


def test_label_space_includes_full_grid_with_zero_mass() -> None:
    result = replicate(95.695)
    grid = {round(4.375 + k * 0.25, 6) for k in range(-4, 5)}
    assert grid <= set(result.probabilities)
    zero_levels = [level for level, p in result.probabilities.items() if p == 0.0]
    assert zero_levels, "grid must carry explicit zero-probability outcomes"


# ---------------------------------------------------------------------------
# Section 6: announcement-day settlements can never influence the vector.
# ---------------------------------------------------------------------------


def test_announcement_day_poison_settlement_changes_nothing() -> None:
    with_poison = replicate(95.695, include_poison=True)
    without_poison = replicate(95.695, include_poison=False)
    assert with_poison.probabilities == without_poison.probabilities
    assert with_poison.expected_post_mid == without_poison.expected_post_mid
    used_dates = [date for _, date in with_poison.contracts_used.values()]
    assert MEETING.isoformat() not in used_dates


# ---------------------------------------------------------------------------
# Binary tree across upcoming meetings.
# ---------------------------------------------------------------------------


def test_tree_stages_all_sum_to_one_and_match_hand_convolution() -> None:
    stages = tree_distributions(4.375, [-17.5, -40.0])
    for stage in stages:
        assert abs(sum(stage.values()) - 1.0) < TOL
    final = stages[-1]
    assert final[4.125] == pytest.approx(0.12, abs=1e-9)
    assert final[3.875] == pytest.approx(0.46, abs=1e-9)
    assert final[3.625] == pytest.approx(0.42, abs=1e-9)
    implied_mean = sum(level * p for level, p in final.items())
    assert implied_mean == pytest.approx(4.375 - 0.175 - 0.40, abs=1e-9)


def test_binary_move_distribution_edges() -> None:
    assert binary_move_distribution(0.0) == {0.0: 1.0}
    assert binary_move_distribution(-25.0) == {-25.0: 1.0}
    dist = binary_move_distribution(-60.0)
    assert dist[-50.0] == pytest.approx(0.6) and dist[-75.0] == pytest.approx(0.4)
    with pytest.raises(ValidationError):
        binary_move_distribution(500.0)


# ---------------------------------------------------------------------------
# ZLB flooring keeps vectors on the admissible grid and summing to 1.
# ---------------------------------------------------------------------------


def test_zlb_floor_reassigns_mass_and_still_sums_to_one() -> None:
    meeting = dt.date(2020, 6, 10)
    calendar = [dt.date(2020, 6, 10), dt.date(2020, 7, 29)]
    policy = pd.DataFrame(
        {"lower": 0.25, "upper": 0.50},
        index=pd.date_range("2020-01-01", "2020-12-31", freq="D"),
        dtype=float,
    )
    # E[EFFR_post] = -0.425 -> R = (10*0.375 + 20*(-0.425))/30 -> price 100.1583
    settlements = make_settlements(
        {
            (2020, 5): [("2020-05-29", 99.625)],  # meeting-free May: EFFR_pre = 0.375
            (2020, 6): [("2020-06-09", 100.1583)],
        }
    )
    result = market_probabilities(
        meeting, "T-1d", settlements, policy, calendar, wedge_version="zero"
    )
    assert abs(sum(result.probabilities.values()) - 1.0) < TOL
    assert result.probabilities[0.125] == pytest.approx(1.0, abs=1e-6)
    assert min(result.probabilities) >= 0.125


# ---------------------------------------------------------------------------
# Estimator selection and refuse-to-guess guards.
# ---------------------------------------------------------------------------


def test_late_month_meeting_falls_back_to_next_month_contract() -> None:
    """2025-10-29 has n_post=2 (< 7): the inversion is refused and the
    meeting-free November contract is read directly."""
    meeting = dt.date(2025, 10, 29)
    settlements = make_settlements(
        {
            (2025, 9): [("2025-09-30", 95.625)],
            (2025, 10): [("2025-10-28", 95.700)],  # present but unstable - must not be inverted
            (2025, 11): [("2025-10-28", 95.875)],  # implies E[EFFR_post]=4.125: certain -25
        }
    )
    result = market_probabilities(
        meeting, "T-1d", settlements, policy_flat(), CALENDAR, wedge_version="zero"
    )
    assert result.post_rate_estimator == "next_month_contract"
    assert result.probabilities[4.125] == pytest.approx(1.0, abs=1e-9)
    assert abs(sum(result.probabilities.values()) - 1.0) < TOL


def test_intervening_meeting_is_refused() -> None:
    forecast = et_timestamp(dt.date(2025, 6, 10), dt.time(16, 0))
    with pytest.raises(ValidationError, match="not the next decision"):
        market_probabilities(
            dt.date(2025, 7, 30),
            "T-1d",
            june_settlements(95.695),
            policy_flat(),
            CALENDAR,
            wedge_version="zero",
            forecast_timestamp=forecast,
        )


def test_missing_contracts_refuse_to_guess() -> None:
    only_may = make_settlements({(2025, 5): [("2025-05-30", 95.625)]})
    with pytest.raises(ValidationError, match="refusing to guess"):
        market_probabilities(
            MEETING, "T-1d", only_may, policy_flat(), CALENDAR, wedge_version="zero"
        )


# ---------------------------------------------------------------------------
# The tidy long table keeps the sum-to-one invariant per (meeting, horizon).
# ---------------------------------------------------------------------------


def test_probability_table_sums_per_meeting_horizon() -> None:
    event_table = pd.DataFrame(
        {
            "meeting_id": ["2025-06-18"],
            "scheduled_flag": [True],
            "emergency_flag": [False],
        }
    )
    table = build_market_probability_table(
        event_table,
        june_settlements(95.695),
        policy_flat(),
        wedge_version="zero",
        horizons=("T-7d", "T-1d"),
    )
    sums = table.groupby(["meeting_id", "horizon"])["probability"].sum()
    assert len(sums) == 2
    assert np.allclose(sums.to_numpy(), 1.0, atol=1e-9)


def test_outcome_vector_rejects_broken_distribution() -> None:
    with pytest.raises(ValidationError, match="sums to"):
        outcome_vector({4.375: 0.7, 4.125: 0.7}, anchor_mid=4.375)
