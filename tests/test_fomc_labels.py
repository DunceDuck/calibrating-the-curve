"""Label invariants for the FOMC event table (plan sections 3, 7.1, 20).

Runs entirely OFFLINE on a small synthetic fixture: a step-function target
series and a handful of 2019 meetings (one hold, two cuts, one synthetic
emergency), plus a Dec-2008-style single-target -> range regime transition.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.build_fomc_event_table import (
    EVENT_TABLE_COLUMNS,
    assemble_event_table,
    validate_event_table,
)
from src.utils.validation import ValidationError


def synthetic_policy() -> pd.DataFrame:
    """Daily target bounds: 2.25-2.50 -> 2.00-2.25 (Aug 1) -> 1.75-2.00 (Sep 19)
    -> 1.50-1.75 (Oct 7)."""
    regimes = {
        "2019-01-01": (2.25, 2.50),
        "2019-08-01": (2.00, 2.25),
        "2019-09-19": (1.75, 2.00),
        "2019-10-07": (1.50, 1.75),
    }
    index = pd.date_range("2019-01-01", "2019-12-31", freq="D")
    frame = pd.DataFrame(index=index, columns=["lower", "upper"], dtype=float)
    for start, (lower, upper) in regimes.items():
        frame.loc[pd.Timestamp(start) :, "lower"] = lower
        frame.loc[pd.Timestamp(start) :, "upper"] = upper
    return frame


def _meeting(announcement: str, start: str, end: str, sep: bool, presser: bool) -> dict:
    return {
        "meeting_start_date": start,
        "meeting_end_date": end,
        "announcement_date": announcement,
        "scheduled_flag": True,
        "sep_flag": sep,
        "press_conference_flag": presser,
        "statement_url": f"https://example.test/monetary{announcement.replace('-', '')}a.htm",
        "implementation_note_url": None,
        "projection_materials_url": None,
        "minutes_release_date": None,
        "source": "synthetic",
    }


SYNTHETIC_MEETINGS = [
    _meeting("2019-06-19", "2019-06-18", "2019-06-19", sep=True, presser=True),
    _meeting("2019-07-31", "2019-07-30", "2019-07-31", sep=False, presser=True),
    _meeting("2019-09-18", "2019-09-17", "2019-09-18", sep=True, presser=True),
]

SYNTHETIC_EMERGENCY = (
    {
        "meeting_start_date": "2019-10-04",
        "meeting_end_date": "2019-10-04",
        "announcement_date": "2019-10-04",
        "announcement_time_et": "08:00",
        "statement_url": "https://example.test/monetary20191004a.htm",
    },
)


@pytest.fixture(scope="module")
def event_table() -> pd.DataFrame:
    frame = assemble_event_table(
        SYNTHETIC_MEETINGS,
        synthetic_policy(),
        start_year=2019,
        end_year=2019,
        emergencies=SYNTHETIC_EMERGENCY,
    )
    return frame


def test_columns_are_exactly_plan_7_1(event_table: pd.DataFrame) -> None:
    assert list(event_table.columns) == EVENT_TABLE_COLUMNS


def test_post_mid_is_midpoint_of_bounds(event_table: pd.DataFrame) -> None:
    expected = (event_table["post_target_lower"] + event_table["post_target_upper"]) / 2
    assert np.allclose(event_table["post_target_mid"], expected)
    pre_expected = (event_table["pre_target_lower"] + event_table["pre_target_upper"]) / 2
    assert np.allclose(event_table["pre_target_mid"], pre_expected)


def test_delta_mid_bp_equals_mid_change(event_table: pd.DataFrame) -> None:
    implied = 100.0 * (event_table["post_target_mid"] - event_table["pre_target_mid"])
    assert np.allclose(event_table["delta_mid_bp"], implied)
    assert event_table["delta_mid_bp"].tolist() == [0.0, -25.0, -25.0, -25.0]


def test_scheduled_and_emergency_mutually_exclusive(event_table: pd.DataFrame) -> None:
    assert bool((event_table["scheduled_flag"] ^ event_table["emergency_flag"]).all())
    emergency_rows = event_table[event_table["emergency_flag"]]
    assert emergency_rows["meeting_id"].tolist() == ["2019-10-04"]
    assert not bool(emergency_rows["scheduled_flag"].any())


def test_emergency_excluded_from_primary_sample(event_table: pd.DataFrame) -> None:
    primary = event_table[event_table["scheduled_flag"]]
    assert len(primary) == 3
    assert "2019-10-04" not in primary["meeting_id"].tolist()


def test_midpoints_move_in_25bp_increments(event_table: pd.DataFrame) -> None:
    deltas = event_table["delta_mid_bp"].to_numpy()
    assert np.allclose(np.round(deltas / 25.0) * 25.0, deltas)


def test_validate_accepts_good_table(event_table: pd.DataFrame) -> None:
    validate_event_table(event_table, synthetic_policy())


def test_validate_rejects_broken_midpoint(event_table: pd.DataFrame) -> None:
    tampered = event_table.copy()
    tampered.loc[0, "post_target_mid"] += 0.05
    with pytest.raises(ValidationError, match="midpoint|delta_mid_bp"):
        validate_event_table(tampered)


def test_validate_rejects_inconsistent_delta(event_table: pd.DataFrame) -> None:
    tampered = event_table.copy()
    tampered.loc[1, "delta_mid_bp"] = -50.0
    with pytest.raises(ValidationError, match="delta_mid_bp"):
        validate_event_table(tampered)


def test_validate_rejects_overlapping_flags(event_table: pd.DataFrame) -> None:
    tampered = event_table.copy()
    tampered.loc[0, "emergency_flag"] = True  # row 0 is scheduled
    with pytest.raises(ValidationError, match="exactly one"):
        validate_event_table(tampered)


def test_validate_rejects_non_25bp_move(event_table: pd.DataFrame) -> None:
    tampered = event_table.copy()
    last = tampered.index[-1]
    for column in ("post_target_lower", "post_target_upper", "post_target_mid"):
        tampered.loc[last, column] += 0.125
    tampered.loc[last, "delta_mid_bp"] += 12.5
    with pytest.raises(ValidationError, match="25 bp multiple"):
        validate_event_table(tampered)


def test_validate_rejects_unmatched_policy_change(event_table: pd.DataFrame) -> None:
    policy = synthetic_policy()
    policy.loc[pd.Timestamp("2019-11-15") :, ["lower", "upper"]] = (1.25, 1.50)
    with pytest.raises(ValidationError, match="no matching meeting"):
        validate_event_table(event_table, policy)


def test_regime_transition_allows_12p5_multiple() -> None:
    """Dec-2008-style single-target -> range transition: -87.5 bp must pass."""
    index = pd.date_range("2008-11-01", "2009-01-31", freq="D")
    policy = pd.DataFrame(index=index, columns=["lower", "upper"], dtype=float)
    policy.loc[:, "lower"] = 1.00
    policy.loc[:, "upper"] = 1.00
    policy.loc[pd.Timestamp("2008-12-16") :, "lower"] = 0.00
    policy.loc[pd.Timestamp("2008-12-16") :, "upper"] = 0.25

    frame = assemble_event_table(
        [_meeting("2008-12-16", "2008-12-15", "2008-12-16", sep=False, presser=False)],
        policy,
        start_year=2008,
        end_year=2008,
        emergencies=(),
    )
    validate_event_table(frame, policy)
    assert frame["delta_mid_bp"].tolist() == [-87.5]
    assert frame["pre_target_lower"].iloc[0] == frame["pre_target_upper"].iloc[0] == 1.00
