"""HEADLINE no-leakage suite (plan sections 6, 7.3, 20): no macro value enters
the feature matrix before it was available.

Story fixture, entirely offline. A synthetic CPI-like series ``SYNCPI`` is
released three times around the 2025-06-18 FOMC meeting:

======================  =========================================================
vintage (release date)  contents
======================  =========================================================
2025-05-13 (Tue)        Mar=309.0, Apr=310.0          (April first print)
2025-06-11 (Wed)        Mar=309.0, Apr=310.5, May=312.0   (April REVISED, May new)
2025-07-15 (Tue)        ... + Jun=313.0, May revised to 311.8
======================  =========================================================

Under the section 6 conservative rule a date-only release becomes usable at
midnight ET of the NEXT business day, so the 2025-06-11 vintage is usable
from 2025-06-12 00:00 ET - NOT at the 4 p.m. forecast on its own release day.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from src.features.asof_join import (
    asof_join,
    latest_value_asof,
    snapshot_asof,
    usable_from_timestamp,
    vintage_asof,
)
from src.utils.dates import ET, et_timestamp, forecast_timestamp_et
from src.utils.validation import ValidationError

MEETING = dt.date(2025, 6, 18)

VINTAGE_1 = dt.date(2025, 5, 13)  # April first print
VINTAGE_2 = dt.date(2025, 6, 11)  # May first print + April revision
VINTAGE_3 = dt.date(2025, 7, 15)  # June first print + May revision

APRIL, MAY, JUNE = dt.date(2025, 4, 1), dt.date(2025, 5, 1), dt.date(2025, 6, 1)
MARCH = dt.date(2025, 3, 1)


def syncpi_panel() -> pd.DataFrame:
    rows = [
        ("SYNCPI", VINTAGE_1, MARCH, 309.0),
        ("SYNCPI", VINTAGE_1, APRIL, 310.0),
        ("SYNCPI", VINTAGE_2, MARCH, 309.0),
        ("SYNCPI", VINTAGE_2, APRIL, 310.5),
        ("SYNCPI", VINTAGE_2, MAY, 312.0),
        ("SYNCPI", VINTAGE_3, MARCH, 309.0),
        ("SYNCPI", VINTAGE_3, APRIL, 310.5),
        ("SYNCPI", VINTAGE_3, MAY, 311.8),
        ("SYNCPI", VINTAGE_3, JUNE, 313.0),
    ]
    return pd.DataFrame(rows, columns=["series_id", "vintage_date", "obs_date", "value"])


# ---------------------------------------------------------------------------
# The horizon walk: which vintage is visible at each plan-section-5 horizon.
# ---------------------------------------------------------------------------


def test_t30d_and_t14d_see_only_the_april_first_print() -> None:
    panel = syncpi_panel()
    for horizon in ("T-30d", "T-14d"):
        forecast = forecast_timestamp_et(MEETING, horizon)
        assert vintage_asof(panel, "SYNCPI", forecast) == VINTAGE_1
        value, obs_date, vintage = latest_value_asof(panel, "SYNCPI", forecast)
        assert (value, obs_date, vintage) == (310.0, APRIL, VINTAGE_1)


def test_release_day_forecast_cannot_see_same_day_vintage() -> None:
    """THE boundary case: T-7d falls at 16:00 ET on the 2025-06-11 release day.

    Date-only releases are usable only from the next business day (section 6),
    so the June vintage - published that very morning in reality, but with an
    unknown timestamp - must NOT be visible yet."""
    forecast = forecast_timestamp_et(MEETING, "T-7d")
    assert forecast.date() == VINTAGE_2  # the release day itself
    panel = syncpi_panel()
    assert vintage_asof(panel, "SYNCPI", forecast) == VINTAGE_1
    snapshot = snapshot_asof(panel, "SYNCPI", forecast)
    assert pd.Timestamp(MAY) not in snapshot.index  # May CPI not yet known
    assert snapshot[pd.Timestamp(APRIL)] == 310.0  # April still first print


def test_next_midnight_after_release_makes_the_vintage_usable() -> None:
    panel = syncpi_panel()
    just_before = et_timestamp(dt.date(2025, 6, 12), dt.time(0, 0)) - dt.timedelta(seconds=1)
    assert vintage_asof(panel, "SYNCPI", just_before) == VINTAGE_1
    at_midnight = et_timestamp(dt.date(2025, 6, 12), dt.time(0, 0))
    assert vintage_asof(panel, "SYNCPI", at_midnight) == VINTAGE_2


def test_t1d_sees_new_may_value_and_april_revision() -> None:
    forecast = forecast_timestamp_et(MEETING, "T-1d")  # 2025-06-17 16:00 ET
    snapshot = snapshot_asof(syncpi_panel(), "SYNCPI", forecast)
    assert snapshot[pd.Timestamp(MAY)] == 312.0
    assert snapshot[pd.Timestamp(APRIL)] == 310.5


def test_friday_release_waits_for_monday() -> None:
    """Weekend handling: a Friday release is usable Monday 00:00 ET, not Saturday."""
    panel = pd.DataFrame(
        [
            ("SYNCLAIMS", dt.date(2025, 6, 13), dt.date(2025, 6, 7), 220.0),  # Friday release
        ],
        columns=["series_id", "vintage_date", "obs_date", "value"],
    )
    saturday_noon = et_timestamp(dt.date(2025, 6, 14), dt.time(12, 0))
    with pytest.raises(ValidationError, match="no usable vintage"):
        vintage_asof(panel, "SYNCLAIMS", saturday_noon)
    monday_midnight = et_timestamp(dt.date(2025, 6, 16), dt.time(0, 0))
    assert vintage_asof(panel, "SYNCLAIMS", monday_midnight) == dt.date(2025, 6, 13)


def test_exact_release_timestamp_overrides_conservative_rule() -> None:
    """With a known 08:30 ET release timestamp, the vintage IS usable at 16:00
    the same day - the conservative rule applies only to date-only releases."""
    panel = syncpi_panel()
    panel["release_timestamp_et"] = None
    exact = dt.datetime(2025, 6, 11, 8, 30, tzinfo=ET)
    panel.loc[panel["vintage_date"] == VINTAGE_2, "release_timestamp_et"] = exact
    forecast = forecast_timestamp_et(MEETING, "T-7d")  # 2025-06-11 16:00 ET
    assert vintage_asof(panel, "SYNCPI", forecast) == VINTAGE_2
    assert snapshot_asof(panel, "SYNCPI", forecast)[pd.Timestamp(MAY)] == 312.0


# ---------------------------------------------------------------------------
# Exhaustive scan: soundness (never early) and completeness (never stale).
# ---------------------------------------------------------------------------


def _reference_vintage(timestamp: dt.datetime) -> dt.date | None:
    """Brute-force reference: latest vintage whose next-business-day midnight
    availability is <= timestamp."""
    best = None
    for vintage in (VINTAGE_1, VINTAGE_2, VINTAGE_3):
        if usable_from_timestamp(vintage) <= timestamp:
            best = vintage
    return best


def test_exhaustive_timestamp_scan_matches_reference() -> None:
    panel = syncpi_panel()
    start = dt.datetime(2025, 5, 10, 0, 0, tzinfo=ET)
    for hours in range(0, 24 * 75, 6):  # every 6 hours over ~2.5 months
        timestamp = start + dt.timedelta(hours=hours)
        expected = _reference_vintage(timestamp)
        if expected is None:
            with pytest.raises(ValidationError):
                vintage_asof(panel, "SYNCPI", timestamp)
            continue
        chosen = vintage_asof(panel, "SYNCPI", timestamp)
        assert chosen == expected
        assert usable_from_timestamp(chosen) <= timestamp  # soundness: never early
        snapshot = snapshot_asof(panel, "SYNCPI", timestamp)
        vintage_rows = panel[panel["vintage_date"] == chosen]
        assert set(snapshot.index) == set(pd.to_datetime(vintage_rows["obs_date"]))
        assert list(snapshot.to_numpy()) == list(
            vintage_rows.sort_values("obs_date")["value"]
        )  # values are exactly the chosen vintage's - nothing from later ones


# ---------------------------------------------------------------------------
# The joined feature frame: audit columns and fail-loud behavior.
# ---------------------------------------------------------------------------


def test_asof_join_adds_values_and_audit_columns() -> None:
    forecasts = pd.DataFrame(
        {
            "meeting_id": [MEETING.isoformat()] * 4,
            "horizon": ["T-30d", "T-14d", "T-7d", "T-1d"],
            "forecast_timestamp_et": [
                forecast_timestamp_et(MEETING, h) for h in ("T-30d", "T-14d", "T-7d", "T-1d")
            ],
        }
    )
    joined = asof_join(forecasts, syncpi_panel(), ["SYNCPI"])
    assert joined["SYNCPI"].tolist() == [310.0, 310.0, 310.0, 312.0]
    assert joined["SYNCPI_vintage"].tolist() == [VINTAGE_1, VINTAGE_1, VINTAGE_1, VINTAGE_2]
    assert joined["SYNCPI_obs_date"].tolist() == [APRIL, APRIL, APRIL, MAY]
    vintages = joined["SYNCPI_vintage"].tolist()
    assert vintages == sorted(vintages)  # information only ever grows with t


def test_no_usable_vintage_fails_loudly_instead_of_backfilling() -> None:
    early = et_timestamp(dt.date(2025, 5, 1), dt.time(16, 0))
    with pytest.raises(ValidationError, match="refusing to fall back"):
        latest_value_asof(syncpi_panel(), "SYNCPI", early)


def test_naive_timestamp_rejected() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        vintage_asof(syncpi_panel(), "SYNCPI", dt.datetime(2025, 6, 17, 16, 0))


def test_unknown_series_and_nan_values_fail_loudly() -> None:
    panel = syncpi_panel()
    with pytest.raises(ValidationError, match="no rows for series"):
        vintage_asof(panel, "NOPE", forecast_timestamp_et(MEETING, "T-1d"))
    panel.loc[0, "value"] = float("nan")
    with pytest.raises(ValidationError, match="NaN"):
        vintage_asof(panel, "SYNCPI", forecast_timestamp_et(MEETING, "T-1d"))
