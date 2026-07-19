"""Prove VINTAGE values are used, never revised ones (plan sections 7.3, 20).

Offline synthetic fixture modeled on GDP's release cycle: quarterly ``SYNGDP``
growth for 2025-Q1 is published three times, each estimate revising the last -
    advance (2025-04-30): 1.6
    second  (2025-05-29): 1.3
    third   (2025-06-26): 1.1
A leak-free pipeline must report 1.6 / 1.3 / 1.1 depending on WHEN you ask,
and must never show a revised number before its own release became usable.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from src.features.asof_join import (
    latest_value_asof,
    snapshot_asof,
    usable_from_timestamp,
    vintage_asof,
)
from src.utils.dates import ET, et_timestamp
from src.utils.validation import ValidationError

Q1 = dt.date(2025, 1, 1)
ADVANCE = (dt.date(2025, 4, 30), 1.6)
SECOND = (dt.date(2025, 5, 29), 1.3)
THIRD = (dt.date(2025, 6, 26), 1.1)  # the "final revised" value


def syngdp_panel(estimates=(ADVANCE, SECOND, THIRD)) -> pd.DataFrame:
    rows = [("SYNGDP", vintage, Q1, value) for vintage, value in estimates]
    return pd.DataFrame(rows, columns=["series_id", "vintage_date", "obs_date", "value"])


def q1_value_at(timestamp: dt.datetime, panel: pd.DataFrame | None = None) -> float:
    value, obs_date, _ = latest_value_asof(
        panel if panel is not None else syngdp_panel(), "SYNGDP", timestamp
    )
    assert obs_date == Q1
    return value


def test_each_estimate_visible_only_in_its_own_window() -> None:
    assert q1_value_at(et_timestamp(dt.date(2025, 5, 15), dt.time(16, 0))) == 1.6
    assert q1_value_at(et_timestamp(dt.date(2025, 6, 5), dt.time(16, 0))) == 1.3
    assert q1_value_at(et_timestamp(dt.date(2025, 7, 1), dt.time(16, 0))) == 1.1


def test_revised_values_never_leak_before_their_release_is_usable() -> None:
    """Dense scan: at every timestamp before an estimate's availability, that
    estimate's value must be invisible."""
    panel = syngdp_panel()
    second_usable = usable_from_timestamp(SECOND[0])  # 2025-05-30 00:00 ET
    third_usable = usable_from_timestamp(THIRD[0])  # 2025-06-27 00:00 ET
    start = dt.datetime(2025, 5, 1, 0, 0, tzinfo=ET)
    for hours in range(0, 24 * 70, 3):
        timestamp = start + dt.timedelta(hours=hours)
        value = q1_value_at(timestamp, panel)
        if timestamp < second_usable:
            assert value == 1.6, f"second estimate leaked at {timestamp}"
        elif timestamp < third_usable:
            assert value == 1.3, f"third estimate leaked at {timestamp}"
        else:
            assert value == 1.1


def test_release_day_evening_still_shows_previous_estimate() -> None:
    """The second estimate is dated 2025-05-29; at 16:00 ET that day it is not
    yet usable (date-only -> next business day), so the ADVANCE value rules."""
    release_day_close = et_timestamp(SECOND[0], dt.time(16, 0))
    assert q1_value_at(release_day_close) == 1.6


def test_asof_value_differs_from_revised_series_and_matches_vintage() -> None:
    """The plan-7.3 headline claim, stated directly: pulling as-of an old date
    gives a DIFFERENT number than the revised series - and exactly the number
    that vintage contained."""
    panel = syngdp_panel()
    may_view = et_timestamp(dt.date(2025, 5, 15), dt.time(16, 0))
    revised_series_value = (
        panel.sort_values("vintage_date").groupby("obs_date")["value"].last().loc[Q1]
    )  # what the "current" (fully revised) series shows today
    asof_value = q1_value_at(may_view, panel)
    assert revised_series_value == 1.1
    assert asof_value == 1.6
    assert asof_value != revised_series_value
    assert vintage_asof(panel, "SYNGDP", may_view) == ADVANCE[0]


def test_revised_only_panel_cannot_backfill_history() -> None:
    """A panel accidentally built from ONLY the latest vintage cannot serve
    historical forecasts silently - it must raise, not backfill."""
    revised_only = syngdp_panel(estimates=(THIRD,))
    for day in (dt.date(2025, 5, 15), dt.date(2025, 6, 5), dt.date(2025, 6, 26)):
        with pytest.raises(ValidationError, match="refusing to fall back"):
            q1_value_at(et_timestamp(day, dt.time(16, 0)), revised_only)
    # ... and works only once the third estimate is genuinely usable:
    assert q1_value_at(et_timestamp(dt.date(2025, 6, 27), dt.time(0, 0)), revised_only) == 1.1


def test_snapshot_carries_the_vintage_not_a_blend() -> None:
    """Multi-observation check: revising Q1 must not touch how Q4-2024 was
    known, and each snapshot equals one vintage exactly - never a mix."""
    q4 = dt.date(2024, 10, 1)
    rows = [
        ("SYNGDP", ADVANCE[0], q4, 3.1),
        ("SYNGDP", ADVANCE[0], Q1, 1.6),
        ("SYNGDP", SECOND[0], q4, 3.1),
        ("SYNGDP", SECOND[0], Q1, 1.3),
    ]
    panel = pd.DataFrame(rows, columns=["series_id", "vintage_date", "obs_date", "value"])
    early = snapshot_asof(panel, "SYNGDP", et_timestamp(dt.date(2025, 5, 15), dt.time(16, 0)))
    late = snapshot_asof(panel, "SYNGDP", et_timestamp(dt.date(2025, 6, 5), dt.time(16, 0)))
    assert early.tolist() == [3.1, 1.6]
    assert late.tolist() == [3.1, 1.3]


def test_append_only_series_gets_conservative_next_day_availability() -> None:
    """Append-only market series (vintage_date == obs_date): a daily print is
    usable the NEXT business day, so a 16:00 forecast sees yesterday's value."""
    days = [dt.date(2025, 6, d) for d in (10, 11, 12, 13)]
    panel = pd.DataFrame(
        [("SYNYLD", day, day, 4.0 + i * 0.01) for i, day in enumerate(days)],
        columns=["series_id", "vintage_date", "obs_date", "value"],
    )
    value, obs_date, _ = latest_value_asof(
        panel, "SYNYLD", et_timestamp(dt.date(2025, 6, 12), dt.time(16, 0))
    )
    assert obs_date == dt.date(2025, 6, 11)  # the 6/12 print is usable 6/13
    assert value == 4.01
