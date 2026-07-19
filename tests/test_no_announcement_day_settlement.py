"""Prove announcement-day ZQ settlements can never enter pre-announcement features
(plan sections 6, 20; docs/no_announcement_day_settlement_leakage.md).

Offline synthetic fixtures only. The single chokepoint under test is
``src.market.zq_contract_mapping.pre_announcement_settlements``: whatever the
forecast timestamp, an announcement-day (or later) settlement must NEVER be
returned for a pre-announcement forecast. (The fetcher's slice arithmetic -
pure date math from the same ZQ data layer - is covered at the bottom.)
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from src.market.zq_contract_mapping import (
    SETTLEMENT_AVAILABLE_ET,
    parse_globex_symbol,
    pre_announcement_settlements,
    settlement_available_timestamp_et,
)
from src.utils.dates import ET, HORIZON_CALENDAR_DAYS, et_timestamp, forecast_timestamp_et
from src.utils.validation import ValidationError

#: Synthetic meeting: announcement Wednesday 2025-06-18 (14:00 ET statement).
ANNOUNCEMENT = dt.date(2025, 6, 18)

#: Business-day settlements surrounding the announcement, INCLUDING the
#: announcement day itself and post-announcement days.
SETTLEMENT_DATES = [
    dt.date(2025, 5, 16),
    dt.date(2025, 5, 19),
    dt.date(2025, 6, 4),
    dt.date(2025, 6, 11),
    dt.date(2025, 6, 12),
    dt.date(2025, 6, 13),
    dt.date(2025, 6, 16),
    dt.date(2025, 6, 17),
    ANNOUNCEMENT,  # announcement-day settlement - the one that must never leak
    dt.date(2025, 6, 19),
    dt.date(2025, 6, 20),
]


def settlements_fixture() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "contract_year": 2025,
            "contract_month": 6,
            "date": SETTLEMENT_DATES,
            "settle": [95.6725 + 0.0025 * i for i in range(len(SETTLEMENT_DATES))],
        }
    )


def returned_dates(forecast_timestamp: dt.datetime) -> list[dt.date]:
    result = pre_announcement_settlements(settlements_fixture(), ANNOUNCEMENT, forecast_timestamp)
    return [ts.date() for ts in pd.to_datetime(result["date"])]


def test_announcement_day_never_returned_for_any_core_horizon() -> None:
    """The §6 rule across every core horizon of §5."""
    for horizon in HORIZON_CALENDAR_DAYS:
        forecast = forecast_timestamp_et(ANNOUNCEMENT, horizon)
        dates = returned_dates(forecast)
        assert ANNOUNCEMENT not in dates, f"announcement-day settlement leaked at {horizon}"
        assert all(day < ANNOUNCEMENT for day in dates), f"post-event settlement at {horizon}"
        assert all(settlement_available_timestamp_et(day) <= forecast for day in dates), (
            f"settlement not yet available at the {horizon} forecast timestamp"
        )


def test_t_minus_1d_includes_prior_business_day_but_not_announcement_day() -> None:
    forecast = forecast_timestamp_et(ANNOUNCEMENT, "T-1d")  # 2025-06-17 16:00 ET
    dates = returned_dates(forecast)
    assert dt.date(2025, 6, 17) in dates  # settled 15:00 ET <= 16:00 ET forecast
    assert ANNOUNCEMENT not in dates
    assert max(dates) == dt.date(2025, 6, 17)


def test_announcement_day_excluded_even_at_same_day_4pm() -> None:
    """Hard rule: even a (hypothetical) same-day 16:00 ET timestamp - by which
    time the settlement mechanically exists - must not see it."""
    same_day_4pm = et_timestamp(ANNOUNCEMENT, dt.time(16, 0))
    dates = returned_dates(same_day_4pm)
    assert ANNOUNCEMENT not in dates
    assert max(dates) == dt.date(2025, 6, 17)


def test_announcement_morning_t1h_style_timestamp_excludes_same_day() -> None:
    """A T-1h-style same-day morning timestamp gets only strictly earlier days."""
    morning = et_timestamp(ANNOUNCEMENT, dt.time(13, 0))
    dates = returned_dates(morning)
    assert ANNOUNCEMENT not in dates
    assert max(dates) == dt.date(2025, 6, 17)


def test_availability_cutoff_before_settlement_window_close() -> None:
    """At 14:30 ET the day's settlement (15:00 ET) does not exist yet: a
    forecast at T-1d 14:30 must exclude the T-1d settlement itself."""
    before_window = et_timestamp(dt.date(2025, 6, 17), dt.time(14, 30))
    dates = returned_dates(before_window)
    assert dt.date(2025, 6, 17) not in dates
    assert max(dates) == dt.date(2025, 6, 16)
    at_window_close = et_timestamp(dt.date(2025, 6, 17), SETTLEMENT_AVAILABLE_ET)
    assert dt.date(2025, 6, 17) in returned_dates(at_window_close)


def test_post_announcement_settlements_never_returned() -> None:
    for forecast in (
        forecast_timestamp_et(ANNOUNCEMENT, "T-1d"),
        et_timestamp(ANNOUNCEMENT, dt.time(16, 0)),
    ):
        dates = returned_dates(forecast)
        assert dt.date(2025, 6, 19) not in dates
        assert dt.date(2025, 6, 20) not in dates


def test_post_announcement_forecast_timestamp_rejected() -> None:
    day_after = et_timestamp(dt.date(2025, 6, 19), dt.time(16, 0))
    with pytest.raises(ValidationError, match="not a pre-announcement forecast"):
        pre_announcement_settlements(settlements_fixture(), ANNOUNCEMENT, day_after)


def test_naive_forecast_timestamp_rejected() -> None:
    naive = dt.datetime(2025, 6, 17, 16, 0)  # no tzinfo
    with pytest.raises(ValueError, match="timezone-aware"):
        pre_announcement_settlements(settlements_fixture(), ANNOUNCEMENT, naive)


def test_datetime_announcement_rejected() -> None:
    aware = dt.datetime(2025, 6, 17, 16, 0, tzinfo=ET)
    with pytest.raises(ValidationError, match="datetime.date"):
        pre_announcement_settlements(settlements_fixture(), dt.datetime(2025, 6, 18, 14, 0), aware)


def test_input_frame_is_not_modified() -> None:
    fixture = settlements_fixture()
    before = fixture.copy()
    pre_announcement_settlements(fixture, ANNOUNCEMENT, forecast_timestamp_et(ANNOUNCEMENT, "T-7d"))
    pd.testing.assert_frame_equal(fixture, before)


def test_empty_result_when_nothing_available_yet() -> None:
    early = et_timestamp(dt.date(2025, 5, 1), dt.time(16, 0))
    assert returned_dates(early) == []


# ---------------------------------------------------------------------------
# Fetcher slice arithmetic (fetch in yearly slices; resume from cache).
# ---------------------------------------------------------------------------


def test_fetch_slices_cover_the_range_exactly_once() -> None:
    """Slices must tile [start, end) with no gap and no overlap - Databento
    treats ``end`` as exclusive and bills per stream, so a gap loses
    settlement days and an overlap pays for them twice."""
    from src.data.fetch_zq_settlements import date_chunks

    start, end = dt.date(2010, 6, 6), dt.date(2026, 7, 14)
    chunks = date_chunks(start, end)
    assert chunks[0][0] == start and chunks[-1][1] == end
    assert all(lo < hi for lo, hi in chunks)
    assert all(first[1] == second[0] for first, second in zip(chunks, chunks[1:], strict=False))
    single_day = date_chunks(start, start + dt.timedelta(days=1))
    assert single_day == [(start, start + dt.timedelta(days=1))]
    with pytest.raises(ValidationError, match="non-empty"):
        date_chunks(end, start)


def test_settlement_normalizer_excludes_spread_instruments() -> None:
    """Parent-symbol feeds carry calendar spreads ('ZQM0-ZQQ0') alongside
    outrights; only outright settlements may reach the contract files, and
    duplicate prints on a date resolve to the LAST record."""
    from src.data.fetch_zq_settlements import _settlement_frame_from_databento

    raw = pd.DataFrame(
        {
            "ts_event": pd.to_datetime(
                ["2020-05-04 19:00", "2020-05-04 19:00", "2020-05-04 19:05"], utc=True
            ),
            "symbol": ["ZQM0", "ZQM0-ZQQ0", "ZQM0"],
            "stat_type": [3, 3, 3],
            "price": [99.9525, 0.0125, 99.9550],  # spread "price" is a differential
        }
    ).set_index("ts_event")
    tidy = _settlement_frame_from_databento(raw)
    assert tidy.to_dict("records") == [
        {
            "contract_year": 2020,
            "contract_month": 6,
            "date": dt.date(2020, 5, 4),
            "settle": 99.9550,
        }
    ]


def test_globex_year_digits_resolve_forward_only() -> None:
    """Five-year deferred listings make nearest-candidate decade resolution
    unsafe: ZQU0 seen in 2025 is Sep 2030, not the expired Sep 2020."""
    assert parse_globex_symbol("ZQU0", 2025) == (2030, 9)
    assert parse_globex_symbol("ZQU0", 2020) == (2020, 9)
    assert parse_globex_symbol("ZQZ5", 2026) == (2025, 12)  # expiry-tail January print
    assert parse_globex_symbol("ZQU25", 2020) == (2025, 9)  # two-digit years are exact


def test_settlement_dates_come_from_ts_ref_session_reference() -> None:
    """ts_ref (session-open of the trade date, the prior evening CT) dates a
    settlement; ts_event is dissemination time and only orders re-broadcasts.
    A Friday settle re-broadcast Sunday evening belongs to MONDAY's trade
    date and is superseded by Monday's real 14:00 CT print."""
    from src.data.fetch_zq_settlements import _settlement_frame_from_databento

    raw = pd.DataFrame(
        {
            "ts_event": pd.to_datetime(
                [
                    "2025-06-13 19:00",  # Friday 14:00 CT settlement print
                    "2025-06-15 22:05",  # Sunday 17:05 CT re-broadcast (Monday's session)
                    "2025-06-16 19:00",  # Monday 14:00 CT settlement print
                ],
                utc=True,
            ),
            "ts_ref": pd.to_datetime(
                [
                    "2025-06-12 23:00",  # Thursday 18:00 CT -> trade date Friday
                    "2025-06-15 23:00",  # Sunday 18:00 CT -> trade date Monday
                    "2025-06-15 23:00",  # Monday's session again
                ],
                utc=True,
            ),
            "symbol": ["ZQM5", "ZQM5", "ZQM5"],
            "stat_type": [3, 3, 3],
            "price": [95.70, 95.70, 95.65],
        }
    ).set_index("ts_event")
    tidy = _settlement_frame_from_databento(raw)
    assert [day.isoformat() for day in tidy["date"]] == ["2025-06-13", "2025-06-16"]
    assert tidy["settle"].tolist() == [95.70, 95.65]  # Monday's real print wins
