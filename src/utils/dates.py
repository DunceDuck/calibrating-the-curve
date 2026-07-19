"""Business-day and US/Eastern timestamp helpers for the forecast-horizon logic.

Implements the timestamp conventions of docs/PROJECT_PLAN.md:

* Section 5 (forecast horizons): T-30d / T-14d / T-7d are calendar-day offsets
  from the FOMC announcement date, adjusted to the *prior* business day when
  they fall on a weekend or holiday; T-1d is the prior business day outright.
* Section 6 (timestamp discipline): daily-data forecast timestamps are
  4:00 p.m. US/Eastern on the forecast date, after daily settlements are
  available. Releases with a known date but unknown time are conservatively
  treated as usable only from the *next* business day.

Holiday calendars are caller-supplied (e.g. the CME/Fed holiday calendar) as a
collection of :class:`datetime.date`; by default only Saturday and Sunday are
non-business days.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Collection
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
"""US/Eastern timezone used for all forecast timestamps."""

SETTLEMENT_TIME_ET = dt.time(16, 0)
"""Daily forecast time: 4:00 p.m. ET, after daily settlements (plan section 6)."""

HORIZON_CALENDAR_DAYS: dict[str, int] = {
    "T-30d": 30,
    "T-14d": 14,
    "T-7d": 7,
    "T-1d": 1,
}
"""Core forecast horizons (plan section 5). T-1h is appendix-only and needs
true intraday data, so it is deliberately not representable here."""

_MAX_BUSINESS_DAY_SCAN = 366


def _as_date(value: dt.date, name: str = "value") -> dt.date:
    """Return ``value`` unchanged if it is a plain :class:`datetime.date`.

    ``datetime.datetime`` is a subclass of ``date``; accepting one silently
    would hide timezone mistakes in the horizon logic, so it is rejected.
    """
    if isinstance(value, dt.datetime):
        raise TypeError(
            f"{name} must be a datetime.date, not datetime.datetime "
            f"(got {value!r}); pass .date() explicitly if that is intended"
        )
    if not isinstance(value, dt.date):
        raise TypeError(f"{name} must be a datetime.date, got {type(value).__name__}")
    return value


def _as_holiday_set(holidays: Collection[dt.date] | None) -> frozenset[dt.date]:
    """Normalize a caller-supplied holiday collection into a set of dates.

    Datetimes are rejected: a ``datetime`` never compares equal to a ``date``,
    so it would silently fail every membership test.
    """
    if holidays is None:
        return frozenset()
    validated = frozenset(_as_date(day, "holiday") for day in holidays)
    return validated


def is_business_day(day: dt.date, holidays: Collection[dt.date] | None = None) -> bool:
    """Return True if ``day`` is a weekday and not in ``holidays``."""
    day = _as_date(day, "day")
    return day.weekday() < 5 and day not in _as_holiday_set(holidays)


def prior_business_day(day: dt.date, holidays: Collection[dt.date] | None = None) -> dt.date:
    """Return the last business day strictly before ``day``."""
    day = _as_date(day, "day")
    holiday_set = _as_holiday_set(holidays)
    candidate = day - dt.timedelta(days=1)
    for _ in range(_MAX_BUSINESS_DAY_SCAN):
        if candidate.weekday() < 5 and candidate not in holiday_set:
            return candidate
        candidate -= dt.timedelta(days=1)
    raise ValueError(
        f"No business day found within {_MAX_BUSINESS_DAY_SCAN} days before {day}; "
        "check the supplied holiday calendar"
    )


def next_business_day(day: dt.date, holidays: Collection[dt.date] | None = None) -> dt.date:
    """Return the first business day strictly after ``day``."""
    day = _as_date(day, "day")
    holiday_set = _as_holiday_set(holidays)
    candidate = day + dt.timedelta(days=1)
    for _ in range(_MAX_BUSINESS_DAY_SCAN):
        if candidate.weekday() < 5 and candidate not in holiday_set:
            return candidate
        candidate += dt.timedelta(days=1)
    raise ValueError(
        f"No business day found within {_MAX_BUSINESS_DAY_SCAN} days after {day}; "
        "check the supplied holiday calendar"
    )


def adjust_to_prior_business_day(
    day: dt.date, holidays: Collection[dt.date] | None = None
) -> dt.date:
    """Return ``day`` itself if it is a business day, else the prior business day.

    This is the plan-section-5 adjustment rule for horizon dates that land on a
    weekend or holiday. Adjusting backward (never forward) keeps the forecast
    date strictly earlier, so no post-horizon information can leak in.
    """
    day = _as_date(day, "day")
    if is_business_day(day, holidays):
        return day
    return prior_business_day(day, holidays)


def et_timestamp(day: dt.date, time: dt.time = SETTLEMENT_TIME_ET) -> dt.datetime:
    """Combine ``day`` and ``time`` into a timezone-aware US/Eastern datetime."""
    day = _as_date(day, "day")
    if time.tzinfo is not None:
        raise ValueError(f"time must be naive (wall-clock ET), got tzinfo={time.tzinfo!r}")
    return dt.datetime.combine(day, time, tzinfo=ET)


def to_et(moment: dt.datetime) -> dt.datetime:
    """Convert an aware datetime to US/Eastern. Naive datetimes are rejected."""
    if not isinstance(moment, dt.datetime):
        raise TypeError(f"moment must be a datetime.datetime, got {type(moment).__name__}")
    if moment.tzinfo is None or moment.tzinfo.utcoffset(moment) is None:
        raise ValueError(
            f"moment must be timezone-aware to convert to ET, got naive datetime {moment!r}"
        )
    return moment.astimezone(ET)


def forecast_date(
    announcement_date: dt.date,
    horizon: str,
    holidays: Collection[dt.date] | None = None,
) -> dt.date:
    """Return the forecast date for ``horizon`` before an FOMC announcement date.

    Plan section 5: T-1d is the prior business day before the announcement;
    T-7d / T-14d / T-30d subtract calendar days and adjust to the prior
    business day if the result is not one. The result is always strictly
    before ``announcement_date``.
    """
    announcement_date = _as_date(announcement_date, "announcement_date")
    if horizon not in HORIZON_CALENDAR_DAYS:
        raise ValueError(
            f"Unknown horizon {horizon!r}; expected one of {list(HORIZON_CALENDAR_DAYS)}. "
            "('T-1h' is appendix-only and requires intraday data - plan section 5.)"
        )
    if horizon == "T-1d":
        return prior_business_day(announcement_date, holidays)
    raw = announcement_date - dt.timedelta(days=HORIZON_CALENDAR_DAYS[horizon])
    return adjust_to_prior_business_day(raw, holidays)


def forecast_timestamp_et(
    announcement_date: dt.date,
    horizon: str,
    holidays: Collection[dt.date] | None = None,
) -> dt.datetime:
    """Return the full forecast timestamp: 4:00 p.m. ET on the horizon's forecast date."""
    return et_timestamp(forecast_date(announcement_date, horizon, holidays))


def release_usable_timestamp_et(
    release_date: dt.date, holidays: Collection[dt.date] | None = None
) -> dt.datetime:
    """Earliest timestamp at which a date-only release may be used as a feature.

    Plan section 6: when only the release *date* is known (not the intraday
    release time), be conservative and treat the value as usable from the next
    business day - here, midnight ET of that day. Compare against a forecast
    timestamp with ``release_usable_timestamp_et(d) <= forecast_ts``.
    """
    release_date = _as_date(release_date, "release_date")
    return et_timestamp(next_business_day(release_date, holidays), dt.time(0, 0))
