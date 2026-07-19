"""Map FOMC meetings and dates to 30-Day Fed Fund (ZQ) contract months (plan section 8.2).

The ZQ contract settles to 100 minus the arithmetic average of the daily
effective federal funds rate (EFFR) over its contract month (IMM index):

    price = 100 - R        R = implied average EFFR for the month

This module owns three pieces of pure, offline logic:

* contract identity - futures month codes, Globex symbols, file stems, and
  meeting -> relevant-contract-months mapping;
* calendar mechanics - the pre/post-announcement day-count split inside the
  meeting month used by the FedWatch replication (plan section 8.2);
* the CRITICAL futures-leakage rule (plan section 6) -
  :func:`pre_announcement_settlements` is the single chokepoint through which
  settlement data may enter pre-announcement feature construction, and it can
  never return an announcement-day settlement. CBOT daily settlement is based
  on Globex activity 13:59:00-14:00:00 Central Time (14:59-15:00 ET), while
  FOMC statements are released at/before 14:00 ET - so an announcement-day
  settlement is POST-event data. See
  docs/no_announcement_day_settlement_leakage.md and
  tests/test_no_announcement_day_settlement.py.
"""

from __future__ import annotations

import calendar
import datetime as dt
import re

import pandas as pd

from src.utils.dates import et_timestamp, to_et
from src.utils.validation import require, require_columns, require_in_range

#: Standard futures month codes, January..December.
MONTH_CODES = "FGHJKMNQUVXZ"

#: CBOT ZQ daily settlement window: 13:59:00-14:00:00 Central Time. The
#: settlement therefore cannot be known before 14:00 CT == 15:00 ET, which is
#: the availability timestamp used by the leakage rule.
SETTLEMENT_AVAILABLE_ET = dt.time(15, 0)


def _require_plain_date(value: dt.date, name: str) -> dt.date:
    require(
        isinstance(value, dt.date) and not isinstance(value, dt.datetime),
        f"{name} must be a datetime.date (not datetime/other), got {value!r}",
    )
    return value


def month_code(month: int) -> str:
    """Futures month code for a calendar month (1..12 -> F..Z)."""
    require_in_range(month, 1, 12, "month")
    return MONTH_CODES[int(month) - 1]


def month_from_code(code: str) -> int:
    """Calendar month for a futures month code (F..Z -> 1..12)."""
    require(
        isinstance(code, str) and len(code) == 1 and code.upper() in MONTH_CODES,
        f"unknown futures month code {code!r}",
    )
    return MONTH_CODES.index(code.upper()) + 1


def file_stem(year: int, month: int) -> str:
    """Canonical per-contract file stem, e.g. (2025, 9) -> 'ZQ_2025-09'."""
    require_in_range(month, 1, 12, "month")
    return f"ZQ_{int(year):04d}-{int(month):02d}"


def globex_symbol(year: int, month: int) -> str:
    """Single-digit-year Globex symbol, e.g. (2025, 9) -> 'ZQU5'."""
    return f"ZQ{month_code(month)}{int(year) % 10}"


_GLOBEX_SYMBOL = re.compile(r"^ZQ([FGHJKMNQUVXZ])(\d{1,2})$")


def is_zq_outright_symbol(symbol: str) -> bool:
    """True for an outright ZQ Globex symbol (e.g. ``'ZQU5'``, ``'ZQU25'``).

    Parent-symbol data feeds also carry SPREAD instruments (e.g.
    ``'ZQM0-ZQQ0'``, a calendar spread); those are not outright contracts and
    must never reach the per-contract settlement files.
    """
    return _GLOBEX_SYMBOL.match(symbol.strip().upper()) is not None


def parse_globex_symbol(symbol: str, observed_year: int) -> tuple[int, int]:
    """Resolve a Globex ZQ symbol to (contract_year, contract_month).

    Single-digit years are ambiguous mod 10; ``observed_year`` (the year the
    observation was recorded) disambiguates FORWARD-ONLY: a record can only
    print while its contract is listed, so the contract month cannot lie
    materially in the past. Take the earliest candidate no earlier than
    ~mid-November of the prior year (45-day grace for expiry-month tail
    prints). Nearest-candidate resolution is NOT safe here: with 5-year
    deferred listings (e.g. ``ZQU0`` observed in early 2025 = Sep 2030), the
    nearest candidate can be the expired prior decade.
    """
    match = _GLOBEX_SYMBOL.match(symbol.strip().upper())
    require(match is not None, f"not a ZQ outright Globex symbol: {symbol!r}")
    month = month_from_code(match.group(1))
    digits = match.group(2)
    if len(digits) == 2:
        return 2000 + int(digits), month
    digit = int(digits)
    backward = observed_year - ((observed_year - digit) % 10)
    horizon = dt.date(observed_year, 1, 1) - dt.timedelta(days=45)
    if dt.date(backward, month, 15) >= horizon:
        return backward, month
    return backward + 10, month


def implied_average_rate(price: float) -> float:
    """IMM index relation: implied average EFFR R = 100 - price (plan section 8.2)."""
    require_in_range(price, 85.0, 101.0, "ZQ price")
    return 100.0 - float(price)


def price_from_rate(rate: float) -> float:
    """Inverse IMM relation: price = 100 - R."""
    require_in_range(rate, -1.0, 15.0, "implied average rate")
    return 100.0 - float(rate)


def add_months(year: int, month: int, offset: int) -> tuple[int, int]:
    """Shift a (year, month) pair by ``offset`` calendar months."""
    index = year * 12 + (month - 1) + offset
    return index // 12, index % 12 + 1


def pre_post_day_counts(announcement_date: dt.date) -> tuple[int, int, int]:
    """(n_pre, n_post, days_in_month) split of the meeting month (plan section 8.2).

    The announcement day itself counts as PRE: a target change announced at
    2:00 p.m. ET takes effect the next business day, so the announcement day
    still accrues EFFR at the old target. (Weekend/holiday carry-over of the
    post-change rate is handled in the replication layer, not here.)
    """
    day = _require_plain_date(announcement_date, "announcement_date")
    days_in_month = calendar.monthrange(day.year, day.month)[1]
    n_pre = day.day
    return n_pre, days_in_month - n_pre, days_in_month


def meeting_contract_months(
    announcement_date: dt.date, months_before: int = 1, months_after: int = 1
) -> list[tuple[int, int]]:
    """Contract months relevant to one meeting: the meeting month +/- neighbors.

    The FedWatch-style replication needs the meeting-month contract plus
    adjacent months (start-rate inference from the prior month, end-rate /
    path inference from following months) - plan sections 8.1-8.2.
    """
    day = _require_plain_date(announcement_date, "announcement_date")
    require_in_range(months_before, 0, 12, "months_before")
    require_in_range(months_after, 0, 12, "months_after")
    return [
        add_months(day.year, day.month, offset)
        for offset in range(-months_before, months_after + 1)
    ]


def required_contracts(
    announcement_dates: list[dt.date], months_before: int = 1, months_after: int = 1
) -> list[tuple[int, int]]:
    """Sorted unique contract months covering every meeting in the list."""
    needed: set[tuple[int, int]] = set()
    for announcement in announcement_dates:
        needed.update(meeting_contract_months(announcement, months_before, months_after))
    return sorted(needed)


def settlement_available_timestamp_et(settlement_date: dt.date) -> dt.datetime:
    """Earliest ET timestamp at which a day's settlement can be known (15:00 ET)."""
    day = _require_plain_date(settlement_date, "settlement_date")
    return et_timestamp(day, SETTLEMENT_AVAILABLE_ET)


def pre_announcement_settlements(
    settlements: pd.DataFrame,
    announcement_date: dt.date,
    forecast_timestamp_et: dt.datetime,
    date_column: str = "date",
) -> pd.DataFrame:
    """Settlements strictly usable as PRE-announcement inputs (plan section 6).

    A settlement dated ``D`` is returned iff BOTH hold:

    1. **Availability**: the settlement existed at the forecast timestamp -
       ``et_timestamp(D, 15:00 ET) <= forecast_timestamp_et`` (the CBOT
       settlement window closes 14:00 CT = 15:00 ET, so a 4:00 p.m. ET
       forecast may use the same day's settlement on ordinary days).
    2. **No-leakage hard rule**: ``D < announcement_date``. The announcement
       day's settlement prints AFTER the statement (15:00 ET vs 14:00 ET or
       earlier) and is post-event data - it is excluded UNCONDITIONALLY, even
       for hypothetical same-day forecast timestamps that pass rule 1.

    The forecast timestamp must be timezone-aware and must not lie after the
    announcement day (this function is for pre-announcement forecasts only).
    Rows are returned sorted by date; the input frame is not modified.
    """
    announcement = _require_plain_date(announcement_date, "announcement_date")
    forecast_et = to_et(forecast_timestamp_et)  # rejects naive timestamps loudly
    require(
        forecast_et.date() <= announcement,
        f"forecast timestamp {forecast_et.isoformat()} is after announcement day "
        f"{announcement} - not a pre-announcement forecast",
    )
    require_columns(settlements, [date_column], "settlements")

    dates = pd.to_datetime(settlements[date_column])
    require(
        bool(dates.notna().all()),
        f"settlements[{date_column!r}] contains unparseable/missing dates",
    )
    available = dates.dt.date.map(lambda day: settlement_available_timestamp_et(day) <= forecast_et)
    pre_announcement = dates.dt.date < announcement
    usable = settlements.loc[available & pre_announcement]
    return usable.sort_values(date_column).reset_index(drop=True)
