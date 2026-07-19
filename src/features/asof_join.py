"""Point-in-time as-of joins of vintage macro data onto forecast timestamps
(plan sections 6, 7.3).

This module is the single chokepoint through which macro observations enter
feature construction. For a forecast timestamp ``t``:

* a vintage (data release/revision) is usable iff its release timestamp is at
  or before ``t``;
* when only the release DATE is known - the normal ALFRED case - the vintage
  is conservatively usable from **midnight ET of the NEXT business day**
  (section 6: "assume it becomes usable on the next business day");
* when an exact release timestamp is known (optional
  ``release_timestamp_et`` column), it is used directly;
* the snapshot returned is the LATEST usable vintage - values exactly as they
  existed at ``t``, never the later revised series;
* no usable vintage means a loud :class:`ValidationError` - the join never
  falls back to revised data or fabricates a value.

Verified by the headline no-leakage suites tests/test_asof_joins.py and
tests/test_no_revised_macro_leakage.py (plan section 20).

Expected panel format (built by src.data.fetch_alfred):
``series_id, vintage_date, obs_date, value`` (+ optional
``release_timestamp_et``), one row per observation per vintage that
contained it.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from src.utils.dates import release_usable_timestamp_et, to_et
from src.utils.validation import ValidationError, require, require_columns

PANEL_COLUMNS = ("series_id", "vintage_date", "obs_date", "value")


def usable_from_timestamp(release: dt.date | dt.datetime) -> dt.datetime:
    """Earliest ET timestamp at which a release may enter features (section 6).

    Exact (timezone-aware) release timestamps are taken at face value; plain
    release dates get the conservative next-business-day rule. Naive
    datetimes are rejected loudly - guessing a timezone is how leakage starts.
    """
    if isinstance(release, dt.datetime):
        return to_et(release)  # raises on naive input
    if isinstance(release, dt.date):
        return release_usable_timestamp_et(release)
    raise ValidationError(f"release must be a date or aware datetime, got {type(release).__name__}")


def _series_panel(panel: pd.DataFrame, series_id: str) -> pd.DataFrame:
    require_columns(panel, list(PANEL_COLUMNS), "vintage panel")
    rows = panel[panel["series_id"] == series_id]
    require(
        not rows.empty,
        f"vintage panel has no rows for series {series_id!r} - fetch it before joining",
    )
    require(
        bool(rows["value"].notna().all()),
        f"{series_id}: vintage panel contains NaN values - clean the panel first",
    )
    return rows


def _vintage_availability(rows: pd.DataFrame) -> pd.Series:
    """Usable-from timestamp per distinct vintage in ``rows``."""
    per_vintage: dict[dt.date, dt.datetime] = {}
    has_exact = "release_timestamp_et" in rows.columns
    for vintage, group in rows.groupby("vintage_date"):
        vintage_day = pd.Timestamp(vintage).date()
        exact = None
        if has_exact:
            stamps = group["release_timestamp_et"].dropna().unique()
            require(
                len(stamps) <= 1,
                f"vintage {vintage_day} has conflicting release timestamps: {stamps!r}",
            )
            exact = pd.Timestamp(stamps[0]).to_pydatetime() if len(stamps) else None
        per_vintage[vintage_day] = usable_from_timestamp(
            exact if exact is not None else vintage_day
        )
    return pd.Series(per_vintage, name="usable_from").sort_index()


def vintage_asof(panel: pd.DataFrame, series_id: str, forecast_timestamp: dt.datetime) -> dt.date:
    """Latest vintage of ``series_id`` usable at ``forecast_timestamp``.

    Raises when nothing is usable yet - callers must never silently
    substitute newer (revised) data.
    """
    forecast = to_et(forecast_timestamp)
    availability = _vintage_availability(_series_panel(panel, series_id))
    usable = availability[availability <= forecast]
    require(
        not usable.empty,
        f"no usable vintage of {series_id!r} at {forecast.isoformat()} "
        f"(earliest becomes usable {availability.iloc[0].isoformat()}) - refusing to "
        "fall back to later/revised data",
    )
    return usable.index[-1]


def snapshot_asof(
    panel: pd.DataFrame, series_id: str, forecast_timestamp: dt.datetime
) -> pd.Series:
    """The series exactly as it was known at ``forecast_timestamp``.

    Returns an obs_date-indexed Series taken from the latest usable vintage -
    first-print values stay first-print until the revising vintage itself
    becomes usable.
    """
    vintage = vintage_asof(panel, series_id, forecast_timestamp)
    rows = _series_panel(panel, series_id)
    snapshot = rows[rows["vintage_date"].map(lambda v: pd.Timestamp(v).date()) == vintage]
    series = pd.Series(
        snapshot["value"].to_numpy(),
        index=pd.to_datetime(snapshot["obs_date"]),
        name=series_id,
    ).sort_index()
    require(
        bool(series.index.is_unique),
        f"{series_id} vintage {vintage} has duplicate observation dates",
    )
    return series


def latest_value_asof(
    panel: pd.DataFrame, series_id: str, forecast_timestamp: dt.datetime
) -> tuple[float, dt.date, dt.date]:
    """(value, obs_date, vintage_date) of the newest observation known at ``t``."""
    vintage = vintage_asof(panel, series_id, forecast_timestamp)
    snapshot = snapshot_asof(panel, series_id, forecast_timestamp)
    obs_date = snapshot.index[-1].date()
    return float(snapshot.iloc[-1]), obs_date, vintage


def asof_join(
    forecasts: pd.DataFrame,
    panel: pd.DataFrame,
    series_ids: list[str],
    timestamp_column: str = "forecast_timestamp_et",
) -> pd.DataFrame:
    """Join the latest known value of each series onto each forecast row.

    Adds, per series: ``{sid}`` (value), ``{sid}_obs_date`` and
    ``{sid}_vintage`` (audit columns proving WHAT was known and WHEN it became
    known). Any unusable (series, timestamp) pair raises - features are never
    silently missing or filled forward from the future.
    """
    require_columns(forecasts, [timestamp_column], "forecasts")
    require(bool(series_ids), "series_ids must be non-empty")
    out = forecasts.copy()
    for series_id in series_ids:
        values, obs_dates, vintages = [], [], []
        for stamp in out[timestamp_column]:
            value, obs_date, vintage = latest_value_asof(
                panel, series_id, pd.Timestamp(stamp).to_pydatetime()
            )
            values.append(value)
            obs_dates.append(obs_date)
            vintages.append(vintage)
        out[series_id] = values
        out[f"{series_id}_obs_date"] = obs_dates
        out[f"{series_id}_vintage"] = vintages
    return out
