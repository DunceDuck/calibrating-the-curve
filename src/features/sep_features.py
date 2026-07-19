"""SEP / dot-plot features (plan section 10.3) - latest SEP BEFORE the forecast
timestamp only.

The key signal is the SEP-vs-market residual: the Fed's projected path minus
the market-implied path (plan sections 9, 10.3), concretized as
``sep_market_gap_current_year`` = current-year median dot minus the
futures-implied year-end rate. The full section 10.3 set:

    sep_current_year_median, sep_next_year_median, sep_longer_run_median,
    sep_dispersion_iqr, sep_market_gap_current_year, sep_shift_since_prior,
    sep_meeting_flag

Point-in-time rules:

* a SEP is usable only once its release is usable under the section 6
  convention (date-only release -> next business day, midnight ET; exact
  ``release_timestamp_et`` honored when present - post-2011 SEPs are released
  with the 14:00 ET statement, 2008-2010 SEPs with the minutes weeks later,
  so the release date column must carry the TRUE public release date);
* "current year" / "next year" resolve by LITERAL calendar year of the
  forecast timestamp against the SEP's target years - a December SEP used in
  January correctly serves its old "next year" row as the new current year;
* the market side of the gap reads the January(year+1) ZQ contract (a nearly
  clean read of the rate carried over year-end), falling back to the December
  contract (contaminated by pre-meeting days - recorded, not hidden), always
  through the section 6 settlement chokepoint.

Input format (built manually / by a later fetch pass from the Fed's
projection materials; fails loudly when absent):

    data/raw/sep/sep_projections.csv
    columns: release_date, target_year (YYYY or 'longer_run'),
             median_rate, p25_rate, p75_rate [, release_timestamp_et]
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

from src.features.asof_join import usable_from_timestamp
from src.market.fedwatch_replication import latest_usable_price
from src.market.zq_contract_mapping import implied_average_rate
from src.utils.dates import to_et
from src.utils.logging import get_logger
from src.utils.validation import (
    require,
    require_columns,
    require_file_exists,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SEP_PATH = REPO_ROOT / "data" / "raw" / "sep" / "sep_projections.csv"

SEP_FEATURES = (
    "sep_current_year_median",
    "sep_next_year_median",
    "sep_longer_run_median",
    "sep_dispersion_iqr",
    "sep_market_gap_current_year",
    "sep_shift_since_prior",
    "sep_meeting_flag",
)

log = get_logger("features.sep_features")


def load_sep_projections(path: Path | None = None) -> pd.DataFrame:
    """SEP median/quartile dots per (release, target year); fails loudly if absent."""
    path = path or SEP_PATH
    require_file_exists(
        path,
        "SEP projections - normalize the Fed's projection materials "
        "(federalreserve.gov fomcprojtabl pages / SEP tables) to "
        f"{path} (columns: release_date,target_year,median_rate,p25_rate,p75_rate"
        "[,release_timestamp_et])",
    )
    frame = pd.read_csv(path)
    require_columns(
        frame, ["release_date", "target_year", "median_rate", "p25_rate", "p75_rate"], path.name
    )
    frame["release_date"] = pd.to_datetime(frame["release_date"])
    frame["target_year"] = frame["target_year"].astype(str)
    for column in ("median_rate", "p25_rate", "p75_rate"):
        frame[column] = frame[column].astype(float)
    # Quartiles may be honestly missing (the ALFRED-sourced file carries
    # medians only); validate ordering where both bounds exist.
    both = frame[["p25_rate", "p75_rate"]].notna().all(axis=1)
    require(
        bool((frame.loc[both, "p75_rate"] >= frame.loc[both, "p25_rate"]).all()),
        f"{path.name}: p75_rate below p25_rate",
    )
    return frame


def _release_availability(sep: pd.DataFrame) -> pd.Series:
    """Usable-from timestamp per distinct SEP release (section 6 rules)."""
    availability: dict[pd.Timestamp, dt.datetime] = {}
    has_exact = "release_timestamp_et" in sep.columns
    for release, group in sep.groupby("release_date"):
        exact = None
        if has_exact:
            stamps = group["release_timestamp_et"].dropna().unique()
            require(
                len(stamps) <= 1,
                f"SEP release {release.date()} has conflicting release timestamps",
            )
            if len(stamps):
                exact = pd.Timestamp(stamps[0]).to_pydatetime()
        availability[release] = usable_from_timestamp(
            exact if exact is not None else release.date()
        )
    return pd.Series(availability).sort_index()


def usable_sep_releases(sep: pd.DataFrame, forecast_timestamp: dt.datetime) -> list[pd.Timestamp]:
    """Release dates usable at ``forecast_timestamp``, oldest to newest."""
    forecast = to_et(forecast_timestamp)
    availability = _release_availability(sep)
    return list(availability[availability <= forecast].index)


def _median_for_year(sep: pd.DataFrame, release: pd.Timestamp, target_year: str) -> float | None:
    rows = sep[(sep["release_date"] == release) & (sep["target_year"] == str(target_year))]
    if rows.empty:
        return None
    require(len(rows) == 1, f"duplicate SEP rows for {release.date()} / {target_year}")
    return float(rows["median_rate"].iloc[0])


def year_end_market_rate(
    settlements: pd.DataFrame,
    year: int,
    announcement_date: dt.date,
    forecast_timestamp: dt.datetime,
    omega: float = 0.0,
) -> tuple[float, str] | None:
    """Futures-implied year-end policy rate for ``year``, or None if unreadable.

    Prefers the January(year+1) contract (carries the year-end rate for almost
    the whole month); falls back to December(year) (contaminated by its
    pre-meeting days when December has a meeting - the estimator label says
    which read was used). Settlements pass through the section 6 chokepoint.
    """
    for contract_year, contract_month, label in (
        (year + 1, 1, "january_next_year_contract"),
        (year, 12, "december_contract"),
    ):
        found = latest_usable_price(
            settlements, contract_year, contract_month, announcement_date, forecast_timestamp
        )
        if found is not None:
            return implied_average_rate(found[0]) - omega, label
    return None


def build_sep_features(
    forecasts: pd.DataFrame,
    sep: pd.DataFrame,
    sep_meeting_ids: set[str],
    settlements: pd.DataFrame | None = None,
    omega: float = 0.0,
    strict: bool = True,
    timestamp_column: str = "forecast_timestamp_et",
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Section 10.3 feature block per forecast row.

    ``sep_meeting_ids`` are the meetings whose upcoming decision releases an
    SEP (known in advance from the Fed calendar - the event table's
    ``sep_flag``). ``strict`` raises when NO SEP is usable at a forecast
    timestamp (data absence); structurally undefined fields - shift with no
    prior SEP, market gap with no settlement data, a target year the SEP does
    not project - are ALWAYS explicit NaN with a reason in the report.
    Nothing is ever imputed.
    """
    require_columns(forecasts, ["meeting_id", timestamp_column], "forecasts")
    report: dict[str, str] = {}
    if settlements is None:
        report["sep_market_gap_current_year"] = "no settlement data - market path unreadable"

    out = forecasts.copy()
    values: dict[str, list[float]] = {name: [] for name in SEP_FEATURES}
    missing_counts: dict[str, int] = {}

    def note_missing(name: str) -> float:
        missing_counts[name] = missing_counts.get(name, 0) + 1
        return float("nan")

    for _, row in forecasts.iterrows():
        forecast = to_et(pd.Timestamp(row[timestamp_column]).to_pydatetime())
        announcement = pd.Timestamp(row["meeting_id"]).date()
        current_year = forecast.year
        releases = usable_sep_releases(sep, forecast)

        if not releases:
            message = f"no usable SEP at {forecast.isoformat()}"
            require(not strict, message)
            for name in SEP_FEATURES:
                if name != "sep_meeting_flag":
                    values[name].append(note_missing(name))
            values["sep_meeting_flag"].append(float(row["meeting_id"] in sep_meeting_ids))
            continue

        latest = releases[-1]
        current_median = _median_for_year(sep, latest, str(current_year))
        next_median = _median_for_year(sep, latest, str(current_year + 1))
        longer_run = _median_for_year(sep, latest, "longer_run")
        values["sep_current_year_median"].append(
            current_median
            if current_median is not None
            else note_missing("sep_current_year_median")
        )
        values["sep_next_year_median"].append(
            next_median if next_median is not None else note_missing("sep_next_year_median")
        )
        values["sep_longer_run_median"].append(
            longer_run if longer_run is not None else note_missing("sep_longer_run_median")
        )

        current_rows = sep[
            (sep["release_date"] == latest) & (sep["target_year"] == str(current_year))
        ]
        if current_rows.empty:
            values["sep_dispersion_iqr"].append(note_missing("sep_dispersion_iqr"))
        else:
            values["sep_dispersion_iqr"].append(
                float(current_rows["p75_rate"].iloc[0] - current_rows["p25_rate"].iloc[0])
            )

        if len(releases) >= 2 and current_median is not None:
            prior_median = _median_for_year(sep, releases[-2], str(current_year))
            values["sep_shift_since_prior"].append(
                current_median - prior_median
                if prior_median is not None
                else note_missing("sep_shift_since_prior")
            )
        else:
            values["sep_shift_since_prior"].append(note_missing("sep_shift_since_prior"))

        if settlements is not None and current_median is not None:
            market_read = year_end_market_rate(
                settlements, current_year, announcement, forecast, omega
            )
            values["sep_market_gap_current_year"].append(
                current_median - market_read[0]
                if market_read is not None
                else note_missing("sep_market_gap_current_year")
            )
        else:
            values["sep_market_gap_current_year"].append(float("nan"))

        values["sep_meeting_flag"].append(float(row["meeting_id"] in sep_meeting_ids))

    for name in SEP_FEATURES:
        out[name] = values[name]
    for name, count in missing_counts.items():
        reason = f"{count}/{len(out)} rows unavailable point-in-time"
        report[name] = reason
        log.warning("%s: %s", name, reason)
    return out, report
