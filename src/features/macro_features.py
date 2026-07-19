"""Point-in-time macro feature families (plan sections 7.3, 7.4, 10.2).

DELIBERATELY SMALL (plan section 10 warning): 15 vintage-based features plus 4
expectation-proxy residuals. Every value reaches a forecast row through the
as-of chokepoint (src.features.asof_join) - vintage data only, next-business-
day availability for date-only releases, loud refusal when nothing is usable.

Families (section 10.2):

* inflation level/momentum - core CPI / core PCE year-over-year and 3-month
  annualized rates, computed inside the usable vintage snapshot;
* labor - unemployment rate, 3-month average payroll change, 4-week average
  initial claims;
* growth - industrial production and retail sales year-over-year, latest
  GDPNow estimate;
* distance from target - core PCE YoY minus 2 percent, unemployment gap
  (UNRATE minus CBO natural rate NROU);
* financial conditions - NFCI, 2s10s slope, Baa-10y credit spread.

Expectation "surprise" PROXIES (section 7.4) carry HONEST names - they are
nowcast residuals, never "consensus surprises":

* ``core_cpi_nowcast_residual`` / ``pce_nowcast_residual`` - actual FIRST
  release (month-over-month percent, computed within the first vintage that
  contained the month) minus the LAST pre-release Cleveland Fed nowcast;
* ``gdpnow_residual`` - BEA advance-estimate annualized growth minus the last
  pre-release Atlanta Fed GDPNow estimate;
* ``spf_unemployment_residual`` - realized quarterly average unemployment
  (first prints) minus the latest prior SPF median for that quarter.

Residual events are re-expressed as panel rows (release date = vintage date)
and joined through the same as-of machinery, so a residual is visible only
after the actual's release is usable.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.asof_join import latest_value_asof, snapshot_asof
from src.utils.logging import get_logger, setup_logging
from src.utils.validation import (
    ValidationError,
    require,
    require_columns,
    require_file_exists,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
NOWCAST_DIR = REPO_ROOT / "data" / "raw" / "nowcasts"
PANEL_PATH = REPO_ROOT / "data" / "interim" / "alfred_vintage_panel.parquet"
OUTPUT_PATH = REPO_ROOT / "data" / "interim" / "macro_features.parquet"

#: The FOMC's inflation objective (percent, core PCE) - plan section 10.2.
TARGET_INFLATION = 2.0

CLEVELAND_SERIES = ("cpi", "core_cpi", "pce", "core_pce")

log = get_logger("features.macro_features")


# ---------------------------------------------------------------------------
# Loaders / fetcher stubs for the section 7.4 expectation-proxy inputs.
# ---------------------------------------------------------------------------


def load_cleveland_nowcasts(path: Path | None = None) -> pd.DataFrame:
    """Daily Cleveland Fed inflation nowcasts; fails loudly when absent.

    Expected CSV columns: ``series`` (cpi|core_cpi|pce|core_pce),
    ``target_month`` (YYYY-MM-01), ``nowcast_date``, ``mom_percent``.
    """
    path = path or NOWCAST_DIR / "cleveland_inflation_nowcasts.csv"
    require_file_exists(
        path,
        "Cleveland Fed inflation nowcasts - download the historical nowcast archive "
        "from https://www.clevelandfed.org/indicators-and-data/inflation-nowcasting "
        f"and normalize it to {path} (columns: series,target_month,nowcast_date,mom_percent)",
    )
    frame = pd.read_csv(path)
    require_columns(frame, ["series", "target_month", "nowcast_date", "mom_percent"], path.name)
    bad = set(frame["series"].unique()) - set(CLEVELAND_SERIES)
    require(not bad, f"{path.name}: unknown nowcast series {sorted(bad)}")
    frame["target_month"] = pd.to_datetime(frame["target_month"])
    frame["nowcast_date"] = pd.to_datetime(frame["nowcast_date"])
    frame["mom_percent"] = frame["mom_percent"].astype(float)
    return frame


def load_gdpnow(path: Path | None = None) -> pd.DataFrame:
    """Atlanta Fed GDPNow estimate history; fails loudly when absent.

    Expected CSV columns: ``forecast_date``, ``target_quarter`` (YYYY-MM-01 of
    the quarter's first month), ``growth_annualized``.
    """
    path = path or NOWCAST_DIR / "gdpnow.csv"
    require_file_exists(
        path,
        "Atlanta Fed GDPNow history - download the estimate-history spreadsheet from "
        "https://www.atlantafed.org/cqer/research/gdpnow and normalize it to "
        f"{path} (columns: forecast_date,target_quarter,growth_annualized)",
    )
    frame = pd.read_csv(path)
    require_columns(frame, ["forecast_date", "target_quarter", "growth_annualized"], path.name)
    frame["forecast_date"] = pd.to_datetime(frame["forecast_date"])
    frame["target_quarter"] = pd.to_datetime(frame["target_quarter"])
    frame["growth_annualized"] = frame["growth_annualized"].astype(float)
    return frame


def load_spf(path: Path | None = None) -> pd.DataFrame:
    """Philadelphia Fed SPF medians; fails loudly when absent.

    Expected CSV columns: ``variable`` (e.g. UNRATE), ``release_date``,
    ``target_quarter`` (YYYY-MM-01 of the quarter's first month), ``median``.
    """
    path = path or NOWCAST_DIR / "spf_median.csv"
    require_file_exists(
        path,
        "SPF median forecasts - download from https://www.philadelphiafed.org/"
        "surveys-and-data/real-time-data-research/survey-of-professional-forecasters "
        f"and normalize to {path} (columns: variable,release_date,target_quarter,median)",
    )
    frame = pd.read_csv(path)
    require_columns(frame, ["variable", "release_date", "target_quarter", "median"], path.name)
    frame["release_date"] = pd.to_datetime(frame["release_date"])
    frame["target_quarter"] = pd.to_datetime(frame["target_quarter"])
    frame["median"] = frame["median"].astype(float)
    return frame


def read_excel_safe(path: Path, **kwargs) -> pd.DataFrame:
    """``pd.read_excel`` robust to a malformed ``docProps/core.xml`` date.

    Some agency exporters (SAS in the SPF files) write a date-only
    ``dcterms:modified`` that openpyxl rejects while loading properties. This
    reads the workbook through an in-memory copy with that one metadata part
    dropped - the cell data is untouched.
    """
    import io
    import warnings
    import zipfile

    with zipfile.ZipFile(path) as archive:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as clean:
            for name in archive.namelist():
                if name == "docProps/core.xml":
                    continue
                clean.writestr(name, archive.read(name))
    buffer.seek(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # benign header/footer parse warnings
        return pd.read_excel(buffer, engine="openpyxl", **kwargs)


#: GDPNow workbook sheets holding the dated forecast history (a common
#: [Forecast Date, Quarter being forecasted, ..., GDP Nowcast] layout).
GDPNOW_WORKBOOK = "GDPTrackingModelDataAndForecasts.xlsx"
GDPNOW_ARCHIVE_SHEETS = ("TrackingArchives", "TrackingDeepArchives")


def gdpnow_rows(sheets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Pure normalizer: GDPNow archive sheets -> the gdpnow.csv contract.

    ``target_quarter`` is the first day of the forecast quarter (the archive
    stores the quarter-END date). Rows without a headline ``GDP Nowcast`` are
    dropped; duplicate (forecast_date, target_quarter) keep the last.
    """
    frames = []
    for name, sheet in sheets.items():
        require_columns(sheet, ["Forecast Date", "Quarter being forecasted", "GDP Nowcast"], name)
        block = sheet[["Forecast Date", "Quarter being forecasted", "GDP Nowcast"]].copy()
        block.columns = ["forecast_date", "target_quarter", "growth_annualized"]
        frames.append(block)
    frame = pd.concat(frames, ignore_index=True)
    frame["forecast_date"] = pd.to_datetime(frame["forecast_date"], errors="coerce")
    frame["target_quarter"] = (
        pd.to_datetime(frame["target_quarter"], errors="coerce").dt.to_period("Q").dt.start_time
    )
    frame["growth_annualized"] = pd.to_numeric(frame["growth_annualized"], errors="coerce")
    frame = (
        frame.dropna(subset=["forecast_date", "target_quarter", "growth_annualized"])
        .sort_values("forecast_date")
        .drop_duplicates(["forecast_date", "target_quarter"], keep="last")
        .reset_index(drop=True)
    )
    require(not frame.empty, "no GDPNow forecast rows parsed from the workbook")
    return frame


def fetch_gdpnow(workbook: Path | None = None) -> pd.DataFrame:
    """Normalize the manually downloaded GDPNow workbook to gdpnow.csv."""
    workbook = workbook or NOWCAST_DIR / GDPNOW_WORKBOOK
    require_file_exists(
        workbook,
        "GDPNow workbook - download 'GDPNow Model Data and Historical Forecasts' "
        f"(GDPTrackingModelDataAndForecasts.xlsx) from https://www.atlantafed.org/"
        f"cqer/research/gdpnow into {workbook.parent}",
    )
    sheets = {name: read_excel_safe(workbook, sheet_name=name) for name in GDPNOW_ARCHIVE_SHEETS}
    frame = gdpnow_rows(sheets)
    out = NOWCAST_DIR / "gdpnow.csv"
    frame.to_csv(out, index=False)
    log.info(
        "GDPNow: %d forecasts, %s..%s -> %s",
        len(frame),
        frame["forecast_date"].min().date(),
        frame["forecast_date"].max().date(),
        out.name,
    )
    return frame


#: SPF quarterly-level median workbook and the horizon columns. Suffix h is
#: the forecast horizon: 1 = the quarter before the survey, 2 = the survey
#: quarter (nowcast), 3..6 = one..four quarters ahead.
SPF_UNEMP_WORKBOOK = "Median_UNEMP_Level.xlsx"
SPF_HORIZON_COLUMNS = ("UNEMP1", "UNEMP2", "UNEMP3", "UNEMP4", "UNEMP5", "UNEMP6")


def spf_release_date(year: int, quarter: int) -> dt.date:
    """Documented SPF release timing: mid (15th) of the quarter's 2nd month.

    Day-level precision is immaterial downstream - the residual only enters a
    feature once the realized quarter's data prints (weeks later) and is then
    gated by the as-of join - so this conservative schedule cannot leak.
    """
    return dt.date(int(year), (int(quarter) - 1) * 3 + 2, 15)


def spf_rows(wide: pd.DataFrame, variable: str = "UNRATE") -> pd.DataFrame:
    """Pure normalizer: the wide SPF median sheet -> the spf_median.csv contract
    (one row per survey x horizon, target_quarter = first day of the forecast
    quarter)."""
    require_columns(wide, ["YEAR", "QUARTER", *SPF_HORIZON_COLUMNS], "SPF median sheet")
    rows = []
    for record in wide.itertuples(index=False):
        base = pd.Period(year=int(record.YEAR), quarter=int(record.QUARTER), freq="Q")
        release = spf_release_date(int(record.YEAR), int(record.QUARTER))
        for offset, column in enumerate(SPF_HORIZON_COLUMNS, start=-1):
            value = getattr(record, column)
            if pd.isna(value):
                continue
            rows.append(
                {
                    "variable": variable,
                    "release_date": release.isoformat(),
                    "target_quarter": (base + offset).start_time.date().isoformat(),
                    "median": float(value),
                }
            )
    frame = (
        pd.DataFrame(rows)
        .drop_duplicates(["variable", "release_date", "target_quarter"], keep="last")
        .sort_values(["release_date", "target_quarter"])
        .reset_index(drop=True)
    )
    require(not frame.empty, f"no SPF median rows parsed for {variable!r}")
    return frame


def fetch_spf(workbook: Path | None = None) -> pd.DataFrame:
    """Normalize the manually downloaded SPF unemployment medians to spf_median.csv."""
    workbook = workbook or NOWCAST_DIR / SPF_UNEMP_WORKBOOK
    require_file_exists(
        workbook,
        "SPF unemployment medians - download 'Median_UNEMP_Level.xlsx' from the "
        "Philadelphia Fed SPF data-files page (https://www.philadelphiafed.org/"
        f"surveys-and-data/data-files) into {workbook.parent}",
    )
    wide = read_excel_safe(workbook)
    frame = spf_rows(wide, "UNRATE")
    out = NOWCAST_DIR / "spf_median.csv"
    frame.to_csv(out, index=False)
    log.info(
        "SPF UNRATE: %d rows over %d surveys -> %s",
        len(frame),
        frame["release_date"].nunique(),
        out.name,
    )
    return frame


def fetch_cleveland_nowcasts() -> None:
    """The Cleveland Fed publishes only the current quarter; the historical
    record is reconstructed from the Internet Archive by a dedicated module."""
    raise NotImplementedError(
        "reconstruct the Cleveland nowcast history from the Wayback Machine: "
        "python -m src.data.fetch_cleveland_nowcasts "
        f"(writes {NOWCAST_DIR / 'cleveland_inflation_nowcasts.csv'})"
    )


# ---------------------------------------------------------------------------
# Snapshot transforms (all operate on ONE usable vintage snapshot).
# ---------------------------------------------------------------------------


def _level(snapshot: pd.Series) -> float:
    return float(snapshot.iloc[-1])


def _value_months_back(snapshot: pd.Series, months: int) -> float:
    target = snapshot.index[-1] - pd.DateOffset(months=months)
    require(
        target in snapshot.index,
        f"{snapshot.name}: no observation {months} months before {snapshot.index[-1].date()}",
    )
    return float(snapshot.loc[target])


def yoy_percent(snapshot: pd.Series) -> float:
    """Year-over-year percent change of the latest observation."""
    return (_level(snapshot) / _value_months_back(snapshot, 12) - 1.0) * 100.0


def annualized_3m_percent(snapshot: pd.Series) -> float:
    """3-month change, annualized ((x_t/x_{t-3})^4 - 1)."""
    return ((_level(snapshot) / _value_months_back(snapshot, 3)) ** 4 - 1.0) * 100.0


def avg_monthly_change_3m(snapshot: pd.Series) -> float:
    """Mean of the last three month-over-month changes (e.g. payrolls, thousands)."""
    require(len(snapshot) >= 4, f"{snapshot.name}: need 4 observations for 3m changes")
    return float(snapshot.iloc[-4:].diff().dropna().mean())


def avg_4wk(snapshot: pd.Series) -> float:
    """4-week average of a weekly series (e.g. initial claims)."""
    require(len(snapshot) >= 4, f"{snapshot.name}: need 4 weekly observations")
    return float(snapshot.iloc[-4:].mean())


#: name -> (ALFRED series id, snapshot transform). Deliberately small.
FEATURE_SPECS: dict[str, tuple[str, Callable[[pd.Series], float]]] = {
    "core_cpi_yoy": ("CPILFESL", yoy_percent),
    "core_pce_yoy": ("PCEPILFE", yoy_percent),
    "core_cpi_3m_annualized": ("CPILFESL", annualized_3m_percent),
    "core_pce_3m_annualized": ("PCEPILFE", annualized_3m_percent),
    "unemployment_rate": ("UNRATE", _level),
    "payroll_growth_3m": ("PAYEMS", avg_monthly_change_3m),
    "initial_claims_4wk": ("ICSA", avg_4wk),
    "indpro_yoy": ("INDPRO", yoy_percent),
    "retail_sales_yoy": ("RSAFS", yoy_percent),
    "nfci": ("NFCI", _level),
    "yield_curve_2s10s": ("T10Y2Y", _level),
    "credit_spread_baa10y": ("BAA10YM", _level),
}

#: Derived features computed from the values above (+ NROU for the gap).
DERIVED_FEATURES = ("core_pce_minus_target", "unemployment_gap", "gdpnow_latest")

RESIDUAL_FEATURES = (
    "core_cpi_nowcast_residual",
    "pce_nowcast_residual",
    "gdpnow_residual",
    "spf_unemployment_residual",
)

ALL_MACRO_FEATURES = tuple(FEATURE_SPECS) + DERIVED_FEATURES + RESIDUAL_FEATURES


# ---------------------------------------------------------------------------
# First-release extraction and residual events (section 7.4, pure functions).
# ---------------------------------------------------------------------------


def first_release_events(panel: pd.DataFrame, series_id: str) -> pd.DataFrame:
    """First-print value and prior-month value per observation.

    For each observation date: the EARLIEST vintage containing it, the value
    it carried in that vintage, and the previous observation's value within
    the SAME vintage (for first-print month-over-month rates).
    Columns: obs_date, release_date, first_value, prev_value.
    """
    rows = panel[panel["series_id"] == series_id]
    require(not rows.empty, f"vintage panel has no rows for {series_id!r}")
    rows = rows.copy()
    rows["obs_date"] = pd.to_datetime(rows["obs_date"])
    rows["vintage_date"] = pd.to_datetime(rows["vintage_date"])
    ordered = rows.sort_values("vintage_date")
    first = ordered.groupby("obs_date").first().reset_index()
    by_vintage = rows.set_index(["vintage_date", "obs_date"])["value"]

    def prev_in_same_vintage(release: pd.Timestamp, obs: pd.Timestamp) -> float | None:
        prior = obs - pd.DateOffset(months=1)
        try:
            return float(by_vintage.loc[(release, prior)])
        except KeyError:
            return None

    events = pd.DataFrame(
        {
            "obs_date": first["obs_date"],
            "release_date": first["vintage_date"],
            "first_value": first["value"].astype(float),
            "prev_value": [
                prev_in_same_vintage(release, obs)
                for release, obs in zip(first["vintage_date"], first["obs_date"], strict=True)
            ],
        }
    )
    return events.sort_values("obs_date").reset_index(drop=True)


def mom_percent_first_release(panel: pd.DataFrame, series_id: str) -> pd.DataFrame:
    """First-print month-over-month percent change per observation month."""
    events = first_release_events(panel, series_id)
    events = events.dropna(subset=["prev_value"]).copy()
    require(not events.empty, f"{series_id}: no first releases with a prior month available")
    events["actual"] = (events["first_value"] / events["prev_value"] - 1.0) * 100.0
    return events[["obs_date", "release_date", "actual"]]


def qoq_annualized_first_release(panel: pd.DataFrame, series_id: str = "GDPC1") -> pd.DataFrame:
    """First-print (advance-estimate) annualized quarterly growth.

    The prior quarter's level is taken from the SAME vintage as the first
    print, so the growth rate is exactly what was published on release day.
    """
    events = first_release_events(panel, series_id)
    rows = panel[panel["series_id"] == series_id].copy()
    rows["obs_date"] = pd.to_datetime(rows["obs_date"])
    rows["vintage_date"] = pd.to_datetime(rows["vintage_date"])
    by_vintage = rows.set_index(["vintage_date", "obs_date"])["value"]
    out = []
    for obs, release, value in zip(
        events["obs_date"], events["release_date"], events["first_value"], strict=True
    ):
        prior = obs - pd.DateOffset(months=3)
        try:
            prior_value = float(by_vintage.loc[(release, prior)])
        except KeyError:
            continue
        growth = ((value / prior_value) ** 4 - 1.0) * 100.0
        out.append({"obs_date": obs, "release_date": release, "actual": growth})
    require(bool(out), f"{series_id}: no quarters with prior-quarter level in the same vintage")
    return pd.DataFrame(out)


def _last_before(frame: pd.DataFrame, date_column: str, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Rows strictly before ``cutoff`` (release morning values are excluded -
    a nowcast dated the release day may already embed the release)."""
    return frame[frame[date_column] < cutoff]


def cleveland_residual_events(
    panel: pd.DataFrame, nowcasts: pd.DataFrame, actual_series_id: str, nowcast_series: str
) -> pd.DataFrame:
    """Actual first-release MoM minus the LAST pre-release Cleveland nowcast."""
    require(nowcast_series in CLEVELAND_SERIES, f"unknown Cleveland series {nowcast_series!r}")
    actuals = mom_percent_first_release(panel, actual_series_id)
    relevant = nowcasts[nowcasts["series"] == nowcast_series]
    require(not relevant.empty, f"no Cleveland nowcasts for series {nowcast_series!r}")
    out = []
    for obs, release, actual in zip(
        actuals["obs_date"], actuals["release_date"], actuals["actual"], strict=True
    ):
        candidates = _last_before(
            relevant[relevant["target_month"] == obs], "nowcast_date", release
        )
        if candidates.empty:
            continue
        last_nowcast = candidates.sort_values("nowcast_date").iloc[-1]
        out.append(
            {
                "obs_date": obs,
                "release_date": release,
                "actual": actual,
                "nowcast": float(last_nowcast["mom_percent"]),
                "nowcast_date": last_nowcast["nowcast_date"],
                "residual": actual - float(last_nowcast["mom_percent"]),
            }
        )
    require(bool(out), f"no overlapping months between {actual_series_id} releases and nowcasts")
    return pd.DataFrame(out)


def gdpnow_residual_events(panel: pd.DataFrame, gdpnow: pd.DataFrame) -> pd.DataFrame:
    """BEA advance-estimate growth minus the last pre-release GDPNow estimate."""
    actuals = qoq_annualized_first_release(panel, "GDPC1")
    out = []
    for obs, release, actual in zip(
        actuals["obs_date"], actuals["release_date"], actuals["actual"], strict=True
    ):
        candidates = _last_before(gdpnow[gdpnow["target_quarter"] == obs], "forecast_date", release)
        if candidates.empty:
            continue
        last_forecast = candidates.sort_values("forecast_date").iloc[-1]
        out.append(
            {
                "obs_date": obs,
                "release_date": release,
                "actual": actual,
                "nowcast": float(last_forecast["growth_annualized"]),
                "nowcast_date": last_forecast["forecast_date"],
                "residual": actual - float(last_forecast["growth_annualized"]),
            }
        )
    require(bool(out), "no overlapping quarters between GDP releases and GDPNow history")
    return pd.DataFrame(out)


def spf_residual_events(
    panel: pd.DataFrame, spf: pd.DataFrame, variable: str = "UNRATE"
) -> pd.DataFrame:
    """Realized quarterly average (of monthly first prints) minus prior SPF median."""
    monthly = first_release_events(panel, variable)
    monthly["quarter"] = monthly["obs_date"].dt.to_period("Q").dt.start_time
    grouped = monthly.groupby("quarter")
    forecasts = spf[spf["variable"] == variable]
    require(not forecasts.empty, f"no SPF rows for variable {variable!r}")
    out = []
    for quarter, group in grouped:
        if len(group) != 3:
            continue  # incomplete quarter - realized average undefined
        realized = float(group["first_value"].mean())
        event_release = group["release_date"].max()  # known once all 3 months printed
        candidates = _last_before(
            forecasts[forecasts["target_quarter"] == quarter], "release_date", event_release
        )
        if candidates.empty:
            continue
        survey = candidates.sort_values("release_date").iloc[-1]
        out.append(
            {
                "obs_date": quarter,
                "release_date": event_release,
                "actual": realized,
                "nowcast": float(survey["median"]),
                "nowcast_date": survey["release_date"],
                "residual": realized - float(survey["median"]),
            }
        )
    require(bool(out), f"no quarters with both realized {variable} and a prior SPF median")
    return pd.DataFrame(out)


def residual_panel(events: pd.DataFrame, feature_name: str) -> pd.DataFrame:
    """Residual events -> as-of panel rows: visible only once the actual's
    release is usable (same section 6 rule as every other vintage)."""
    require_columns(events, ["obs_date", "release_date", "residual"], feature_name)
    return pd.DataFrame(
        {
            "series_id": feature_name,
            "vintage_date": events["release_date"],
            "obs_date": events["obs_date"],
            "value": events["residual"].astype(float),
        }
    )


def gdpnow_panel(gdpnow: pd.DataFrame) -> pd.DataFrame:
    """GDPNow estimates as panel rows (published on forecast_date, date-only)."""
    return pd.DataFrame(
        {
            "series_id": "GDPNOW",
            "vintage_date": gdpnow["forecast_date"],
            "obs_date": gdpnow["target_quarter"],
            "value": gdpnow["growth_annualized"].astype(float),
        }
    )


# ---------------------------------------------------------------------------
# The feature builder.
# ---------------------------------------------------------------------------


def build_macro_features(
    forecasts: pd.DataFrame,
    panel: pd.DataFrame,
    cleveland: pd.DataFrame | None = None,
    gdpnow: pd.DataFrame | None = None,
    spf: pd.DataFrame | None = None,
    strict: bool = True,
    timestamp_column: str = "forecast_timestamp_et",
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Macro feature block for each forecast row, strictly point-in-time.

    Returns ``(features, availability_report)``. With ``strict=True`` any
    unavailable (feature, timestamp) raises; with ``strict=False`` it becomes
    an explicit NaN and the report says why - values are NEVER imputed,
    forward-filled, or silently substituted.
    """
    require_columns(forecasts, [timestamp_column], "forecasts")
    extended = panel
    report: dict[str, str] = {}

    def extend(events_frame: pd.DataFrame | None, name: str, reason: str) -> None:
        nonlocal extended
        if events_frame is None:
            report[name] = reason
        else:
            extended = pd.concat([extended, events_frame], ignore_index=True)

    extend(
        residual_panel(
            cleveland_residual_events(panel, cleveland, "CPILFESL", "core_cpi"),
            "core_cpi_nowcast_residual",
        )
        if cleveland is not None
        else None,
        "core_cpi_nowcast_residual",
        "Cleveland nowcast file not loaded",
    )
    extend(
        residual_panel(
            cleveland_residual_events(panel, cleveland, "PCEPI", "pce"),
            "pce_nowcast_residual",
        )
        if cleveland is not None
        else None,
        "pce_nowcast_residual",
        "Cleveland nowcast file not loaded",
    )
    extend(
        residual_panel(gdpnow_residual_events(panel, gdpnow), "gdpnow_residual")
        if gdpnow is not None
        else None,
        "gdpnow_residual",
        "GDPNow history file not loaded",
    )
    extend(
        gdpnow_panel(gdpnow) if gdpnow is not None else None,
        "gdpnow_latest",
        "GDPNow history file not loaded",
    )
    extend(
        residual_panel(spf_residual_events(panel, spf, "UNRATE"), "spf_unemployment_residual")
        if spf is not None
        else None,
        "spf_unemployment_residual",
        "SPF median file not loaded",
    )

    out = forecasts.copy()
    missing_counts: dict[str, int] = {}

    def compute(name: str, timestamp: dt.datetime) -> float:
        if name in FEATURE_SPECS:
            series_id, transform = FEATURE_SPECS[name]
            return transform(snapshot_asof(extended, series_id, timestamp))
        if name == "core_pce_minus_target":
            return yoy_percent(snapshot_asof(extended, "PCEPILFE", timestamp)) - TARGET_INFLATION
        if name == "unemployment_gap":
            unrate = _level(snapshot_asof(extended, "UNRATE", timestamp))
            nrou = _level(snapshot_asof(extended, "NROU", timestamp))
            return unrate - nrou
        if name in ("gdpnow_latest",):
            return latest_value_asof(extended, "GDPNOW", timestamp)[0]
        if name in RESIDUAL_FEATURES:
            return latest_value_asof(extended, name, timestamp)[0]
        raise ValidationError(f"unknown macro feature {name!r}")

    for name in ALL_MACRO_FEATURES:
        if name in report:  # input file missing - whole column explicitly absent
            out[name] = np.nan
            continue
        values = []
        for stamp in out[timestamp_column]:
            timestamp = pd.Timestamp(stamp).to_pydatetime()
            try:
                values.append(compute(name, timestamp))
            except ValidationError as error:
                if strict:
                    raise ValidationError(f"{name}: {error}") from error
                values.append(np.nan)
                missing_counts[name] = missing_counts.get(name, 0) + 1
        out[name] = values
    for name, count in missing_counts.items():
        report[name] = f"{count}/{len(out)} rows have no usable vintage (see log)"
        log.warning("%s: %d/%d rows unavailable point-in-time", name, count, len(out))
    return out, report


def main() -> int:
    setup_logging()
    require_file_exists(PANEL_PATH, "vintage panel (run: python -m src.data.fetch_alfred)")
    panel = pd.read_parquet(PANEL_PATH)
    events = pd.read_parquet(REPO_ROOT / "data" / "processed" / "fomc_event_table.parquet")

    def try_load(loader: Callable[[], pd.DataFrame], label: str) -> pd.DataFrame | None:
        try:
            return loader()
        except ValidationError as error:
            log.warning("%s unavailable: %s", label, error)
            return None

    cleveland = try_load(load_cleveland_nowcasts, "Cleveland nowcasts")
    gdpnow = try_load(load_gdpnow, "GDPNow history")
    spf = try_load(load_spf, "SPF medians")

    from src.utils.dates import forecast_timestamp_et

    scheduled = events[events["scheduled_flag"]]
    forecasts = pd.DataFrame(
        [
            {
                "meeting_id": meeting_id,
                "horizon": horizon,
                "forecast_timestamp_et": forecast_timestamp_et(
                    pd.Timestamp(meeting_id).date(), horizon
                ),
            }
            for meeting_id in scheduled["meeting_id"]
            for horizon in ("T-30d", "T-14d", "T-7d", "T-1d")
        ]
    )
    features, report = build_macro_features(
        forecasts, panel, cleveland=cleveland, gdpnow=gdpnow, spf=spf, strict=False
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(OUTPUT_PATH, index=False)
    print(
        f"macro features -> {OUTPUT_PATH.relative_to(REPO_ROOT)} "
        f"({len(features)} rows x {len(ALL_MACRO_FEATURES)} features)"
    )
    if report:
        print("\nAVAILABILITY REPORT (explicit gaps - nothing was imputed):")
        for name, reason in sorted(report.items()):
            print(f"  {name}: {reason}")
    coverage = features[list(ALL_MACRO_FEATURES)].notna().mean().sort_values()
    print("\ncoverage (share of rows with a point-in-time value):")
    print(coverage.to_string(float_format=lambda x: f"{x:.2%}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
