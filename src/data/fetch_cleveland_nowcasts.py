"""Reconstruct the Cleveland Fed inflation-nowcast history from the Internet Archive.

The Cleveland Fed's inflation-nowcasting page (plan section 7.4) publishes only
the CURRENT quarter; there is no official historical archive, and the
third-party databases that carry one are paywalled. But the page's underlying
chart-data endpoints have been captured by the Wayback Machine for years:

* ``.../inflationnowcasting/nowcast-monthly.csv`` - the modern format
  (``Month,CPI,Core CPI,PCE,Core PCE,Updated``); clean and precise.
* ``.../inflationnowcasting/nowcast_month.json`` - the older FusionCharts feed;
  parsed best-effort, and any capture that does not validate is SKIPPED and
  reported (never guessed).

Each capture is a point-in-time snapshot, so the union of captures reconstructs
the daily nowcast record wherever the archive has coverage. Coverage is
therefore PARTIAL and starts only when the archive's captures begin (~2022);
months without a usable pre-release capture simply have no residual - reported
downstream, never fabricated.

Output (the loader contract in src.features.macro_features.load_cleveland_nowcasts):

    data/raw/nowcasts/cleveland_inflation_nowcasts.csv
    columns: series,target_month,nowcast_date,mom_percent
    series in {cpi, core_cpi, pce, core_pce}

Run manually from the repo root (network; never in tests/CI):

    python -m src.data.fetch_cleveland_nowcasts

Raw captures are cached under data/raw/nowcasts/cleveland_raw/ so re-runs only
download what is missing (resumable, like the ZQ fetcher).
"""

from __future__ import annotations

import datetime as dt
import io
import json
import time
from pathlib import Path

import pandas as pd

from src.utils.logging import get_logger, setup_logging
from src.utils.validation import ValidationError, require

REPO_ROOT = Path(__file__).resolve().parents[2]
NOWCAST_DIR = REPO_ROOT / "data" / "raw" / "nowcasts"
CACHE_DIR = NOWCAST_DIR / "cleveland_raw"
OUTPUT_PATH = NOWCAST_DIR / "cleveland_inflation_nowcasts.csv"

CDX_URL = "https://web.archive.org/cdx/search/cdx"
WAYBACK_RAW = "https://web.archive.org/web/{timestamp}id_/{original}"
#: Chart-data endpoints (CDX prefix queries; case/query-string variants included).
ENDPOINTS = (
    "clevelandfed.org/-/media/files/webcharts/inflationnowcasting/nowcast-monthly.csv",
    "clevelandfed.org/-/media/files/webcharts/inflationnowcasting/nowcast_month.json",
)
#: CSV column header -> our series label.
CSV_SERIES = {"CPI": "cpi", "Core CPI": "core_cpi", "PCE": "pce", "Core PCE": "core_pce"}
#: JSON FusionCharts series name -> our series label.
JSON_SERIES = {
    "CPI Inflation": "cpi",
    "Core CPI Inflation": "core_cpi",
    "PCE Inflation": "pce",
    "Core PCE Inflation": "core_pce",
}
MONTH_ABBR = {
    m: i
    for i, m in enumerate(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        start=1,
    )
}
POLITE_DELAY_SECONDS = 0.5
COLUMNS = ["series", "target_month", "nowcast_date", "mom_percent"]

log = get_logger("data.fetch_cleveland_nowcasts")


def _resolve_publish_date(month: int, day: int, capture: dt.date) -> dt.date:
    """Resolve a bare MM/DD publish stamp to a full date using the capture date.

    A nowcast is published on or before the capture, so choose the latest
    ``MM/DD`` in ``{capture.year, capture.year-1}`` that is not after the
    capture - conservative (never claims earlier availability than real)."""
    candidates = []
    for year in (capture.year, capture.year - 1):
        try:
            candidate = dt.date(year, month, day)
        except ValueError:
            continue
        if candidate <= capture:
            candidates.append(candidate)
    return max(candidates) if candidates else capture


def parse_nowcast_csv(text: str, capture: dt.date) -> list[dict]:
    """Rows from a ``nowcast-monthly.csv`` capture. ``nowcast_date`` comes from
    the row's own ``Updated`` stamp (resolved against the capture); the target
    month from the ``Month`` column."""
    frame = pd.read_csv(io.StringIO(text))
    require(
        "Month" in frame.columns and "Updated" in frame.columns,
        "nowcast CSV missing Month/Updated columns",
    )
    present = {header: series for header, series in CSV_SERIES.items() if header in frame.columns}
    rows: list[dict] = []
    for row in frame.to_dict("records"):  # dict access - column names carry spaces
        target = pd.to_datetime(row["Month"], errors="coerce")
        if pd.isna(target):
            continue
        updated = str(row["Updated"]).strip()
        try:
            month_str, day_str = updated.split("/")[:2]
            nowcast_date = _resolve_publish_date(int(month_str), int(day_str), capture)
        except (ValueError, IndexError):
            nowcast_date = capture
        for header, series in present.items():
            value = row[header]
            if value is None or pd.isna(value):
                continue
            rows.append(
                {
                    "series": series,
                    "target_month": target.to_period("M").start_time.date().isoformat(),
                    "nowcast_date": nowcast_date.isoformat(),
                    "mom_percent": float(value),
                }
            )
    return rows


#: A capture legitimately tracks month M only while M's nowcast is live -
#: roughly from the month before M through M's mid-next-month data release.
#: Captures pointing outside this window are stale CDN artifacts (an old chart
#: served long after its month) and are rejected, not misattributed.
TARGET_MAX_FUTURE_DAYS = 35
TARGET_MAX_PAST_DAYS = 80


def _target_month_from_vline(categories: list[dict], capture: dt.date) -> dt.date | None:
    """Target month from a FusionCharts vline label like 'PCE Jul' / 'CPI Aug'.

    Only a month whose start falls within the live nowcast window around the
    capture date is accepted; the closest such candidate wins. This discards
    stale captures whose embedded chart is months out of date."""
    best: dt.date | None = None
    for entry in categories:
        label = str(entry.get("label", ""))
        for token in label.replace(",", " ").split():
            if token[:3] not in MONTH_ABBR:
                continue
            month = MONTH_ABBR[token[:3]]
            for year in (capture.year - 1, capture.year, capture.year + 1):
                start = dt.date(year, month, 1)
                gap = (capture - start).days
                if -TARGET_MAX_FUTURE_DAYS <= gap <= TARGET_MAX_PAST_DAYS and (
                    best is None or abs(gap) < abs((capture - best).days)
                ):
                    best = start
    return best


def parse_nowcast_json(text: str, capture: dt.date) -> list[dict]:
    """Best-effort rows from a legacy ``nowcast_month.json`` capture.

    Returns ``[]`` (skip, not fail) for stale/degenerate templates: a capture
    whose embedded ``_comment`` date is not near the capture date, or that
    yields no month/value, contributes nothing rather than a wrong number."""
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return []
    chart = payload[0] if isinstance(payload, list) and payload else payload
    if not isinstance(chart, dict) or "dataset" not in chart:
        return []
    comment = str(chart.get("chart", {}).get("_comment", ""))
    stamp = pd.to_datetime(comment, errors="coerce")
    if pd.isna(stamp) or abs((stamp.date() - capture).days) > 400:
        return []  # stale template (its content date is far from the capture)
    categories = chart.get("categories", [{}])[0].get("category", [])
    target = _target_month_from_vline(categories, capture)
    if target is None:
        return []
    rows: list[dict] = []
    for series in chart["dataset"]:
        label = JSON_SERIES.get(str(series.get("seriesname", "")))
        if label is None:
            continue
        values = [
            point.get("value")
            for point in series.get("data", [])
            if point.get("value") not in ("", None)
        ]
        if not values:
            continue
        rows.append(
            {
                "series": label,
                "target_month": target.isoformat(),
                "nowcast_date": capture.isoformat(),
                "mom_percent": float(values[-1]),  # latest nowcast as of the capture
            }
        )
    return rows


def wayback_captures(session, endpoint: str) -> list[tuple[str, str]]:
    """(timestamp, original_url) for each distinct capture of ``endpoint``."""
    response = session.get(
        CDX_URL,
        params={
            "url": endpoint,
            "matchType": "prefix",
            "collapse": "digest",  # drop byte-identical re-captures
            "filter": "statuscode:200",
            "fl": "timestamp,original",
            "output": "json",
        },
        timeout=(5, 60),
    )
    response.raise_for_status()
    rows = response.json()
    return [(row[0], row[1]) for row in rows[1:]] if rows else []  # row 0 = header


def _download_capture(session, timestamp: str, original: str) -> str:
    cache_path = CACHE_DIR / f"{timestamp}_{original.rsplit('/', 1)[-1].split('?')[0]}"
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8", errors="replace")
    response = session.get(
        WAYBACK_RAW.format(timestamp=timestamp, original=original), timeout=(5, 60)
    )
    response.raise_for_status()
    text = response.text
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(text, encoding="utf-8")
    time.sleep(POLITE_DELAY_SECONDS)
    return text


def reconstruct(session=None) -> pd.DataFrame:
    """Reconstruct the nowcast history from all archived captures; write the CSV."""
    if session is None:
        import requests

        session = requests.Session()
    all_rows: list[dict] = []
    skipped = 0
    for endpoint in ENDPOINTS:
        is_csv = endpoint.endswith(".csv")
        captures = wayback_captures(session, endpoint)
        log.info("%s: %d archived captures", endpoint.rsplit("/", 1)[-1], len(captures))
        for timestamp, original in captures:
            capture_date = dt.datetime.strptime(timestamp[:8], "%Y%m%d").date()
            try:
                text = _download_capture(session, timestamp, original)
                rows = (
                    parse_nowcast_csv(text, capture_date)
                    if is_csv
                    else parse_nowcast_json(text, capture_date)
                )
            except (ValidationError, ValueError, OSError) as error:
                log.warning("capture %s skipped: %s", timestamp, error)
                rows = []
            if rows:
                all_rows.extend(rows)
            else:
                skipped += 1
    require(
        bool(all_rows),
        "no usable Cleveland nowcast captures recovered from the Wayback Machine",
    )
    frame = (
        pd.DataFrame(all_rows, columns=COLUMNS)
        .drop_duplicates(["series", "target_month", "nowcast_date"], keep="last")
        .sort_values(["series", "target_month", "nowcast_date"])
        .reset_index(drop=True)
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT_PATH, index=False)
    log.info(
        "reconstructed %d nowcast rows (%d captures contributed nothing); "
        "target months %s..%s -> %s",
        len(frame),
        skipped,
        frame["target_month"].min(),
        frame["target_month"].max(),
        OUTPUT_PATH.name,
    )
    return frame


def main() -> int:
    setup_logging()
    frame = reconstruct()
    per_series = frame.groupby("series")["target_month"].agg(["nunique", "min", "max"])
    print(per_series.to_string())
    print(f"\n{len(frame)} rows -> {OUTPUT_PATH.relative_to(REPO_ROOT)}")
    print("Partial coverage by design (archive captures begin ~2022); earlier")
    print("months have no residual and are reported, never fabricated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
