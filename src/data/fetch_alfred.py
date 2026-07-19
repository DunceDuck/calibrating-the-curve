"""Runnable entrypoint: fetch the point-in-time macro vintage panel (plan section 7.3).

Pulls every configured series through :class:`src.data.alfred_client.AlfredClient`
using ``vintage_dates`` - the data exactly as it existed on each historical
release date - and writes the tidy long panel

    data/interim/alfred_vintage_panel.parquet
    columns: series_id, vintage_date, obs_date, value, source

Two source classes (configs/data_sources.yaml, ``sources.alfred``):

* ``alfred_vintage`` - revision-prone series (CPI, PCE, payrolls, claims,
  GDP, NFCI, ...): one row per (vintage, observation) so the as-of join can
  reconstruct exactly what was known at any timestamp.
* ``append_only_latest`` - market-price series (yields, breakevens) that are
  never revised: the latest series with ``vintage_date = obs_date``, i.e.
  each value "released" on its own date and - per the section 6 conservative
  rule - usable the NEXT business day.

Per-series results are cached under data/raw/fred_alfred/vintages/ so reruns
only fetch what is missing. Requires FRED_API_KEY (fails loudly without it).
Run manually from the repo root (network; never in tests/CI):

    python -m src.data.fetch_alfred
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import yaml

from src.data.alfred_client import MAX_VINTAGES_PER_REQUEST, AlfredClient
from src.utils.logging import get_logger, setup_logging
from src.utils.validation import require, require_file_exists

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "data_sources.yaml"
CACHE_DIR = REPO_ROOT / "data" / "raw" / "fred_alfred" / "vintages"
PANEL_PATH = REPO_ROOT / "data" / "interim" / "alfred_vintage_panel.parquet"

#: First vintage of interest: sample start 2008 minus a buffer for trailing
#: features at the earliest forecast timestamps.
VINTAGE_START = dt.date(2007, 6, 1)
#: Observation history fetched per vintage chunk - enough for level, 3m/6m/12m
#: momentum, and year-over-year transforms at any forecast date.
OBSERVATION_LOOKBACK_DAYS = 4 * 366

#: Market-price series that are never revised (append-only): using the latest
#: series is point-in-time-safe for them, with next-business-day availability.
APPEND_ONLY_SERIES = ("T10Y2Y", "BAA10YM", "T5YIE", "T10YIE")

log = get_logger("data.fetch_alfred")


def configured_series() -> tuple[list[str], list[str]]:
    """(revision_prone, append_only) series ids from configs/data_sources.yaml.

    ``policy_rates`` are excluded here: they are fetched by
    src.data.fetch_fomc_docs (never revised, label/benchmark layer).
    """
    config = yaml.safe_load(require_file_exists(CONFIG_PATH).read_text(encoding="utf-8"))
    alfred = config["sources"]["alfred"]
    groups: dict[str, list[str]] = alfred["series"]
    revision_prone: list[str] = []
    append_only: list[str] = []
    for group, series_list in groups.items():
        if group == "policy_rates":
            continue
        for series_id in series_list:
            if series_id in APPEND_ONLY_SERIES:
                append_only.append(series_id)
            else:
                revision_prone.append(series_id)
    require(bool(revision_prone), "no revision-prone series configured under sources.alfred")
    return revision_prone, append_only


def _chunks(items: list[dt.date], size: int) -> list[list[dt.date]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def fetch_vintage_series(client: AlfredClient, series_id: str) -> pd.DataFrame:
    """All vintages of one revision-prone series since VINTAGE_START (cached)."""
    cache = CACHE_DIR / f"{series_id}.parquet"
    if cache.exists():
        log.info("%s: using cached vintages (%s)", series_id, cache.name)
        return pd.read_parquet(cache)
    vintages = client.vintage_dates(series_id, start=VINTAGE_START)
    require(
        bool(vintages),
        f"{series_id}: no ALFRED vintages on/after {VINTAGE_START} - cannot build "
        "point-in-time features for this series",
    )
    log.info("%s: fetching %d vintages", series_id, len(vintages))
    frames = []
    for chunk in _chunks(vintages, MAX_VINTAGES_PER_REQUEST):
        observation_start = min(chunk) - dt.timedelta(days=OBSERVATION_LOOKBACK_DAYS)
        frames.append(client.observations_multi_vintage(series_id, chunk, observation_start))
    panel = pd.concat(frames, ignore_index=True)
    panel["source"] = "alfred_vintage"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(cache, index=False)
    return panel


def fetch_append_only_series(client: AlfredClient, series_id: str) -> pd.DataFrame:
    """Latest series for an append-only market series, vintage_date = obs_date."""
    cache = CACHE_DIR / f"{series_id}.parquet"
    if cache.exists():
        log.info("%s: using cached series (%s)", series_id, cache.name)
        return pd.read_parquet(cache)
    latest = client.latest_observations(
        series_id, observation_start=VINTAGE_START - dt.timedelta(days=OBSERVATION_LOOKBACK_DAYS)
    )
    panel = pd.DataFrame(
        {
            "series_id": series_id,
            "vintage_date": latest["obs_date"],  # released on its own date (append-only)
            "obs_date": latest["obs_date"],
            "value": latest["value"],
            "source": "append_only_latest",
        }
    )
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(cache, index=False)
    return panel


#: SEP fed-funds projections on ALFRED: each vintage date IS an SEP release.
#: Medians exist from June 2015 (the Fed published no median before that);
#: earlier meetings simply have no rows - reported downstream, never proxied.
SEP_SERIES: dict[str, str | None] = {"FEDTARMD": None, "FEDTARMDLR": "longer_run"}
SEP_OUTPUT = REPO_ROOT / "data" / "raw" / "sep" / "sep_projections.csv"


def sep_rows(
    panels: dict[str, pd.DataFrame], announcement_timestamps: dict[str, object]
) -> pd.DataFrame:
    """Pure normalization: ALFRED SEP vintage panels -> the sep_projections
    contract (offline-testable). ``p25_rate``/``p75_rate`` stay NaN: the
    published series carry medians, not dot-level quartiles - the dispersion
    feature remains honestly missing until dot distributions are assembled
    from the projection materials."""
    rows = []
    for series_id, fixed_target in SEP_SERIES.items():
        for record in panels[series_id].itertuples(index=False):
            release = pd.Timestamp(record.vintage_date).date().isoformat()
            target = fixed_target or str(pd.Timestamp(record.obs_date).year)
            rows.append(
                {
                    "release_date": release,
                    "target_year": target,
                    "median_rate": float(record.value),
                    "p25_rate": float("nan"),
                    "p75_rate": float("nan"),
                    "release_timestamp_et": announcement_timestamps.get(release),
                }
            )
    frame = (
        pd.DataFrame(rows)
        .dropna(subset=["median_rate"])
        .sort_values(["release_date", "target_year"])
        .drop_duplicates(["release_date", "target_year"], keep="last")
        .reset_index(drop=True)
    )
    require(not frame.empty, "no SEP median observations came back from ALFRED")
    return frame


def fetch_sep_projections(client: AlfredClient) -> pd.DataFrame:
    """Fetch the SEP fed-funds medians (vintaged) and write the loader CSV."""
    panels = {series_id: fetch_vintage_series(client, series_id) for series_id in SEP_SERIES}
    timestamps: dict[str, object] = {}
    events_path = REPO_ROOT / "data" / "processed" / "fomc_event_table.parquet"
    if events_path.exists():
        events = pd.read_parquet(events_path)
        sep_meetings = events[events["sep_flag"]]
        timestamps = {
            str(meeting): timestamp
            for meeting, timestamp in zip(
                sep_meetings["meeting_id"], sep_meetings["announcement_timestamp_et"], strict=True
            )
        }
    frame = sep_rows(panels, timestamps)
    matched = int(frame["release_timestamp_et"].notna().sum())
    log.info(
        "SEP projections: %d rows, %d SEP releases, %d with exact announcement "
        "timestamps (rest use the conservative next-business-day rule)",
        len(frame),
        frame["release_date"].nunique(),
        matched,
    )
    SEP_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(SEP_OUTPUT, index=False)
    return frame


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sep",
        action="store_true",
        help=(
            "fetch the SEP fed-funds median projections (ALFRED FEDTARMD/"
            "FEDTARMDLR vintages) and write data/raw/sep/sep_projections.csv, "
            "then exit"
        ),
    )
    args = parser.parse_args()
    setup_logging()
    if args.sep:
        frame = fetch_sep_projections(AlfredClient())
        print(
            f"{len(frame)} rows ({frame['release_date'].nunique()} SEP releases) "
            f"-> {SEP_OUTPUT.relative_to(REPO_ROOT)}"
        )
        return 0
    revision_prone, append_only = configured_series()
    client = AlfredClient()  # fails loudly here if FRED_API_KEY is missing
    panels: list[pd.DataFrame] = []
    for series_id in revision_prone:
        panels.append(fetch_vintage_series(client, series_id))
    for series_id in append_only:
        panels.append(fetch_append_only_series(client, series_id))
    panel = pd.concat(panels, ignore_index=True)
    require(not panel.empty, "assembled vintage panel is empty")
    panel["vintage_date"] = pd.to_datetime(panel["vintage_date"])
    panel["obs_date"] = pd.to_datetime(panel["obs_date"])
    PANEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(PANEL_PATH, index=False)

    summary = (
        panel.groupby(["series_id", "source"])
        .agg(
            vintages=("vintage_date", "nunique"),
            first_vintage=("vintage_date", "min"),
            last_vintage=("vintage_date", "max"),
            rows=("value", "size"),
        )
        .sort_index()
    )
    log.info("wrote %s (%d rows)", PANEL_PATH, len(panel))
    print(summary.to_string())
    print(f"\npanel -> {PANEL_PATH.relative_to(REPO_ROOT)} ({len(panel):,} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
