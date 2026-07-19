"""Build the scheduled-FOMC event table with target-range labels (plan sections 3, 4, 7.1).

Assembles ``data/processed/fomc_event_table.parquet`` with EXACTLY the plan
section 7.1 minimum columns, entirely OFFLINE from the artifacts produced by
``src/data/fetch_fomc_docs.py``:

* ``data/interim/fomc_meetings.json`` - parsed calendar records
* ``data/raw/fred_alfred/{DFEDTAR,DFEDTARU,DFEDTARL}.json`` - daily target
  rate / target-range bounds (the label source; policy rates are never
  revised, so plain FRED observations are appropriate - plan section 7.3's
  vintage rule governs macro *features*)

Label conventions (plan section 3):

* ``post_target_mid = (post_target_lower + post_target_upper) / 2`` is THE
  label; ``delta_mid_bp = 100 * (post_target_mid - pre_target_mid)``.
* Decisions before 2008-12-16 set a single target rate: ``lower == upper``.
  The 2008-12-16 transition to the 0-0.25% range moves the midpoint by
  -87.5 bp - the one delta in the sample that is not a 25 bp multiple
  (it is a 12.5 bp multiple; see ``validate_event_table``).
* Scheduled and emergency meetings are mutually exclusive; emergency rows are
  flagged and EXCLUDED from the primary sample (plan section 4, appendix only).

Pre/post bounds are read from the daily target series as-of the business day
before the announcement (pre) and four calendar days after (post - decisions
take effect the next business day). Every change in the target series must be
matched by a meeting row; an unmatched change fails validation loudly.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.dates import et_timestamp, prior_business_day
from src.utils.logging import get_logger, setup_logging
from src.utils.validation import (
    require,
    require_columns,
    require_file_exists,
    require_unique,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
INTERIM_PATH = REPO_ROOT / "data" / "interim" / "fomc_meetings.json"
RAW_FRED_DIR = REPO_ROOT / "data" / "raw" / "fred_alfred"
OUTPUT_PATH = REPO_ROOT / "data" / "processed" / "fomc_event_table.parquet"

SAMPLE_START_YEAR = 2008  # plan section 4
SAMPLE_END_YEAR = 2025  # latest complete year

#: Plan section 7.1 minimum columns - exactly these, in this order.
EVENT_TABLE_COLUMNS = [
    "meeting_id",
    "meeting_start_date",
    "meeting_end_date",
    "announcement_timestamp_et",
    "scheduled_flag",
    "emergency_flag",
    "sep_flag",
    "press_conference_flag",
    "pre_target_lower",
    "pre_target_upper",
    "pre_target_mid",
    "post_target_lower",
    "post_target_upper",
    "post_target_mid",
    "delta_mid_bp",
    "statement_url",
    "minutes_release_date",
    "projection_materials_url",
    "implementation_note_url",
]

#: The rate-changing unscheduled decisions in the 2008-2025 sample (plan
#: section 4: appendix only). Dates/times are documented public facts
#: (verified against the Fed's press releases and historical calendar pages);
#: the target moves themselves are cross-checked mechanically against the
#: FRED series in ``validate_event_table``. Minutes of these meetings were
#: released with the following scheduled meeting's minutes, so
#: ``minutes_release_date`` is left null for emergency rows.
EMERGENCY_DECISIONS: tuple[dict[str, str], ...] = (
    {
        "meeting_start_date": "2008-01-21",
        "meeting_end_date": "2008-01-21",
        "announcement_date": "2008-01-22",
        "announcement_time_et": "08:20",
        "statement_url": "https://www.federalreserve.gov/newsevents/press/monetary/20080122b.htm",
    },
    {
        "meeting_start_date": "2008-10-07",
        "meeting_end_date": "2008-10-07",
        "announcement_date": "2008-10-08",
        "announcement_time_et": "07:00",
        "statement_url": "https://www.federalreserve.gov/newsevents/press/monetary/20081008a.htm",
    },
    {
        "meeting_start_date": "2020-03-02",
        "meeting_end_date": "2020-03-02",
        "announcement_date": "2020-03-03",
        "announcement_time_et": "10:00",
        "statement_url": "https://www.federalreserve.gov/newsevents/pressreleases/monetary20200303a.htm",
    },
    {
        "meeting_start_date": "2020-03-15",
        "meeting_end_date": "2020-03-15",
        "announcement_date": "2020-03-15",
        "announcement_time_et": "17:00",
        "statement_url": "https://www.federalreserve.gov/newsevents/pressreleases/monetary20200315a.htm",
    },
)

log = get_logger("data.build_fomc_event_table")


def _series_frame(payload: dict[str, Any], series_id: str) -> pd.Series:
    """FRED observations JSON -> date-indexed float Series (missing '.' dropped)."""
    observations = payload.get("observations") or []
    require(bool(observations), f"{series_id}: no observations in raw JSON")
    frame = pd.DataFrame(observations)
    require_columns(frame, ["date", "value"], series_id)
    frame = frame[frame["value"] != "."]
    series = pd.Series(
        frame["value"].astype(float).to_numpy(),
        index=pd.to_datetime(frame["date"]),
        name=series_id,
    )
    return series.sort_index()


def load_policy_series(raw_dir: Path = RAW_FRED_DIR) -> pd.DataFrame:
    """Combine DFEDTAR (single target) and DFEDTARU/L (range) into lower/upper bounds."""
    payloads = {}
    for series_id in ("DFEDTAR", "DFEDTARU", "DFEDTARL"):
        path = require_file_exists(raw_dir / f"{series_id}.json", f"{series_id}.json")
        payloads[series_id] = json.loads(path.read_text(encoding="utf-8"))
    target = _series_frame(payloads["DFEDTAR"], "DFEDTAR")
    upper = _series_frame(payloads["DFEDTARU"], "DFEDTARU")
    lower = _series_frame(payloads["DFEDTARL"], "DFEDTARL")

    single_era = pd.DataFrame({"lower": target, "upper": target})
    range_era = pd.DataFrame({"lower": lower, "upper": upper}).dropna()
    require(
        single_era.index.max() < range_era.index.min(),
        "DFEDTAR and DFEDTARU/L eras overlap - unexpected series contents",
    )
    policy = pd.concat([single_era, range_era]).sort_index()
    require((policy["upper"] >= policy["lower"]).all(), "target upper < lower in policy series")
    return policy


def target_bounds_asof(policy: pd.DataFrame, day: dt.date) -> tuple[float, float]:
    """Target (lower, upper) in force on ``day`` (last observation at or before it)."""
    eligible = policy.loc[: pd.Timestamp(day)]
    require(
        not eligible.empty,
        f"no target-rate observation at or before {day} - series starts too late",
    )
    row = eligible.iloc[-1]
    return float(row["lower"]), float(row["upper"])


def scheduled_announcement_time(announcement_date: dt.date, press_conference: bool) -> dt.time:
    """Statement release time for scheduled meetings (three documented regimes).

    ~14:15 ET before April 2011 (and at non-press-conference meetings through
    2012); 12:30 ET at press-conference meetings April 2011 - December 2012;
    14:00 ET since March 2013 (see docs/data_dictionary.md).
    """
    if announcement_date >= dt.date(2013, 3, 1):
        return dt.time(14, 0)
    if press_conference and announcement_date >= dt.date(2011, 4, 1):
        return dt.time(12, 30)
    return dt.time(14, 15)


def _policy_change_dates(policy: pd.DataFrame) -> list[dt.date]:
    changed = (policy["lower"].diff().fillna(0) != 0) | (policy["upper"].diff().fillna(0) != 0)
    return [ts.date() for ts in policy.index[changed]]


def assemble_event_table(
    meetings: list[dict[str, Any]],
    policy: pd.DataFrame,
    start_year: int = SAMPLE_START_YEAR,
    end_year: int = SAMPLE_END_YEAR,
    emergencies: tuple[dict[str, str], ...] = EMERGENCY_DECISIONS,
    as_of: dt.date | None = None,
) -> pd.DataFrame:
    """Assemble the event table (plan section 7.1 columns) from parsed records.

    Pure function of its inputs - no network - so tests can drive it with
    synthetic fixtures. ``as_of`` (the build date; main passes today) makes
    the not-yet-held tail of the calendar skippable: this is a LABELED table
    of completed decisions, so future scheduled meetings are logged and left
    out rather than failing the statement-URL parse guard. Upcoming meetings
    are priced in notebooks by passing their calendar dates directly to
    ``market_probabilities`` (its ``announcements`` argument exists for this).
    """
    rows: list[dict[str, Any]] = []
    not_yet_held: list[str] = []

    for record in meetings:
        announcement = dt.date.fromisoformat(record["announcement_date"])
        if not (start_year <= announcement.year <= end_year):
            continue
        if as_of is not None and announcement > as_of:
            not_yet_held.append(announcement.isoformat())
            continue
        require(
            bool(record.get("statement_url")),
            f"scheduled meeting {announcement} has no statement URL - incomplete parse",
        )
        press_conference = bool(record["press_conference_flag"])
        rows.append(
            {
                "announcement_date": announcement,
                "meeting_start_date": dt.date.fromisoformat(record["meeting_start_date"]),
                "meeting_end_date": dt.date.fromisoformat(record["meeting_end_date"]),
                "announcement_time_et": scheduled_announcement_time(announcement, press_conference),
                "scheduled_flag": True,
                "emergency_flag": False,
                "sep_flag": bool(record["sep_flag"]),
                "press_conference_flag": press_conference,
                "statement_url": record["statement_url"],
                "minutes_release_date": record.get("minutes_release_date"),
                "projection_materials_url": record.get("projection_materials_url"),
                "implementation_note_url": record.get("implementation_note_url"),
            }
        )

    for decision in emergencies:
        announcement = dt.date.fromisoformat(decision["announcement_date"])
        if not (start_year <= announcement.year <= end_year):
            continue
        hour, minute = (int(part) for part in decision["announcement_time_et"].split(":"))
        rows.append(
            {
                "announcement_date": announcement,
                "meeting_start_date": dt.date.fromisoformat(decision["meeting_start_date"]),
                "meeting_end_date": dt.date.fromisoformat(decision["meeting_end_date"]),
                "announcement_time_et": dt.time(hour, minute),
                "scheduled_flag": False,
                "emergency_flag": True,
                "sep_flag": False,
                "press_conference_flag": False,
                "statement_url": decision["statement_url"],
                "minutes_release_date": None,
                "projection_materials_url": None,
                "implementation_note_url": None,
            }
        )

    if not_yet_held:
        log.info(
            "excluding %d not-yet-held scheduled meetings (no decision to label): %s",
            len(not_yet_held),
            not_yet_held,
        )
    require(bool(rows), f"no meetings in sample window {start_year}-{end_year}")
    rows.sort(key=lambda row: row["announcement_date"])

    records: list[dict[str, Any]] = []
    for row in rows:
        announcement = row["announcement_date"]
        pre_lower, pre_upper = target_bounds_asof(policy, prior_business_day(announcement))
        post_lower, post_upper = target_bounds_asof(policy, announcement + dt.timedelta(days=4))
        pre_mid = (pre_lower + pre_upper) / 2
        post_mid = (post_lower + post_upper) / 2
        minutes_release = row["minutes_release_date"]
        records.append(
            {
                "meeting_id": announcement.isoformat(),
                "meeting_start_date": pd.Timestamp(row["meeting_start_date"]),
                "meeting_end_date": pd.Timestamp(row["meeting_end_date"]),
                "announcement_timestamp_et": pd.Timestamp(
                    et_timestamp(announcement, row["announcement_time_et"])
                ),
                "scheduled_flag": row["scheduled_flag"],
                "emergency_flag": row["emergency_flag"],
                "sep_flag": row["sep_flag"],
                "press_conference_flag": row["press_conference_flag"],
                "pre_target_lower": pre_lower,
                "pre_target_upper": pre_upper,
                "pre_target_mid": pre_mid,
                "post_target_lower": post_lower,
                "post_target_upper": post_upper,
                "post_target_mid": post_mid,
                "delta_mid_bp": 100.0 * (post_mid - pre_mid),
                "statement_url": row["statement_url"],
                "minutes_release_date": (
                    pd.Timestamp(minutes_release) if minutes_release else pd.NaT
                ),
                "projection_materials_url": row["projection_materials_url"],
                "implementation_note_url": row["implementation_note_url"],
            }
        )

    frame = pd.DataFrame.from_records(records)[EVENT_TABLE_COLUMNS]
    return frame


def _is_multiple(values: pd.Series, quantum: float) -> pd.Series:
    return pd.Series(np.isclose(np.round(values / quantum) * quantum, values), index=values.index)


def validate_event_table(frame: pd.DataFrame, policy: pd.DataFrame | None = None) -> pd.DataFrame:
    """Fail loudly unless the event table satisfies the plan's label invariants."""
    require(
        list(frame.columns) == EVENT_TABLE_COLUMNS,
        f"columns must be exactly the plan section 7.1 set; got {list(frame.columns)}",
    )
    require_unique(frame, ["meeting_id"], "event table")
    require(len(frame) > 0, "event table is empty")

    for side in ("pre", "post"):
        lower, upper, mid = (frame[f"{side}_target_{part}"] for part in ("lower", "upper", "mid"))
        require((upper >= lower).all(), f"{side}: target upper < lower")
        require(
            bool(np.isclose(mid, (lower + upper) / 2).all()),
            f"{side}_target_mid is not the midpoint of the bounds",
        )
        width = upper - lower
        width_ok = np.isclose(width, 0.0) | np.isclose(width, 0.25)
        require(
            bool(width_ok.all()),
            f"{side}: target-range width is neither 0 (single target) nor 25 bp",
        )

    implied_delta = 100.0 * (frame["post_target_mid"] - frame["pre_target_mid"])
    require(
        bool(np.isclose(frame["delta_mid_bp"], implied_delta).all()),
        "delta_mid_bp does not equal 100 * (post_target_mid - pre_target_mid)",
    )

    exactly_one = frame["scheduled_flag"] ^ frame["emergency_flag"]
    require(
        bool(exactly_one.all()),
        "each meeting must be exactly one of scheduled or emergency",
    )

    # Midpoints move in 25 bp increments (plan section 3) - except at a
    # single-target -> range regime transition (2008-12-16: -87.5 bp), where
    # the increment is a 12.5 bp multiple.
    single_pre = np.isclose(frame["pre_target_upper"], frame["pre_target_lower"])
    single_post = np.isclose(frame["post_target_upper"], frame["post_target_lower"])
    transition = pd.Series(single_pre != single_post, index=frame.index)
    ok_regular = _is_multiple(frame.loc[~transition, "delta_mid_bp"], 25.0)
    require(
        bool(ok_regular.all()),
        "delta_mid_bp not a 25 bp multiple outside regime transitions: "
        f"{frame.loc[~transition].loc[~ok_regular, 'meeting_id'].tolist()}",
    )
    ok_transition = _is_multiple(frame.loc[transition, "delta_mid_bp"], 12.5)
    require(
        bool(ok_transition.all()),
        "regime-transition delta_mid_bp not a 12.5 bp multiple: "
        f"{frame.loc[transition].loc[~ok_transition, 'meeting_id'].tolist()}",
    )

    ordered = frame.sort_values("announcement_timestamp_et").reset_index(drop=True)
    require(
        bool(ordered["announcement_timestamp_et"].is_monotonic_increasing),
        "announcement timestamps are not increasing",
    )
    chained = np.isclose(
        ordered["pre_target_mid"].to_numpy()[1:], ordered["post_target_mid"].to_numpy()[:-1]
    )
    require(
        bool(chained.all()),
        "pre_target_mid does not chain from the prior meeting's post_target_mid at: "
        f"{ordered.loc[1:, 'meeting_id'].to_numpy()[~chained].tolist()}",
    )

    if policy is not None:
        announcements = {dt.date.fromisoformat(mid) for mid in frame["meeting_id"]}
        # Window = the full sample YEARS, not just [first, last] meeting date:
        # a change after the final meeting of a sample year must still be
        # explained by some meeting row.
        years = [announcement.year for announcement in announcements]
        window_start = dt.date(min(years), 1, 1)
        window_end = dt.date(max(years), 12, 31)
        unmatched = [
            change.isoformat()
            for change in _policy_change_dates(policy)
            if window_start <= change <= window_end
            and not any(0 <= (change - ann).days <= 3 for ann in announcements)
        ]
        require(
            not unmatched,
            f"target-rate changes with no matching meeting row: {unmatched} - "
            "an emergency decision is missing from EMERGENCY_DECISIONS",
        )

    return frame


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--end-year",
        type=int,
        default=SAMPLE_END_YEAR,
        help=(
            "last meeting year to include (default: the primary-sample end, "
            f"{SAMPLE_END_YEAR}). Pass the current year to extend the table for "
            "replication validation against live CME FedWatch numbers (plan "
            "section 26); the PRIMARY SAMPLE stays 2008-"
            f"{SAMPLE_END_YEAR} - evaluation folds in configs/evaluation.yaml "
            "never read beyond it."
        ),
    )
    args = parser.parse_args()

    setup_logging()
    interim = json.loads(
        require_file_exists(INTERIM_PATH, "data/interim/fomc_meetings.json").read_text(
            encoding="utf-8"
        )
    )
    policy = load_policy_series()
    frame = assemble_event_table(
        interim["meetings"], policy, end_year=args.end_year, as_of=dt.date.today()
    )
    validate_event_table(frame, policy)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OUTPUT_PATH, index=False)

    scheduled = int(frame["scheduled_flag"].sum())
    emergency = int(frame["emergency_flag"].sum())
    log.info(
        "wrote %s: %d meetings (%d scheduled primary sample, %d emergency appendix)",
        OUTPUT_PATH,
        len(frame),
        scheduled,
        emergency,
    )
    print(
        f"{len(frame)} meetings ({scheduled} scheduled, {emergency} emergency) "
        f"-> {OUTPUT_PATH.relative_to(REPO_ROOT)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
