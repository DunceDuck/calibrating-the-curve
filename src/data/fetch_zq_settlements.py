"""Fetch contract-level 30-Day Fed Funds (ZQ) settlements BY CONTRACT MONTH (plan section 7.2).

Provider: **Databento** (GLBX.MDP3, ``statistics`` schema - official CME
settlement prices), one of the Phase 0 candidates in
configs/data_sources.yaml. Requirements, both of which FAIL LOUDLY when
absent - this module never falls back to substitute data:

* ``DATABENTO_API_KEY`` in the environment / ``.env`` (usage-billed account);
* the official client:  ``pip install -e ".[zq]"``.

Continuous front-month series (e.g. Yahoo Finance ``ZQ=F``) are DELIBERATELY
unsupported. The plan's data-access rule (section 7.2) requires true
per-contract settlements; a continuous splice is a disallowed shortcut and no
code path here will ever produce one.

Coverage note: GLBX.MDP3 begins June 2010. The extended 2008-2009 sample
needs CME DataMine (or equivalent licensed) files converted by hand into the
same on-disk format below; this script prints that gap explicitly rather than
papering over it.

On-disk format - one CSV per contract month, licensed data, NEVER committed
(``data/raw/**`` is gitignored):

    data/raw/zq_settlements/ZQ_{YYYY}-{MM}.csv    columns: date,settle

``load_zq_settlements()`` / ``available_contracts()`` are the offline readers
used by the validation notebook and the FedWatch replication.

Run manually from the repo root (network + paid credentials; never in CI):

    python -m src.data.fetch_zq_settlements

The pull runs in ~yearly slices, each cached under
``data/raw/zq_settlements/.chunk_cache/`` as soon as it streams - a re-run
after a mid-stream failure resumes from the failed slice instead of
re-streaming (and re-paying for) the finished ones.
"""

from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

import pandas as pd

from src.market.zq_contract_mapping import file_stem, is_zq_outright_symbol, parse_globex_symbol
from src.utils.logging import get_logger, setup_logging
from src.utils.validation import (
    ValidationError,
    require,
    require_columns,
    require_env,
)

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except ImportError:
    pass

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw" / "zq_settlements"

DATASET = "GLBX.MDP3"
DATASET_START = dt.date(2010, 6, 6)  # Databento GLBX.MDP3 coverage begins here
SAMPLE_START = dt.date(2008, 1, 1)  # plan section 4 extended sample
#: Databento statistics-schema stat_type for official settlement prices.
SETTLEMENT_STAT_TYPE = 3

#: Fetch in ~yearly slices: a broken stream loses one slice, not 16 years.
CHUNK_DAYS = 366
#: Attempts per slice before giving up (transient stream drops are common on
#: long pulls); waits between attempts, in seconds.
MAX_ATTEMPTS = 3
RETRY_WAITS_S = (5, 30)
#: Each successfully streamed slice is cached here (inside the gitignored raw
#: dir) so a re-run after a failure RESUMES instead of re-buying the stream.
CHUNK_CACHE_DIRNAME = ".chunk_cache"

log = get_logger("data.fetch_zq_settlements")


def _settlement_frame_from_databento(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize a Databento statistics dataframe to [contract_year, contract_month, date, settle].

    Pure so it can be unit-tested offline. Expects columns ``symbol``,
    ``stat_type``, ``price`` and a tz-aware datetime index or ``ts_event``
    column (the shape produced by ``DBNStore.to_df()``).
    """
    frame = raw.reset_index()
    require_columns(frame, ["symbol", "stat_type", "price"], "databento statistics frame")
    ts_column = next((c for c in ("ts_event", "ts_recv", "index") if c in frame.columns), None)
    require(
        ts_column is not None,
        "databento statistics frame has no ts_event/ts_recv timestamp column",
    )
    settlements = frame[frame["stat_type"] == SETTLEMENT_STAT_TYPE].copy()
    require(
        not settlements.empty,
        "no settlement-price records (stat_type==3) in the Databento response",
    )

    # Parent-symbol requests (ZQ.FUT) return the whole family, including
    # calendar SPREADS (e.g. 'ZQM0-ZQQ0'). Only outright contracts belong in
    # the settlement files - exclude the rest loudly, never silently.
    outright = settlements["symbol"].astype(str).map(is_zq_outright_symbol)
    if not bool(outright.all()):
        skipped = settlements.loc[~outright, "symbol"].astype(str)
        log.info(
            "excluding %d non-outright ZQ records (%d instruments, e.g. %s) - "
            "calendar spreads are not outright settlements",
            int((~outright).sum()),
            skipped.nunique(),
            sorted(skipped.unique())[:4],
        )
        settlements = settlements[outright].copy()
    require(
        not settlements.empty,
        "only non-outright ZQ instruments (spreads) in the Databento response",
    )

    # Deep-deferred contract months (listed years out, no open interest) carry
    # PLACEHOLDER settlements of 0 in the feed - not prices. Drop them loudly
    # BEFORE symbol parsing: a 0-settle is meaningless (implied rate 100%),
    # and a 5-years-out single-digit-year symbol (e.g. ZQU0 seen in 2025)
    # would otherwise resolve to the wrong decade and corrupt a real file.
    placeholder = settlements["price"].isna() | (settlements["price"] <= 0)
    if bool(placeholder.any()):
        dropped = settlements.loc[placeholder, "symbol"].astype(str)
        log.info(
            "excluding %d placeholder settlements (price<=0/NaN) on %d deep-deferred "
            "contracts, e.g. %s - deferred months with no open interest settle at 0 "
            "in the feed; these are not prices",
            int(placeholder.sum()),
            dropped.nunique(),
            sorted(dropped.unique())[:4],
        )
        settlements = settlements[~placeholder].copy()
    require(
        not settlements.empty,
        "every settlement record in the Databento response is a placeholder (price<=0)",
    )

    # Dissemination time (ts_event/ts_recv) orders re-broadcasts; it is NOT
    # the trading date - settlements are re-broadcast at session opens
    # (evenings, including Sundays). The statistics schema's ``ts_ref`` is the
    # session-open reference of the trade date the statistic applies to
    # (17:00-19:00 CT on the PRIOR calendar evening), so the trade date is the
    # next Central calendar day. Verified empirically on the full 2010-2026
    # pull; the hour check below fails loudly if that shape ever changes.
    central = pd.to_datetime(settlements[ts_column], utc=True).dt.tz_convert("America/Chicago")
    if "ts_ref" in settlements.columns and bool(settlements["ts_ref"].notna().all()):
        ref_central = pd.to_datetime(settlements["ts_ref"], utc=True).dt.tz_convert(
            "America/Chicago"
        )
        require(
            bool((ref_central.dt.hour >= 16).all()),
            "ts_ref no longer looks like a session-open timestamp (hour < 16 CT) - "
            "re-verify the trade-date rule before trusting settlement dates",
        )
        settlements["date"] = (ref_central + pd.Timedelta(days=1)).dt.date
    else:
        # Fixture/legacy path (no ts_ref): the Central calendar date of the
        # record itself. Only correct for records disseminated on their own
        # trade date - real Databento pulls always carry ts_ref.
        settlements["date"] = central.dt.date

    resolved = [
        parse_globex_symbol(symbol, timestamp.year)
        for symbol, timestamp in zip(settlements["symbol"], central, strict=True)
    ]
    settlements["contract_year"] = [year for year, _ in resolved]
    settlements["contract_month"] = [month for _, month in resolved]

    settlements["settle"] = settlements["price"].astype(float)
    # If a fixed-precision integer price slipped through un-scaled, the
    # plausibility check below fails loudly rather than storing garbage.
    out_of_range = ~settlements["settle"].between(85.0, 101.0)
    require(
        not bool(out_of_range.any()),
        "settlement prices outside the plausible ZQ range [85, 101] - "
        f"examples: {settlements.loc[out_of_range, 'settle'].head().tolist()} "
        "(price scaling from the Databento client looks wrong)",
    )

    # Keep the LAST settlement record per contract-date (preliminary prints
    # are superseded by the final settlement).
    settlements = settlements.sort_values(ts_column).drop_duplicates(
        subset=["contract_year", "contract_month", "date"], keep="last"
    )
    return settlements[["contract_year", "contract_month", "date", "settle"]].reset_index(drop=True)


def date_chunks(
    start: dt.date, end: dt.date, chunk_days: int = CHUNK_DAYS
) -> list[tuple[dt.date, dt.date]]:
    """Contiguous, non-overlapping [lo, hi) slices covering [start, end).

    Pure date math (offline-testable). Databento treats ``end`` as exclusive,
    so adjacent slices sharing a boundary date neither skip nor double-bill a
    single day.
    """
    require(start < end, f"chunk range must be non-empty, got {start}..{end}")
    require(chunk_days >= 1, "chunk_days must be positive")
    chunks: list[tuple[dt.date, dt.date]] = []
    lo = start
    while lo < end:
        hi = min(lo + dt.timedelta(days=chunk_days), end)
        chunks.append((lo, hi))
        lo = hi
    return chunks


def fetch_from_databento(start: dt.date, end: dt.date) -> pd.DataFrame:
    """Pull all ZQ outright settlement prices from Databento (paid, network).

    The pull runs in ~yearly slices with per-slice retries; every streamed
    slice is cached under ``data/raw/zq_settlements/.chunk_cache/`` BEFORE any
    further processing, so re-running after a mid-stream failure resumes from
    the cache instead of re-streaming (and re-paying for) finished slices.
    Delete the cache directory to force a fresh pull.
    """
    api_key = require_env(
        "DATABENTO_API_KEY",
        hint=(
            "ZQ settlements need a Databento account (usage-billed): "
            "https://databento.com/signup - see configs/data_sources.yaml. "
            "Do NOT substitute continuous front-month data (plan section 7.2)."
        ),
    )
    try:
        import databento
        from databento.common.error import BentoError
    except ImportError as error:
        raise ValidationError(
            "the 'databento' client is not installed - run: pip install -e \".[zq]\""
        ) from error

    client = databento.Historical(api_key)
    cache_dir = RAW_DIR / CHUNK_CACHE_DIRNAME
    cache_dir.mkdir(parents=True, exist_ok=True)
    chunks = date_chunks(start, end)
    log.info(
        "requesting %s statistics for ZQ.FUT %s..%s in %d slices "
        "(usage-billed Databento calls; finished slices are cached and skipped on re-run)",
        DATASET,
        start,
        end,
        len(chunks),
    )
    raw_frames: list[pd.DataFrame] = []
    for lo, hi in chunks:
        cache_path = cache_dir / f"stats_{lo}_{hi}.parquet"
        if cache_path.exists():
            log.info("slice %s..%s: cached (%s) - not re-billed", lo, hi, cache_path.name)
            raw_frames.append(pd.read_parquet(cache_path))
            continue
        raw: pd.DataFrame | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                store = client.timeseries.get_range(
                    dataset=DATASET,
                    schema="statistics",
                    stype_in="parent",
                    symbols="ZQ.FUT",
                    start=lo.isoformat(),
                    end=hi.isoformat(),
                )
                raw = store.to_df()
                break
            except BentoError as error:
                if attempt == MAX_ATTEMPTS:
                    raise ValidationError(
                        f"slice {lo}..{hi} failed after {MAX_ATTEMPTS} attempts: {error}. "
                        "Finished slices are cached - re-run to resume from this slice."
                    ) from error
                wait = RETRY_WAITS_S[min(attempt - 1, len(RETRY_WAITS_S) - 1)]
                log.warning(
                    "slice %s..%s attempt %d/%d failed (%s) - retrying in %ds",
                    lo,
                    hi,
                    attempt,
                    MAX_ATTEMPTS,
                    error,
                    wait,
                )
                time.sleep(wait)
        assert raw is not None  # break above guarantees this; retries raise otherwise
        if raw.empty:
            log.info("slice %s..%s: no statistics records (not cached)", lo, hi)
            continue
        raw.to_parquet(cache_path)  # cache the paid stream before anything else
        log.info("slice %s..%s: %d statistics records cached", lo, hi, len(raw))
        raw_frames.append(raw)
    require(bool(raw_frames), "no statistics records in any slice - check dataset coverage")
    return _settlement_frame_from_databento(pd.concat(raw_frames))


def write_contract_files(settlements: pd.DataFrame, raw_dir: Path = RAW_DIR) -> list[Path]:
    """Write one ``ZQ_{YYYY}-{MM}.csv`` per contract month; returns written paths."""
    require_columns(
        settlements, ["contract_year", "contract_month", "date", "settle"], "settlements"
    )
    raw_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    grouped = settlements.groupby(["contract_year", "contract_month"], sort=True)
    for (year, month), group in grouped:
        target = raw_dir / f"{file_stem(int(year), int(month))}.csv"
        tidy = group.sort_values("date")[["date", "settle"]]
        require(
            not tidy["date"].duplicated().any(),
            f"duplicate settlement dates for {target.name}",
        )
        tidy.to_csv(target, index=False)
        written.append(target)
    return written


def available_contracts(raw_dir: Path = RAW_DIR) -> list[tuple[int, int]]:
    """(year, month) of every contract file present on disk (possibly empty)."""
    contracts = []
    for path in sorted(raw_dir.glob("ZQ_*.csv")):
        year_text, month_text = path.stem.removeprefix("ZQ_").split("-")
        contracts.append((int(year_text), int(month_text)))
    return contracts


def load_zq_settlements(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load every per-contract CSV into a tidy validated frame (offline).

    Columns: contract_year, contract_month, date (datetime64), settle (float).
    Fails loudly when no contract files exist - downstream code must never
    silently proceed without real settlement data.
    """
    contracts = available_contracts(raw_dir)
    require(
        bool(contracts),
        f"no ZQ contract files in {raw_dir} - run 'python -m src.data.fetch_zq_settlements' "
        "(Databento credentials required) or place licensed per-contract CSVs there "
        "(format: ZQ_YYYY-MM.csv with columns date,settle). Continuous front-month "
        "data is not an acceptable substitute (plan section 7.2).",
    )
    frames = []
    for year, month in contracts:
        path = raw_dir / f"{file_stem(year, month)}.csv"
        frame = pd.read_csv(path)
        require_columns(frame, ["date", "settle"], path.name)
        frame["date"] = pd.to_datetime(frame["date"])
        frame["settle"] = frame["settle"].astype(float)
        require(
            bool(frame["settle"].between(85.0, 101.0).all()),
            f"{path.name}: settlement prices outside plausible ZQ range [85, 101]",
        )
        require(
            bool(frame["date"].is_monotonic_increasing) and not frame["date"].duplicated().any(),
            f"{path.name}: dates must be strictly increasing and unique",
        )
        frame.insert(0, "contract_month", month)
        frame.insert(0, "contract_year", year)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main() -> int:
    setup_logging()
    end = dt.date.today()
    start = max(SAMPLE_START, DATASET_START)
    if SAMPLE_START < DATASET_START:
        log.warning(
            "GLBX.MDP3 begins %s: the %s..%s slice of the extended sample is NOT "
            "covered by this fetch - source 2008-2009 contract files from CME "
            "DataMine (same on-disk format) or restrict to the validated sample.",
            DATASET_START,
            SAMPLE_START,
            DATASET_START,
        )
    settlements = fetch_from_databento(start, end)
    written = write_contract_files(settlements)
    log.info("wrote %d contract files to %s", len(written), RAW_DIR)
    print(f"{len(written)} contract files -> {RAW_DIR.relative_to(REPO_ROOT)}")
    print("Validate with notebooks/02_zq_data_validation.ipynb before any replication work.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
