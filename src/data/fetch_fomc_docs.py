"""Fetch and parse FOMC calendars, statements, and policy-rate series (plan sections 7.1, 7.5).

Downloads raw pages under ``data/raw/fomc`` (calendar pages, statement HTML)
and the federal-funds target series under ``data/raw/fred_alfred``, then
parses the calendars into ``data/interim/fomc_meetings.json`` for the offline
builder ``src/data/build_fomc_event_table.py``.

Sources (see configs/data_sources.yaml):

* ``fomccalendars.htm`` - current calendar (recent years) with statement,
  implementation-note, press-conference, projection-materials, and minutes
  links, plus minutes release dates.
* ``fomchistorical{YYYY}.htm`` - one page per year for older years.
* FRED ``DFEDTAR`` / ``DFEDTARU`` / ``DFEDTARL`` - the authoritative daily
  target rate / target range bounds used for pre/post meeting labels. These
  are policy rates (never revised), used to construct the LABEL, not a
  feature - so plain FRED observations are appropriate here; the
  vintage-dates discipline applies to macro *features* (plan section 7.3).

Scheduled meetings come from the calendar pages. Unscheduled entries
(conference calls, notation votes, cancelled meetings) are recorded in the
interim file's ``skipped`` list; the four rate-changing emergency decisions
in the sample are defined explicitly in ``build_fomc_event_table.py`` and
cross-checked there against the target series.

Run manually from the repo root (network; never in tests/CI):

    python -m src.data.fetch_fomc_docs
"""

from __future__ import annotations

import datetime as dt
import json
import re
import time
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup

from src.data.build_fomc_event_table import EMERGENCY_DECISIONS
from src.utils.logging import get_logger, setup_logging
from src.utils.validation import ValidationError, require, require_env

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except ImportError:
    pass

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_FOMC_DIR = REPO_ROOT / "data" / "raw" / "fomc"
RAW_FRED_DIR = REPO_ROOT / "data" / "raw" / "fred_alfred"
INTERIM_PATH = REPO_ROOT / "data" / "interim" / "fomc_meetings.json"

FED_BASE = "https://www.federalreserve.gov"
CURRENT_CALENDAR_URL = f"{FED_BASE}/monetarypolicy/fomccalendars.htm"
HISTORICAL_URL_TEMPLATE = f"{FED_BASE}/monetarypolicy/fomchistorical{{year}}.htm"
FRED_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
POLICY_SERIES = ("DFEDTAR", "DFEDTARU", "DFEDTARL", "EFFR")

FIRST_SAMPLE_YEAR = 2008
TIMEOUT = (5, 30)
POLITE_DELAY_SECONDS = 0.3
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
    )
}

# Entries on calendar pages that are not scheduled policy meetings.
_SKIP_MARKERS = ("unscheduled", "cancel", "notation vote", "conference call")

_MONTHS = {
    name.lower(): number
    for number, name in enumerate(
        [
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ],
        start=1,
    )
}

log = get_logger("data.fetch_fomc_docs")


def _month_number(text: str) -> int:
    key = re.sub(r"[^a-z]", "", text.lower())[:3]
    for name, number in _MONTHS.items():
        if name.startswith(key) and key:
            return number
    raise ValidationError(f"Unrecognized month name {text!r} on FOMC calendar page")


def _parse_release_date(text: str) -> dt.date | None:
    """Parse '(Released February 18, 2026)' / '(Released Feb 20, 2008)' from row text."""
    match = re.search(r"\(Released\s+([A-Za-z.]+)\s+(\d{1,2}),\s*(\d{4})\)", text)
    if not match:
        return None
    month = _month_number(match.group(1))
    return dt.date(int(match.group(3)), month, int(match.group(2)))


def _absolute(href: str) -> str:
    return href if href.startswith("http") else f"{FED_BASE}{href}"


_STATEMENT_HREF = re.compile(r"(?:monetary/|monetary)(\d{8})a\.htm$")
# Some statements carry a non-'a' suffix (e.g. Dec 2008 is 20081216b.htm);
# those are only accepted when the anchor is literally labelled "Statement",
# so the current page's "Statement on Longer-Run Goals" b-links never match.
_ANY_STATEMENT_HREF = re.compile(r"(?:monetary/|monetary)(\d{8})[a-z]\.htm$")
_IMPLEMENTATION_HREF = re.compile(r"monetary(\d{8})a1\.htm$")
_PROJECTION_HREF = re.compile(r"fomcprojtabl(\d{8})\.htm$")


def _extract_links(container: Any) -> dict[str, str | None]:
    """Pull statement / implementation-note / presser / SEP links out of a panel or row."""
    statement_url = implementation_url = projection_url = None
    labelled_statement_url = None
    press_conference = False
    sep_material_url = None
    for anchor in container.find_all("a"):
        href = anchor.get("href") or ""
        if _STATEMENT_HREF.search(href):
            statement_url = _absolute(href)
        elif _IMPLEMENTATION_HREF.search(href):
            implementation_url = _absolute(href)
        elif _PROJECTION_HREF.search(href):
            projection_url = _absolute(href)
        elif "fomcpresconf" in href:
            press_conference = True
        elif anchor.get_text(strip=True) == "Statement" and _ANY_STATEMENT_HREF.search(href):
            labelled_statement_url = _absolute(href)
        elif "SEP" in href and sep_material_url is None:
            sep_material_url = _absolute(href)
    statement_url = statement_url or labelled_statement_url
    return {
        "statement_url": statement_url,
        "implementation_note_url": implementation_url,
        "projection_materials_url": projection_url,
        "sep_material_url": sep_material_url,
        "press_conference": press_conference,
    }


def _meeting_record(
    year: int,
    start: dt.date,
    end: dt.date,
    links: dict[str, Any],
    sep_flag: bool,
    minutes_release: dt.date | None,
    source: str,
) -> dict[str, Any]:
    statement_url = links["statement_url"]
    announcement = end
    if statement_url:
        digits = _ANY_STATEMENT_HREF.search(statement_url).group(1)
        announcement = dt.datetime.strptime(digits, "%Y%m%d").date()
        require(
            abs((announcement - end).days) <= 1,
            f"statement date {announcement} far from meeting end {end} ({source}, {year})",
        )
    projection_url = links["projection_materials_url"] or links["sep_material_url"]
    return {
        "meeting_start_date": start.isoformat(),
        "meeting_end_date": end.isoformat(),
        "announcement_date": announcement.isoformat(),
        "scheduled_flag": True,
        "sep_flag": bool(sep_flag),
        "press_conference_flag": bool(links["press_conference"]),
        "statement_url": statement_url,
        "implementation_note_url": links["implementation_note_url"],
        "projection_materials_url": projection_url if sep_flag else None,
        "minutes_release_date": minutes_release.isoformat() if minutes_release else None,
        "source": source,
    }


def parse_current_calendar(html: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse fomccalendars.htm (recent years; one panel per year, one row per meeting)."""
    soup = BeautifulSoup(html, "html.parser")
    meetings: list[dict[str, Any]] = []
    skipped: list[str] = []
    for panel in soup.select("div.panel"):
        heading = panel.find("h4")
        if heading is None:
            continue
        year_match = re.search(r"(\d{4}) FOMC Meetings", heading.get_text(" ", strip=True))
        if not year_match:
            continue
        year = int(year_match.group(1))
        for row in panel.select("div.fomc-meeting"):
            month_el = row.select_one("[class*=fomc-meeting__month]")
            date_el = row.select_one("[class*=fomc-meeting__date]")
            if month_el is None or date_el is None:
                continue
            month_text = month_el.get_text(" ", strip=True)
            date_text = date_el.get_text(" ", strip=True)
            lowered = date_text.lower()
            if any(marker in lowered for marker in _SKIP_MARKERS):
                skipped.append(f"{year} {month_text} {date_text} (current page)")
                continue
            sep_flag = "*" in date_text
            days = re.findall(r"\d+", date_text)
            require(bool(days), f"no day numbers in date cell {date_text!r} ({year})")
            months = [m for m in re.split(r"[/]", month_text) if m.strip()]
            start = dt.date(year, _month_number(months[0]), int(days[0]))
            end = dt.date(year, _month_number(months[-1]), int(days[-1]))
            links = _extract_links(row)
            row_text = row.get_text(" ", strip=True)
            sep_flag = sep_flag or "Projection Materials" in row_text
            minutes_release = _parse_release_date(row_text)
            meetings.append(
                _meeting_record(
                    year, start, end, links, sep_flag, minutes_release, "fomccalendars.htm"
                )
            )
    return meetings, skipped


# Headings look like "March 18 Meeting - 2008", "January 29-30 Meeting - 2013",
# or the cross-month form "Jan/Feb 31-1 Meeting - 2017" / "April/May 30-1 Meeting - 2013".
_HISTORICAL_TITLE = re.compile(
    r"^([A-Za-z./]+(?:/[A-Za-z.]+)?)\s+(\d+)(?:-(?:([A-Za-z.]+)\s+)?(\d+))?\s+Meeting\s+-\s+(\d{4})$"
)


def parse_historical_year(html: str, year: int) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse a fomchistorical{year}.htm page (one panel per meeting or call)."""
    soup = BeautifulSoup(html, "html.parser")
    meetings: list[dict[str, Any]] = []
    skipped: list[str] = []
    for panel in soup.select("div.panel"):
        heading = panel.find("h5")
        if heading is None:
            continue
        title = " ".join(heading.get_text(" ", strip=True).split())
        lowered = title.lower()
        if any(marker in lowered for marker in _SKIP_MARKERS):
            skipped.append(f"{title} (historical page)")
            continue
        match = _HISTORICAL_TITLE.match(title)
        if not match:
            skipped.append(f"UNPARSED heading: {title!r} (historical {year})")
            continue
        month_text, day1, month2, day2, title_year = match.groups()
        require(int(title_year) == year, f"year mismatch in {title!r} vs page {year}")
        months = [part for part in month_text.split("/") if part]
        start = dt.date(year, _month_number(months[0]), int(day1))
        end_month = _month_number(month2) if month2 else _month_number(months[-1])
        end = dt.date(year, end_month, int(day2)) if day2 else start
        links = _extract_links(panel)
        panel_text = panel.get_text(" ", strip=True)
        sep_flag = bool(
            links["projection_materials_url"] or links["sep_material_url"] or "SEP" in panel_text
        )
        minutes_release = _parse_release_date(panel_text)
        require(
            links["statement_url"] is not None,
            f"no statement link found for {title!r} - parser or page format problem",
        )
        meetings.append(
            _meeting_record(year, start, end, links, sep_flag, minutes_release, f"historical{year}")
        )
    return meetings, skipped


def _get_text(session: requests.Session, url: str, cache_path: Path) -> str:
    """Fetch a page with a local-file cache; fail loudly on HTTP errors."""
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8")
    response = session.get(url, timeout=TIMEOUT)
    require(
        response.status_code == 200,
        f"GET {url} returned HTTP {response.status_code} - refusing to continue",
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(response.text, encoding="utf-8")
    time.sleep(POLITE_DELAY_SECONDS)
    return response.text


def _probe(session: requests.Session, url: str) -> bool:
    """True if the URL exists (HTTP 200). Used to confirm derived-pattern URLs."""
    try:
        response = session.get(url, timeout=TIMEOUT, stream=True)
        response.close()
        return response.status_code == 200
    except requests.RequestException:
        return False


def _fill_derived_urls(session: requests.Session, meetings: list[dict[str, Any]]) -> None:
    """Fill projection/implementation URLs from known patterns, verified by probe.

    Historical pages do not link the public projection-materials page
    (``fomcprojtabl{date}.htm``) or post-2015 implementation notes; both follow
    stable URL patterns. A derived URL is only recorded if it actually exists.
    """
    for meeting in meetings:
        stamp = meeting["announcement_date"].replace("-", "")
        if meeting["sep_flag"] and not (meeting["projection_materials_url"] or "").endswith(".htm"):
            candidate = f"{FED_BASE}/monetarypolicy/fomcprojtabl{stamp}.htm"
            if _probe(session, candidate):
                meeting["projection_materials_url"] = candidate
        needs_note = (
            meeting["implementation_note_url"] is None
            and meeting["announcement_date"] >= "2015-12-16"
        )
        if needs_note:
            candidate = f"{FED_BASE}/newsevents/pressreleases/monetary{stamp}a1.htm"
            if _probe(session, candidate):
                meeting["implementation_note_url"] = candidate
        time.sleep(POLITE_DELAY_SECONDS / 3)


def fetch_statements(session: requests.Session, meetings: list[dict[str, Any]]) -> int:
    """Download every statement HTML into data/raw/fomc/statements (cache-first)."""
    statement_dir = RAW_FOMC_DIR / "statements"
    urls = [m["statement_url"] for m in meetings if m.get("statement_url")]
    urls += [decision["statement_url"] for decision in EMERGENCY_DECISIONS]
    fetched = 0
    for url in urls:
        filename = url.rsplit("/", 1)[-1]
        cache_path = statement_dir / filename
        if not cache_path.exists():
            _get_text(session, url, cache_path)
            fetched += 1
    return fetched


def fetch_policy_series(session: requests.Session) -> None:
    """Download DFEDTAR / DFEDTARU / DFEDTARL observations to data/raw/fred_alfred."""
    api_key = require_env(
        "FRED_API_KEY",
        hint="Free key: https://fredaccount.stlouisfed.org/apikeys (see .env template).",
    )
    RAW_FRED_DIR.mkdir(parents=True, exist_ok=True)
    for series_id in POLICY_SERIES:
        target = RAW_FRED_DIR / f"{series_id}.json"
        if target.exists():
            continue
        response = session.get(
            FRED_OBSERVATIONS_URL,
            params={
                "series_id": series_id,
                "api_key": api_key,
                "file_type": "json",
                "observation_start": "2007-06-01",
            },
            timeout=TIMEOUT,
        )
        require(
            response.status_code == 200,
            f"FRED {series_id} returned HTTP {response.status_code}: {response.text[:120]}",
        )
        payload = response.json()
        require(
            bool(payload.get("observations")),
            f"FRED {series_id} returned no observations - refusing to write an empty file",
        )
        target.write_text(json.dumps(payload), encoding="utf-8")
        log.info("fetched FRED %s (%d observations)", series_id, len(payload["observations"]))
        time.sleep(POLITE_DELAY_SECONDS)


def statement_text_from_html(html: str) -> str:
    """Statement body text from a cached press-release page.

    Both eras of federalreserve.gov statement pages carry the release inside
    ``div#article``; fail loudly if that ever changes rather than scoring
    navigation chrome as Fed language.
    """
    soup = BeautifulSoup(html, "html.parser")
    article = soup.find("div", id="article")
    require(article is not None, "no div#article in statement HTML - page format changed?")
    text = " ".join(article.get_text(separator=" ").split())
    require(len(text) > 200, "statement text implausibly short - extraction failed?")
    return text


def build_statement_corpus(
    events=None,  # pandas DataFrame or None; pandas imported lazily below
    statements_dir: Path | None = None,
    output_path: Path | None = None,
):
    """Build data/interim/fed_documents.parquet from the CACHED statements.

    Fully offline: every statement page is already on disk from the event
    table build. Statements are committee documents, so ``is_chair`` and
    ``is_voter`` are False (those flags weight SPEECHES; the speech and
    minutes layers of the corpus are separate, still-manual additions - the
    communication feature builder reports their absence explicitly).
    ``release_timestamp_et`` is the exact announcement timestamp from the
    event table, so the section 6 guard uses real intraday timing.
    """
    import pandas as pd

    statements_dir = statements_dir or (RAW_FOMC_DIR / "statements")
    output_path = output_path or (REPO_ROOT / "data" / "interim" / "fed_documents.parquet")
    if events is None:
        events = pd.read_parquet(REPO_ROOT / "data" / "processed" / "fomc_event_table.parquet")
    rows = []
    missing: list[str] = []
    for record in events.itertuples():
        url = getattr(record, "statement_url", None)
        if not url:
            missing.append(str(record.meeting_id))
            continue
        cache_path = statements_dir / url.rsplit("/", 1)[-1]
        if not cache_path.exists():
            missing.append(str(record.meeting_id))
            continue
        rows.append(
            {
                "doc_type": "statement",
                "release_date": pd.Timestamp(record.meeting_id).date(),
                "release_timestamp_et": record.announcement_timestamp_et,
                "text": statement_text_from_html(
                    cache_path.read_text(encoding="utf-8", errors="replace")
                ),
                "speaker": "FOMC",
                "is_chair": False,
                "is_voter": False,
            }
        )
    require(bool(rows), "no cached statements found - run the calendar/statement fetch first")
    if missing:
        log.warning("no cached statement for %d meetings: %s", len(missing), missing[:5])
    corpus = pd.DataFrame(rows).sort_values("release_date").reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    corpus.to_parquet(output_path, index=False)
    log.info("statement corpus: %d documents -> %s", len(corpus), output_path)
    return corpus


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus-only",
        action="store_true",
        help=(
            "build data/interim/fed_documents.parquet from the CACHED statement "
            "pages and exit - fully offline, no fetching"
        ),
    )
    args = parser.parse_args()
    setup_logging()
    if args.corpus_only:
        corpus = build_statement_corpus()
        print(f"{len(corpus)} statements -> data/interim/fed_documents.parquet")
        return 0
    session = requests.Session()
    session.headers.update(HEADERS)
    RAW_FOMC_DIR.mkdir(parents=True, exist_ok=True)

    current_html = _get_text(session, CURRENT_CALENDAR_URL, RAW_FOMC_DIR / "fomccalendars.htm")
    meetings, skipped = parse_current_calendar(current_html)
    require(bool(meetings), "parsed zero meetings from fomccalendars.htm - page format changed?")
    current_years = {int(m["meeting_end_date"][:4]) for m in meetings}
    first_current_year = min(current_years)
    log.info(
        "current calendar: %d meetings (%d-%d)",
        len(meetings),
        first_current_year,
        max(current_years),
    )

    for year in range(FIRST_SAMPLE_YEAR, first_current_year):
        html = _get_text(
            session,
            HISTORICAL_URL_TEMPLATE.format(year=year),
            RAW_FOMC_DIR / f"fomchistorical{year}.htm",
        )
        year_meetings, year_skipped = parse_historical_year(html, year)
        require(
            len(year_meetings) >= 7,
            f"historical {year}: parsed only {len(year_meetings)} scheduled meetings - "
            "page format changed?",
        )
        meetings.extend(year_meetings)
        skipped.extend(year_skipped)
        log.info(
            "historical %d: %d meetings, %d skipped entries",
            year,
            len(year_meetings),
            len(year_skipped),
        )

    by_announcement = {m["announcement_date"]: m for m in meetings}
    require(
        len(by_announcement) == len(meetings),
        "duplicate announcement dates parsed from calendar pages",
    )
    meetings = [by_announcement[key] for key in sorted(by_announcement)]

    _fill_derived_urls(session, meetings)
    fetched = fetch_statements(session, meetings)
    fetch_policy_series(session)

    INTERIM_PATH.parent.mkdir(parents=True, exist_ok=True)
    INTERIM_PATH.write_text(
        json.dumps(
            {
                "generated_at_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                "meetings": meetings,
                "skipped": sorted(skipped),
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    log.info(
        "wrote %s: %d scheduled meetings, %d skipped entries, %d new statements fetched",
        INTERIM_PATH,
        len(meetings),
        len(skipped),
        fetched,
    )
    print(f"{len(meetings)} scheduled meetings parsed -> {INTERIM_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
