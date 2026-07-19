"""FRED/ALFRED API client: series AS THEY EXISTED on historical dates (plan section 7.3).

Every macro retrieval goes through ``vintage_dates`` - the documented ALFRED
mechanism for point-in-time data - never through the default (revised)
series, except for the explicit :meth:`AlfredClient.latest_observations`
method whose only sanctioned uses are append-only market series and
revision-vs-vintage comparisons (notebooks/04_alfred_vintage_sanity_check).

Credentials: ``FRED_API_KEY`` from the environment / ``.env`` (free key,
https://fredaccount.stlouisfed.org/apikeys). Missing credentials fail loudly
before any request is made; the key is masked out of every error message.
"""

from __future__ import annotations

import datetime as dt
import re
import time
from pathlib import Path

import pandas as pd
import requests

from src.utils.logging import get_logger
from src.utils.validation import require, require_env

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except ImportError:
    pass

BASE_URL = "https://api.stlouisfed.org/fred"
TIMEOUT = (5, 60)
#: FRED accepts a comma-separated vintage_dates list; stay well under limits.
MAX_VINTAGES_PER_REQUEST = 50
POLITE_DELAY_SECONDS = 0.25

log = get_logger("data.alfred_client")

_VINTAGE_COLUMN = re.compile(r"^(?P<series>.+)_(?P<vintage>\d{8})$")


class AlfredClient:
    """Thin, fail-loud wrapper over the FRED/ALFRED HTTP API."""

    def __init__(
        self,
        api_key: str | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.api_key = api_key or require_env(
            "FRED_API_KEY",
            hint="Free key: https://fredaccount.stlouisfed.org/apikeys (see .env template).",
        )
        self.session = session or requests.Session()

    def _get(self, path: str, **params: str) -> dict:
        """GET a FRED endpoint; loud, key-masked errors on any failure."""
        query = {"api_key": self.api_key, "file_type": "json", **params}
        response = self.session.get(f"{BASE_URL}/{path}", params=query, timeout=TIMEOUT)
        if response.status_code != 200:
            detail = response.text[:200].replace(self.api_key, "***")
            require(
                False,
                f"FRED {path} returned HTTP {response.status_code} for "
                f"{params.get('series_id', '?')}: {detail}",
            )
        time.sleep(POLITE_DELAY_SECONDS)
        return response.json()

    def vintage_dates(
        self,
        series_id: str,
        start: dt.date | None = None,
        end: dt.date | None = None,
    ) -> list[dt.date]:
        """All dates on which ``series_id``'s data was released or revised."""
        payload = self._get("series/vintagedates", series_id=series_id, limit="10000")
        raw = payload.get("vintage_dates") or []
        require(bool(raw), f"{series_id}: FRED returned no vintage dates")
        vintages = [dt.date.fromisoformat(v) for v in raw]
        if start is not None:
            vintages = [v for v in vintages if v >= start]
        if end is not None:
            vintages = [v for v in vintages if v <= end]
        return sorted(vintages)

    def observations_asof(
        self,
        series_id: str,
        vintage_date: dt.date,
        observation_start: dt.date | None = None,
        observation_end: dt.date | None = None,
    ) -> pd.DataFrame:
        """The series exactly as it existed on ``vintage_date``.

        Returns a tidy frame [series_id, vintage_date, obs_date, value].
        """
        long = self.observations_multi_vintage(
            series_id, [vintage_date], observation_start, observation_end
        )
        return long.reset_index(drop=True)

    def observations_multi_vintage(
        self,
        series_id: str,
        vintages: list[dt.date],
        observation_start: dt.date | None = None,
        observation_end: dt.date | None = None,
    ) -> pd.DataFrame:
        """Observations for many vintages in one call (``output_type=2``).

        FRED returns one value column per vintage named
        ``{series_id}_{YYYYMMDD}``; missing cells mean the observation was not
        part of that vintage. Tidy long output:
        [series_id, vintage_date, obs_date, value].
        """
        require(bool(vintages), f"{series_id}: empty vintage list")
        require(
            len(vintages) <= MAX_VINTAGES_PER_REQUEST,
            f"{series_id}: {len(vintages)} vintages in one request exceeds "
            f"{MAX_VINTAGES_PER_REQUEST} - chunk the request",
        )
        params: dict[str, str] = {
            "series_id": series_id,
            "vintage_dates": ",".join(v.isoformat() for v in sorted(vintages)),
            "output_type": "2",
        }
        if observation_start is not None:
            params["observation_start"] = observation_start.isoformat()
        if observation_end is not None:
            params["observation_end"] = observation_end.isoformat()
        payload = self._get("series/observations", **params)
        observations = payload.get("observations") or []
        require(bool(observations), f"{series_id}: no observations for requested vintages")

        rows: list[dict] = []
        for entry in observations:
            obs_date = entry.get("date")
            for column, value in entry.items():
                match = _VINTAGE_COLUMN.match(column)
                if match is None or value in (".", "", None):
                    continue
                require(
                    match.group("series").upper() == series_id.upper(),
                    f"unexpected column {column!r} in {series_id} response",
                )
                rows.append(
                    {
                        "series_id": series_id,
                        "vintage_date": dt.datetime.strptime(
                            match.group("vintage"), "%Y%m%d"
                        ).date(),
                        "obs_date": dt.date.fromisoformat(obs_date),
                        "value": float(value),
                    }
                )
        require(bool(rows), f"{series_id}: vintages returned no parseable values")
        return pd.DataFrame(rows)

    def latest_observations(
        self,
        series_id: str,
        observation_start: dt.date | None = None,
    ) -> pd.DataFrame:
        """CURRENT (revised) series - [series_id, obs_date, value].

        Sanctioned uses only: append-only market series (never revised, so
        latest == every vintage) and explicit revised-vs-vintage comparisons.
        Never feed revision-prone series from here into features
        (tests/test_no_revised_macro_leakage.py).
        """
        params: dict[str, str] = {"series_id": series_id}
        if observation_start is not None:
            params["observation_start"] = observation_start.isoformat()
        payload = self._get("series/observations", **params)
        observations = payload.get("observations") or []
        require(bool(observations), f"{series_id}: no observations returned")
        frame = pd.DataFrame(observations)[["date", "value"]]
        frame = frame[frame["value"] != "."]
        return pd.DataFrame(
            {
                "series_id": series_id,
                "obs_date": [dt.date.fromisoformat(d) for d in frame["date"]],
                "value": frame["value"].astype(float).to_numpy(),
            }
        )
