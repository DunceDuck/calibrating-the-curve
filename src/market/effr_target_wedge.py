"""EFFR-to-target-midpoint wedge omega_t (plan section 8.3).

The effective federal funds rate is not the target midpoint:

    EFFR_t = target_mid_t + omega_t

The replication maps futures-implied EFFR levels into target-midpoint space
(and back) through omega. Three versions, exactly the plan-8.3 table:

======== ==============================================================
constant trailing average of realized omega over a recent window
regime   trailing average WITHIN the current policy regime
         (``zlb`` / ``ample_reserves`` / ``normal``)
zero     omega = 0 (robustness)
======== ==============================================================

Point-in-time discipline: EFFR for day *d* is published the next business
day (~9:00 a.m. ET), so an estimate as-of forecast date *f* uses only
observations dated on or before the prior business day of *f*.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from src.utils.dates import prior_business_day
from src.utils.logging import get_logger
from src.utils.validation import require, require_file_exists, require_in_range

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_FRED_DIR = REPO_ROOT / "data" / "raw" / "fred_alfred"

WEDGE_VERSIONS = ("constant", "regime", "zero")

#: Trailing calendar window for the constant wedge (plan: "recent average").
DEFAULT_LOOKBACK_DAYS = 60
#: Minimum EFFR observations an estimate may rest on - fail loudly below this.
MIN_OBSERVATIONS = 20

#: Regime boundaries (plan section 8.3: ZLB / ample reserves / normal).
#: ZLB: target midpoint at/below this level (the 0-0.25 range has mid 0.125).
ZLB_MID_THRESHOLD = 0.25
#: Interest on reserves began 2008-10-09 - the floor-system ("ample reserves")
#: era; before that the corridor ("normal") regime.
AMPLE_RESERVES_START = dt.date(2008, 10, 9)


log = get_logger("market.effr_target_wedge")


def load_effr_series(raw_dir: Path = RAW_FRED_DIR) -> pd.Series:
    """Daily EFFR series from the raw FRED JSON (offline; fails loudly if absent)."""
    path = require_file_exists(
        raw_dir / "EFFR.json",
        "EFFR.json (run 'python -m src.data.fetch_fomc_docs' to fetch policy series)",
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    observations = payload.get("observations") or []
    require(bool(observations), "EFFR.json contains no observations")
    frame = pd.DataFrame(observations)
    frame = frame[frame["value"] != "."]
    series = pd.Series(
        frame["value"].astype(float).to_numpy(),
        index=pd.to_datetime(frame["date"]),
        name="EFFR",
    ).sort_index()
    require(
        bool(series.between(-1.0, 15.0).all()),
        "EFFR values outside plausible range [-1, 15] percent",
    )
    return series


def wedge_series(effr: pd.Series, policy: pd.DataFrame) -> pd.Series:
    """Daily realized omega_t = EFFR_t - target_mid_t on the common dates."""
    require(isinstance(effr, pd.Series) and not effr.empty, "effr must be a non-empty Series")
    require(
        {"lower", "upper"} <= set(policy.columns),
        "policy frame needs 'lower' and 'upper' columns",
    )
    mid = (policy["lower"] + policy["upper"]) / 2.0
    joined = pd.concat([effr.rename("effr"), mid.rename("mid")], axis=1, join="inner").dropna()
    require(not joined.empty, "EFFR and policy series share no dates")
    omega = (joined["effr"] - joined["mid"]).rename("omega")
    return omega


def regime_label(day: dt.date, target_mid: float) -> str:
    """Classify a date/midpoint into the plan-8.3 regimes."""
    require_in_range(target_mid, -1.0, 15.0, "target_mid")
    if target_mid <= ZLB_MID_THRESHOLD:
        return "zlb"
    if day < AMPLE_RESERVES_START:
        return "normal"
    return "ample_reserves"


def regime_labels(policy: pd.DataFrame) -> pd.Series:
    """Regime label per policy-series date."""
    mid = (policy["lower"] + policy["upper"]) / 2.0
    return pd.Series(
        [regime_label(ts.date(), value) for ts, value in mid.items()],
        index=mid.index,
        name="regime",
    )


def _cutoff(asof: dt.date) -> pd.Timestamp:
    """Last EFFR publication date usable at a forecast on ``asof`` (prior business day)."""
    return pd.Timestamp(prior_business_day(asof))


def constant_wedge(
    omega: pd.Series, asof: dt.date, lookback_days: int = DEFAULT_LOOKBACK_DAYS
) -> float:
    """Simple version: average realized omega over the trailing window."""
    cutoff = _cutoff(asof)
    window = omega.loc[cutoff - pd.Timedelta(days=lookback_days) : cutoff]
    require(
        len(window) >= MIN_OBSERVATIONS,
        f"only {len(window)} EFFR observations in the {lookback_days}-day window ending "
        f"{cutoff.date()} - need >= {MIN_OBSERVATIONS} for a constant wedge",
    )
    return float(window.mean())


def regime_wedge(
    omega: pd.Series,
    policy: pd.DataFrame,
    asof: dt.date,
    max_observations: int = 250,
    fallback_to_constant: bool = True,
) -> float:
    """Regime-aware version: average omega over recent observations of the
    CURRENT regime only.

    Right after a regime change there may be too few same-regime observations;
    with ``fallback_to_constant`` (default) the constant wedge is used instead
    and the substitution is logged - never silent.
    """
    cutoff = _cutoff(asof)
    labels = regime_labels(policy)
    current_regime = labels.loc[:cutoff]
    require(not current_regime.empty, f"no policy data at or before {cutoff.date()}")
    regime_now = str(current_regime.iloc[-1])

    aligned = pd.concat([omega, labels], axis=1, join="inner").dropna()
    same_regime = aligned.loc[
        (aligned.index <= cutoff) & (aligned["regime"] == regime_now), "omega"
    ].tail(max_observations)
    if len(same_regime) < MIN_OBSERVATIONS:
        require(
            fallback_to_constant,
            f"only {len(same_regime)} omega observations in regime {regime_now!r} at "
            f"{cutoff.date()} and fallback disabled",
        )
        log.warning(
            "regime %s has only %d omega observations at %s - falling back to constant wedge",
            regime_now,
            len(same_regime),
            cutoff.date(),
        )
        return constant_wedge(omega, asof)
    return float(same_regime.mean())


def get_wedge(
    version: str,
    asof: dt.date,
    effr: pd.Series | None = None,
    policy: pd.DataFrame | None = None,
) -> float:
    """Dispatch on the plan-8.3 wedge version. ``zero`` needs no data."""
    require(version in WEDGE_VERSIONS, f"unknown wedge version {version!r}; use {WEDGE_VERSIONS}")
    if version == "zero":
        return 0.0
    require(
        effr is not None and policy is not None,
        f"wedge version {version!r} needs EFFR and policy series",
    )
    omega = wedge_series(effr, policy)
    if version == "constant":
        return constant_wedge(omega, asof)
    return regime_wedge(omega, policy, asof)
