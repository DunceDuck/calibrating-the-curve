"""Calendar and regime features (plan section 10.5) - deliberately restrained.

    days_since_last_meeting, sep_meeting_flag, easing_cycle_flag,
    tightening_cycle_flag, zlb_flag, qt_qe_regime, market_uncertain_flag

NO election-cycle features - the plan's explicit warning: easy to rationalize
after the fact, hard to validate (a meta-test enforces the absence).

Point-in-time notes:

* meeting spacing and the SEP flag come from the published Fed calendar -
  legitimately known in advance;
* cycle flags look at the SIGN OF THE LAST NON-ZERO MOVE among meetings whose
  announcements precede the forecast timestamp (holds in between keep the
  cycle alive; no future meeting outcome can leak);
* ``zlb_flag`` reads the target midpoint in force at the forecast date from
  the policy series (fallback: the target meeting's ``pre_target_mid``, a
  documented approximation that ignores intermeeting moves after ``t``);
* ``qt_qe_regime`` maps the forecast date onto the well-documented
  balance-sheet episodes below (+1 expansion, -1 runoff, 0 neutral);
* ``market_uncertain_flag`` = market_max_prob below the section 15 threshold
  (0.90), NaN-propagating when the market feature is unavailable.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

from src.data.build_fomc_event_table import target_bounds_asof
from src.market.effr_target_wedge import ZLB_MID_THRESHOLD
from src.utils.dates import to_et
from src.utils.logging import get_logger
from src.utils.validation import require, require_columns

REPO_ROOT = Path(__file__).resolve().parents[2]

REGIME_FEATURES = (
    "days_since_last_meeting",
    "sep_meeting_flag",
    "easing_cycle_flag",
    "tightening_cycle_flag",
    "zlb_flag",
    "qt_qe_regime",
    "market_uncertain_flag",
)

#: Section 15 default: market "uncertain" when its top outcome is below 90%.
UNCERTAINTY_THRESHOLD = 0.90

#: Balance-sheet episodes (public, well-documented dates; +1 QE, -1 QT).
#: The QT2 end reflects the announced end of runoff effective 2025-12-01 -
#: VERIFY against the implementation notes when extending the sample.
QT_QE_EPISODES: tuple[tuple[str, str, int], ...] = (
    ("2008-11-25", "2010-03-31", +1),  # QE1
    ("2010-11-03", "2011-06-30", +1),  # QE2
    ("2012-09-13", "2014-10-29", +1),  # QE3 (through taper end)
    ("2017-10-01", "2019-07-31", -1),  # QT1
    ("2020-03-15", "2022-03-09", +1),  # pandemic QE
    ("2022-06-01", "2025-11-30", -1),  # QT2 (runoff ended effective 2025-12-01)
)

log = get_logger("features.regime_features")


def qt_qe_regime(day: dt.date) -> float:
    """+1 during balance-sheet expansion, -1 during runoff, 0 otherwise."""
    for start, end, value in QT_QE_EPISODES:
        if dt.date.fromisoformat(start) <= day <= dt.date.fromisoformat(end):
            return float(value)
    return 0.0


def cycle_flags(prior_deltas_bp: list[float]) -> tuple[float, float]:
    """(easing_flag, tightening_flag) from the last NON-ZERO prior move."""
    for delta in reversed(prior_deltas_bp):
        if delta < 0:
            return 1.0, 0.0
        if delta > 0:
            return 0.0, 1.0
    return 0.0, 0.0


def build_regime_features(
    forecasts: pd.DataFrame,
    event_table: pd.DataFrame,
    policy: pd.DataFrame | None = None,
    uncertainty_threshold: float = UNCERTAINTY_THRESHOLD,
    timestamp_column: str = "forecast_timestamp_et",
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Section 10.5 feature block per forecast row.

    ``event_table`` needs meeting_id, scheduled_flag, sep_flag, delta_mid_bp
    (and pre_target_mid for the zlb fallback when ``policy`` is None).
    ``market_uncertain_flag`` uses a ``market_max_prob`` column on
    ``forecasts`` when present; otherwise it is explicit NaN with a report
    entry - never guessed.
    """
    require_columns(forecasts, ["meeting_id", timestamp_column], "forecasts")
    require_columns(
        event_table, ["meeting_id", "scheduled_flag", "sep_flag", "delta_mid_bp"], "event_table"
    )
    report: dict[str, str] = {}
    if "market_max_prob" not in forecasts.columns:
        report["market_uncertain_flag"] = "no market_max_prob column - market features missing"

    events = event_table.sort_values("meeting_id").reset_index(drop=True)
    scheduled = events[events["scheduled_flag"]]
    scheduled_dates = [pd.Timestamp(m).date() for m in scheduled["meeting_id"]]
    sep_meetings = set(events.loc[events["sep_flag"], "meeting_id"].astype(str))
    event_dates = [pd.Timestamp(m).date() for m in events["meeting_id"]]
    deltas = events["delta_mid_bp"].astype(float).tolist()
    pre_mid_by_meeting = (
        events.set_index("meeting_id")["pre_target_mid"].astype(float)
        if "pre_target_mid" in events.columns
        else None
    )
    if policy is None:
        report["zlb_flag"] = (
            "no policy series - using the target meeting's pre_target_mid "
            "(ignores intermeeting moves after the forecast date)"
        )
        require(
            pre_mid_by_meeting is not None,
            "need either a policy series or a pre_target_mid column for zlb_flag",
        )

    out = forecasts.copy()
    values: dict[str, list[float]] = {name: [] for name in REGIME_FEATURES}

    for _, row in forecasts.iterrows():
        forecast = to_et(pd.Timestamp(row[timestamp_column]).to_pydatetime())
        announcement = pd.Timestamp(row["meeting_id"]).date()

        previous = [d for d in scheduled_dates if d < announcement]
        values["days_since_last_meeting"].append(
            float((announcement - max(previous)).days) if previous else float("nan")
        )
        values["sep_meeting_flag"].append(float(str(row["meeting_id"]) in sep_meetings))

        prior_deltas = [
            delta for day, delta in zip(event_dates, deltas, strict=True) if day <= forecast.date()
        ]
        easing, tightening = cycle_flags(prior_deltas)
        values["easing_cycle_flag"].append(easing)
        values["tightening_cycle_flag"].append(tightening)

        if policy is not None:
            lower, upper = target_bounds_asof(policy, forecast.date())
            mid = (lower + upper) / 2.0
        else:
            mid = float(pre_mid_by_meeting.loc[str(row["meeting_id"])])
        values["zlb_flag"].append(float(mid <= ZLB_MID_THRESHOLD))

        values["qt_qe_regime"].append(qt_qe_regime(forecast.date()))

        if "market_max_prob" in forecasts.columns:
            max_prob = row["market_max_prob"]
            values["market_uncertain_flag"].append(
                float(max_prob < uncertainty_threshold) if pd.notna(max_prob) else float("nan")
            )
        else:
            values["market_uncertain_flag"].append(float("nan"))

    for name in REGIME_FEATURES:
        out[name] = values[name]
    for name, reason in report.items():
        log.warning("%s: %s", name, reason)
    return out, report
