"""Replicate CME FedWatch-style target-rate probabilities from ZQ settlements (plan section 8).

For each (meeting, horizon) this module produces the market-implied
probability vector ``P_market(Y_i = r)`` over post-meeting target-range
midpoints, from contract-level ZQ settlements only:

1. **Inputs** - settlements enter EXCLUSIVELY through
   :func:`src.market.zq_contract_mapping.pre_announcement_settlements`
   (the plan-section-6 no-leakage chokepoint); the latest usable settlement
   per relevant contract month becomes that contract's price.
2. **Start rate** ``EFFR_pre`` - inferred from the prior month's contract
   when that month is meeting-free (its price is a pure read of the
   prevailing average EFFR); otherwise ``current_mid + omega`` using the
   plan-8.3 wedge.
3. **Meeting-month inversion** - the section 8.2 calendar-weighting identity,
   applied EXACTLY:

       R_m = (n_pre * EFFR_pre + n_post * E[EFFR_post]) / N
       E[EFFR_post] = (N * R_m - n_pre * EFFR_pre) / n_post

   When the post-meeting window is too short for a stable inversion
   (``n_post < MIN_POST_DAYS_FOR_INVERSION``), the NEXT month's contract is
   read directly instead - valid only when that month is meeting-free.
   The estimator actually used is recorded on the result, never hidden.
4. **Wedge back to policy space** - ``E[post mid] = E[EFFR_post] - omega``.
5. **Binary tree in 25 bp increments** - each meeting's move distribution is
   the two-point distribution over the adjacent 25 bp multiples bracketing
   its expected move (a 60 bp expected cut becomes P(-50) / P(-75) mass, so
   50/75/100 bp outcomes are represented as multiple increments).
   :func:`tree_distributions` composes these binary steps across upcoming
   scheduled meetings by convolution (moves treated as independent across
   meetings - the CME-style simplification).
6. **Outcome grid** - the vector spans the 25 bp grid around the current
   midpoint (default +/-100 bp, widened automatically to include any
   positive-probability outcome) and is floored at the 0-0.25 range midpoint
   (0.125): probability mass below the ZLB is assigned to the floor.

Every returned vector sums to 1 (tests/test_market_probability_sums.py) and
must pass the section 20 replication acceptance criteria against official
CME FedWatch numbers (notebooks/03_fedwatch_replication.ipynb) before any
modeling work builds on it (plan section 26).
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.data.build_fomc_event_table import (
    load_policy_series,
    target_bounds_asof,
)
from src.data.fetch_zq_settlements import load_zq_settlements
from src.market.effr_target_wedge import get_wedge, load_effr_series
from src.market.zq_contract_mapping import (
    add_months,
    file_stem,
    implied_average_rate,
    pre_announcement_settlements,
    pre_post_day_counts,
)
from src.utils.dates import forecast_timestamp_et, to_et
from src.utils.logging import get_logger, setup_logging
from src.utils.validation import ValidationError, require, require_columns, require_in_range

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = REPO_ROOT / "data" / "processed" / "market_probabilities.parquet"

#: Outcome grid step: FedWatch works in 25 bp increments (plan section 8.1).
GRID_STEP_BP = 25.0
#: Midpoint of the 0-0.25 percent range - the effective lower bound of the
#: outcome grid; probability mass below it is assigned to the floor.
ZLB_FLOOR_MID = 0.125
#: Below this many post-meeting days the section-8.2 inversion multiplies
#: settlement noise by N/n_post; use the next meeting-free month instead.
MIN_POST_DAYS_FOR_INVERSION = 7
#: Default outcome-grid halfwidth around the current midpoint.
DEFAULT_GRID_HALFWIDTH_BP = 100.0
#: Numerical tolerance for probability-vector sums.
PROBABILITY_TOLERANCE = 1e-9

CORE_HORIZONS = ("T-30d", "T-14d", "T-7d", "T-1d")

log = get_logger("market.fedwatch_replication")


@dataclass(frozen=True)
class ReplicationResult:
    """Market-implied distribution for one (meeting, forecast timestamp)."""

    meeting_id: str
    horizon: str
    forecast_timestamp: dt.datetime
    current_mid: float
    omega: float
    effr_pre: float
    expected_effr_post: float
    expected_post_mid: float
    expected_delta_bp: float
    #: post-meeting target midpoint -> probability; sums to 1.
    probabilities: dict[float, float]
    start_rate_estimator: str
    post_rate_estimator: str
    #: audit trail: contract file stem -> (price, settlement date used).
    contracts_used: dict[str, tuple[float, str]]
    #: expected move at the meeting AFTER this one (section 10.1 path info);
    #: None when the relevant contracts allow no clean read.
    next_meeting_expected_delta_bp: float | None = None


def binary_move_distribution(
    expected_move_bp: float, step: float = GRID_STEP_BP
) -> dict[float, float]:
    """Two-point distribution over adjacent ``step``-multiples bracketing the mean.

    Exactly preserves the expected move. On-grid expectations collapse to a
    single certain outcome. Moves larger than one step land on the correct
    multiples (e.g. -60 bp -> {-50: 0.6, -75: 0.4}), which is how 50/75/100 bp
    decisions are represented as multiple 25 bp increments.
    """
    require_in_range(expected_move_bp, -400.0, 400.0, "expected_move_bp")
    lower_multiple = math.floor(expected_move_bp / step + 1e-12) * step
    if math.isclose(expected_move_bp, lower_multiple, abs_tol=1e-9):
        return {round(lower_multiple, 6): 1.0}
    p_upper = (expected_move_bp - lower_multiple) / step
    require(0.0 < p_upper < 1.0, f"bracketing failed for expected move {expected_move_bp}")
    return {
        round(lower_multiple, 6): 1.0 - p_upper,
        round(lower_multiple + step, 6): p_upper,
    }


def convolve(a: dict[float, float], b: dict[float, float]) -> dict[float, float]:
    """Distribution of the sum of two independent discrete variables."""
    out: dict[float, float] = {}
    for x, px in a.items():
        for y, py in b.items():
            key = round(x + y, 6)
            out[key] = out.get(key, 0.0) + px * py
    return out


def tree_distributions(
    start_level: float, expected_moves_bp: list[float]
) -> list[dict[float, float]]:
    """Unconditional level distributions after each successive meeting.

    ``expected_moves_bp[k]`` is the expected move AT meeting k relative to the
    level after meeting k-1. Binary per-meeting distributions are composed by
    convolution (independence across meetings - the CME-style tree).
    """
    level_dist = {round(start_level, 6): 1.0}
    stages: list[dict[float, float]] = []
    for move in expected_moves_bp:
        move_dist = {round(bp / 100.0, 6): p for bp, p in binary_move_distribution(move).items()}
        level_dist = convolve(level_dist, move_dist)
        _validate_vector(level_dist)
        stages.append(level_dist)
    return stages


def apply_zlb_floor(dist: dict[float, float], floor: float = ZLB_FLOOR_MID) -> dict[float, float]:
    """Assign probability mass below the ZLB floor midpoint to the floor."""
    out: dict[float, float] = {}
    for level, p in dist.items():
        key = round(max(level, floor), 6)
        out[key] = out.get(key, 0.0) + p
    return out


def outcome_vector(
    dist: dict[float, float],
    anchor_mid: float,
    grid_halfwidth_bp: float = DEFAULT_GRID_HALFWIDTH_BP,
) -> dict[float, float]:
    """Embed a distribution into the full 25 bp outcome grid around the anchor.

    The label space must permit all historical outcomes (plan section 8.1):
    the grid spans ``anchor +/- halfwidth`` in 25 bp steps (floored at the
    ZLB midpoint), zero-probability levels included, widened automatically to
    cover any positive-probability outcome outside the window.
    """
    steps = int(round(grid_halfwidth_bp / GRID_STEP_BP))
    grid = {round(anchor_mid + k * GRID_STEP_BP / 100.0, 6) for k in range(-steps, steps + 1)}
    grid = {level for level in grid if level >= ZLB_FLOOR_MID} | {round(level, 6) for level in dist}
    vector = {level: 0.0 for level in sorted(grid)}
    for level, p in dist.items():
        vector[round(level, 6)] += p
    _validate_vector(vector)
    return vector


def _validate_vector(dist: dict[float, float]) -> None:
    total = sum(dist.values())
    require(
        math.isclose(total, 1.0, abs_tol=PROBABILITY_TOLERANCE),
        f"probability vector sums to {total!r}, not 1",
    )
    require(
        all(p >= -PROBABILITY_TOLERANCE for p in dist.values()),
        "negative probability in vector",
    )


def latest_usable_price(
    settlements: pd.DataFrame,
    contract_year: int,
    contract_month: int,
    announcement_date: dt.date,
    forecast_timestamp: dt.datetime,
) -> tuple[float, dt.date] | None:
    """Latest settlement for one contract usable at the forecast timestamp.

    Consumes settlements ONLY through ``pre_announcement_settlements`` - the
    section-6 chokepoint - so an announcement-day settlement can never be
    used, whatever the caller passes in.
    """
    require_columns(
        settlements, ["contract_year", "contract_month", "date", "settle"], "settlements"
    )
    contract = settlements[
        (settlements["contract_year"] == contract_year)
        & (settlements["contract_month"] == contract_month)
    ]
    if contract.empty:
        return None
    usable = pre_announcement_settlements(contract, announcement_date, forecast_timestamp)
    if usable.empty:
        return None
    row = usable.iloc[-1]
    return float(row["settle"]), pd.Timestamp(row["date"]).date()


def _month_has_meeting(year: int, month: int, announcements: list[dt.date]) -> bool:
    return any(a.year == year and a.month == month for a in announcements)


def market_probabilities(
    announcement_date: dt.date,
    horizon: str,
    settlements: pd.DataFrame,
    policy: pd.DataFrame,
    announcements: list[dt.date],
    effr: pd.Series | None = None,
    wedge_version: str = "constant",
    grid_halfwidth_bp: float = DEFAULT_GRID_HALFWIDTH_BP,
    forecast_timestamp: dt.datetime | None = None,
) -> ReplicationResult:
    """Market-implied probability vector for one meeting at one horizon.

    ``announcements`` is the full meeting calendar (scheduled AND emergency
    announcement dates) - used both to require that the target meeting is the
    next upcoming decision after the forecast timestamp and to establish
    which adjacent months are meeting-free.
    """
    if forecast_timestamp is None:
        forecast_timestamp = forecast_timestamp_et(announcement_date, horizon)
    forecast_et = to_et(forecast_timestamp)
    forecast_date = forecast_et.date()

    upcoming = sorted(a for a in announcements if a > forecast_date)
    require(bool(upcoming), f"no meetings after forecast date {forecast_date} in calendar")
    require(
        upcoming[0] == announcement_date,
        f"meeting {announcement_date} is not the next decision after {forecast_date} "
        f"(next is {upcoming[0]}) - the single-step replication would be mispriced",
    )

    lower, upper = target_bounds_asof(policy, forecast_date)
    current_mid = round((lower + upper) / 2.0, 6)
    omega = get_wedge(wedge_version, forecast_date, effr, policy)

    year, month = announcement_date.year, announcement_date.month
    contracts_used: dict[str, tuple[float, str]] = {}

    def usable(y: int, m: int) -> tuple[float, dt.date] | None:
        found = latest_usable_price(settlements, y, m, announcement_date, forecast_et)
        if found is not None:
            contracts_used[file_stem(y, m)] = (found[0], found[1].isoformat())
        return found

    # --- start rate EFFR_pre (plan section 8.2: infer from non-meeting months)
    prior_year, prior_month = add_months(year, month, -1)
    prior = None
    if not _month_has_meeting(prior_year, prior_month, announcements):
        prior = usable(prior_year, prior_month)
    if prior is not None:
        effr_pre = implied_average_rate(prior[0])
        start_rate_estimator = "prior_month_contract"
    else:
        effr_pre = current_mid + omega
        start_rate_estimator = "wedge_from_current_mid"

    # --- expected post-meeting EFFR (section 8.2 inversion, exact)
    n_pre, n_post, days_in_month = pre_post_day_counts(announcement_date)
    meeting_contract = usable(year, month)
    next_year, next_month = add_months(year, month, 1)
    next_free = not _month_has_meeting(next_year, next_month, announcements)
    next_contract = usable(next_year, next_month) if next_free else None

    if meeting_contract is not None and n_post >= MIN_POST_DAYS_FOR_INVERSION:
        r_m = implied_average_rate(meeting_contract[0])
        expected_effr_post = (days_in_month * r_m - n_pre * effr_pre) / n_post
        post_rate_estimator = "meeting_month_inversion"
    elif next_contract is not None:
        expected_effr_post = implied_average_rate(next_contract[0])
        post_rate_estimator = "next_month_contract"
    else:
        raise ValidationError(
            f"cannot estimate E[EFFR_post] for {announcement_date} at {horizon}: "
            f"meeting-month contract "
            f"{'missing' if meeting_contract is None else f'unstable (n_post={n_post})'} "
            f"and next-month contract "
            f"{'has a meeting' if not next_free else 'missing'} - refusing to guess"
        )

    require_in_range(expected_effr_post, -1.0, 15.0, "expected EFFR post")

    # --- back to policy space and the binary 25 bp step (sections 8.1, 8.3)
    expected_post_mid = expected_effr_post - omega
    expected_move_bp = (expected_post_mid - current_mid) * 100.0
    move_dist = binary_move_distribution(expected_move_bp)
    level_dist = {round(current_mid + bp / 100.0, 6): p for bp, p in move_dist.items()}
    level_dist = apply_zlb_floor(level_dist)
    vector = outcome_vector(level_dist, current_mid, grid_halfwidth_bp)

    # --- market-implied path: expected move AT the meeting after this one
    # (section 10.1 `next_meeting_expected_delta`). None when contracts do not
    # allow a clean read - reported as an explicit gap, never guessed.
    next_meeting_expected_delta_bp: float | None = None
    if len(upcoming) > 1:
        following_ann = upcoming[1]
        expected_next: float | None = None
        after_year, after_month = add_months(following_ann.year, following_ann.month, 1)
        if not _month_has_meeting(after_year, after_month, announcements):
            after_contract = usable(after_year, after_month)
            if after_contract is not None:
                expected_next = implied_average_rate(after_contract[0])
        if expected_next is None:
            n_pre2, n_post2, days2 = pre_post_day_counts(following_ann)
            following_contract = usable(following_ann.year, following_ann.month)
            if following_contract is not None and n_post2 >= MIN_POST_DAYS_FOR_INVERSION:
                r_2 = implied_average_rate(following_contract[0])
                # section 8.2 inversion again, with the pre-meeting level being
                # this meeting's expected post level (no decision in between).
                expected_next = (days2 * r_2 - n_pre2 * expected_effr_post) / n_post2
        if expected_next is not None:
            require_in_range(expected_next, -1.0, 15.0, "expected EFFR after next meeting")
            next_meeting_expected_delta_bp = round(
                ((expected_next - omega) - expected_post_mid) * 100.0, 4
            )

    return ReplicationResult(
        meeting_id=announcement_date.isoformat(),
        horizon=horizon,
        forecast_timestamp=forecast_et,
        current_mid=current_mid,
        omega=round(float(omega), 6),
        effr_pre=round(float(effr_pre), 6),
        expected_effr_post=round(float(expected_effr_post), 6),
        expected_post_mid=round(float(expected_post_mid), 6),
        expected_delta_bp=round(float(expected_move_bp), 4),
        probabilities=vector,
        start_rate_estimator=start_rate_estimator,
        post_rate_estimator=post_rate_estimator,
        contracts_used=contracts_used,
        next_meeting_expected_delta_bp=next_meeting_expected_delta_bp,
    )


def build_market_probability_table(
    event_table: pd.DataFrame,
    settlements: pd.DataFrame,
    policy: pd.DataFrame,
    effr: pd.Series | None = None,
    wedge_version: str = "constant",
    horizons: tuple[str, ...] = CORE_HORIZONS,
) -> pd.DataFrame:
    """Tidy long table: one row per (meeting, horizon, outcome midpoint).

    Scheduled meetings only (the primary sample, plan section 4). Meetings a
    horizon cannot price (missing contracts, intervening decision) are
    reported in the log and SKIPPED explicitly - never filled with guesses.
    """
    require_columns(event_table, ["meeting_id", "scheduled_flag", "emergency_flag"], "event_table")
    announcements = [pd.Timestamp(m).date() for m in event_table["meeting_id"].tolist()]
    scheduled = [
        pd.Timestamp(m).date()
        for m in event_table.loc[event_table["scheduled_flag"], "meeting_id"].tolist()
    ]
    rows: list[dict] = []
    skipped: list[tuple[str, str, str]] = []
    for announcement in scheduled:
        for horizon in horizons:
            try:
                result = market_probabilities(
                    announcement,
                    horizon,
                    settlements,
                    policy,
                    announcements,
                    effr=effr,
                    wedge_version=wedge_version,
                )
            except ValidationError as error:
                skipped.append((announcement.isoformat(), horizon, str(error)))
                continue
            for outcome_mid, probability in result.probabilities.items():
                rows.append(
                    {
                        "meeting_id": result.meeting_id,
                        "horizon": horizon,
                        "forecast_timestamp_et": result.forecast_timestamp,
                        "outcome_mid": outcome_mid,
                        "probability": probability,
                        "current_mid": result.current_mid,
                        "expected_post_mid": result.expected_post_mid,
                        "expected_delta_bp": result.expected_delta_bp,
                        "omega": result.omega,
                        "wedge_version": wedge_version,
                        "start_rate_estimator": result.start_rate_estimator,
                        "post_rate_estimator": result.post_rate_estimator,
                        "next_meeting_expected_delta_bp": result.next_meeting_expected_delta_bp,
                    }
                )
    for meeting_id, horizon, reason in skipped:
        log.warning("skipped %s %s: %s", meeting_id, horizon, reason)
    require(bool(rows), "no (meeting, horizon) could be priced - check settlement coverage")
    table = pd.DataFrame(rows)
    sums = table.groupby(["meeting_id", "horizon"])["probability"].sum()
    require(
        bool((sums - 1.0).abs().le(1e-6).all()),
        "market probability vectors do not all sum to 1",
    )
    return table


def main() -> int:
    setup_logging()
    event_table = pd.read_parquet(REPO_ROOT / "data" / "processed" / "fomc_event_table.parquet")
    policy = load_policy_series()
    effr = load_effr_series()
    settlements = load_zq_settlements()  # fails loudly when no contract files exist
    table = build_market_probability_table(event_table, settlements, policy, effr=effr)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUTPUT_PATH, index=False)
    pairs = table.groupby(["meeting_id", "horizon"]).ngroups
    log.info("wrote %s (%d meeting-horizon vectors)", OUTPUT_PATH, pairs)
    print(f"{pairs} meeting-horizon probability vectors -> {OUTPUT_PATH.relative_to(REPO_ROOT)}")
    print("Gate: validate against CME FedWatch in notebooks/03_fedwatch_replication.ipynb (§20).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
