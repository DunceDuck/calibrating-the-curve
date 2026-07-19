"""SECONDARY unit-notional event-study P&L (plan section 17). Not the headline.

Signal per meeting:  s_i = E_model[Y_i] - E_market[Y_i]  (basis points).
``s_i > 0``: the model is more hawkish than the market -> SHORT ZQ (prices
fall when rates rise); ``s_i < 0`` -> LONG ZQ. Trade only when
``|s_i| > theta``, with theta chosen on VALIDATION data only (grid search on
total net P&L at conservative costs; if no threshold is profitable on
validation, the study trades NOTHING - refusing to trade beats manufacturing
alpha). Position size is a FIXED unit notional - no Kelly sizing, anywhere.

Trade mechanics: entry at the latest settlement usable at the forecast
timestamp (through the section 6 chokepoint - an announcement-day settlement
can never be an ENTRY); exit at the first settlement on/after the
announcement date (the announcement-day 15:00 ET print - post-event data is
exactly what an exit is). One ZQ point = 100 bp, so
``pnl_bp = +/-(entry - exit) * 100 - cost``.

Reported per cost scenario (0 / conservative / stressed, in bp per round
trip): bps/trade, hit rate, max drawdown of the cumulative net path, and
turnover (trades / meetings).

THE SECTION 17 SEPARATION, attached to every output: this is an event-study
translation of probability disagreement, NOT proof of scalable alpha.
(1) forecast quality lives in the section 14 tables; (2) THIS is tradable
event P&L under explicit cost assumptions; (3) apparent edge must still
survive the risk-premium-adjusted benchmark (section 9) before it may be
interpreted as information rather than harvested premium.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from src.market.fedwatch_replication import latest_usable_price
from src.utils.logging import get_logger
from src.utils.validation import require, require_columns

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Round-trip transaction-cost scenarios in bp (ZQ tick = 0.5 bp; a crossed
#: spread each way plus slippage motivates the conservative/stressed levels).
COST_SCENARIOS_BP = {"zero": 0.0, "conservative": 1.0, "stressed": 2.5}

#: Candidate trade thresholds (bp) searched on validation only.
DEFAULT_THRESHOLDS_BP = (0.0, 2.5, 5.0, 7.5, 10.0, 15.0, 20.0)

TRADE_COLUMNS = (
    "meeting_id",
    "expected_mid_model",
    "expected_mid_market",
    "entry_price",
    "exit_price",
)

CAVEAT = (
    "SECONDARY event study (plan section 17): a unit-notional translation of "
    "probability disagreement, NOT proof of scalable alpha. Forecast quality, "
    "tradable event P&L, and risk-premium interpretation are three separate "
    "claims - edge must also survive the risk-premium-adjusted benchmark "
    "(section 9) before being read as information."
)

log = get_logger("evaluation.pnl_event_study")


def signal_bp(expected_mid_model: float, expected_mid_market: float) -> float:
    """s_i = E_model[Y_i] - E_market[Y_i], in basis points."""
    return (expected_mid_model - expected_mid_market) * 100.0


def expected_mid_from_probs(probabilities: np.ndarray, current_mid: np.ndarray) -> np.ndarray:
    """E[post-meeting midpoint], %: current mid plus the probability-weighted move."""
    from src.features.market_features import MOVE_GRID_BP

    probabilities = np.asarray(probabilities, dtype=float)
    grid = np.array(MOVE_GRID_BP, dtype=float)
    require(
        probabilities.ndim == 2 and probabilities.shape[1] == len(grid),
        f"probability matrix must be (n, {len(grid)})",
    )
    return np.asarray(current_mid, dtype=float) + (probabilities @ grid) / 100.0


def build_trades_frame(
    frame: pd.DataFrame,
    model_probabilities: np.ndarray,
    meeting_ids: list[str],
    settlements: pd.DataFrame,
) -> pd.DataFrame:
    """One candidate trade per pooled meeting: signal legs + price legs.

    ``frame`` is the assembled model frame (needs meeting_id, current_mid,
    market_expected_mid, forecast_timestamp_et); ``model_probabilities`` are
    the pooled predictions aligned with ``meeting_ids``. Entry goes through
    the section 6 chokepoint at the row's forecast timestamp; exit is the
    first settlement on/after the announcement. Missing price legs stay NaN -
    ``event_pnl`` never trades them.
    """
    require_columns(
        frame,
        ["meeting_id", "current_mid", "market_expected_mid", "forecast_timestamp_et"],
        "trades source frame",
    )
    indexed = frame.set_index("meeting_id")
    require(
        not indexed.index.duplicated().any(),
        "duplicate meetings in the trades source frame",
    )
    rows = indexed.loc[list(meeting_ids)]
    model_mid = expected_mid_from_probs(
        model_probabilities, rows["current_mid"].to_numpy(dtype=float)
    )
    trades = []
    for (meeting_id, row), expected_model in zip(rows.iterrows(), model_mid, strict=True):
        announcement = dt.date.fromisoformat(str(meeting_id))
        legs = entry_exit_prices(
            settlements,
            announcement.year,
            announcement.month,
            announcement,
            pd.Timestamp(row["forecast_timestamp_et"]),
        )
        entry, exit_price = legs if legs is not None else (float("nan"), float("nan"))
        trades.append(
            {
                "meeting_id": str(meeting_id),
                "expected_mid_model": float(expected_model),
                "expected_mid_market": float(row["market_expected_mid"]),
                "entry_price": entry,
                "exit_price": exit_price,
            }
        )
    return pd.DataFrame(trades, columns=list(TRADE_COLUMNS))


def entry_exit_prices(
    settlements: pd.DataFrame,
    contract_year: int,
    contract_month: int,
    announcement_date: dt.date,
    forecast_timestamp: dt.datetime,
) -> tuple[float, float] | None:
    """(entry, exit) for one meeting's trade, or None if either leg is missing.

    Entry goes through the section 6 chokepoint (never an announcement-day
    print); exit is the FIRST settlement dated on/after the announcement -
    post-event by definition, which is precisely what an exit should be.
    """
    entry = latest_usable_price(
        settlements, contract_year, contract_month, announcement_date, forecast_timestamp
    )
    if entry is None:
        return None
    contract = settlements[
        (settlements["contract_year"] == contract_year)
        & (settlements["contract_month"] == contract_month)
    ].copy()
    contract["date"] = pd.to_datetime(contract["date"])
    post = contract[contract["date"].dt.date >= announcement_date].sort_values("date")
    if post.empty:
        return None
    return entry[0], float(post["settle"].iloc[0])


def event_pnl(trades: pd.DataFrame, theta_bp: float, cost_bp: float) -> pd.DataFrame:
    """Per-trade net P&L for one threshold and one cost scenario.

    Rows with ``|signal| <= theta`` or a missing price leg never trade -
    strict inequality, so the boundary case sits out. Direction: signal > 0
    (model more hawkish) -> short ZQ -> profit when the price falls.
    """
    require_columns(trades, list(TRADE_COLUMNS), "trades frame")
    require(theta_bp >= 0 and cost_bp >= 0, "theta and cost must be non-negative")
    signals = (
        trades["expected_mid_model"].astype(float) - trades["expected_mid_market"].astype(float)
    ) * 100.0
    priced = trades["entry_price"].notna() & trades["exit_price"].notna()
    tradeable = (signals.abs() > theta_bp) & priced
    rows = []
    for index in trades.index[tradeable]:
        signal = float(signals.loc[index])
        entry = float(trades.loc[index, "entry_price"])
        exit_price = float(trades.loc[index, "exit_price"])
        direction = "short_zq" if signal > 0 else "long_zq"
        gross = (entry - exit_price if signal > 0 else exit_price - entry) * 100.0
        rows.append(
            {
                "meeting_id": trades.loc[index, "meeting_id"],
                "signal_bp": signal,
                "direction": direction,
                "entry_price": entry,
                "exit_price": exit_price,
                "gross_bp": gross,
                "net_bp": gross - cost_bp,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "meeting_id",
            "signal_bp",
            "direction",
            "entry_price",
            "exit_price",
            "gross_bp",
            "net_bp",
        ],
    )


def max_drawdown_bps(net_bp: np.ndarray) -> float:
    """Max peak-to-trough decline of the cumulative net P&L path (bp)."""
    if len(net_bp) == 0:
        return 0.0
    cumulative = np.cumsum(np.asarray(net_bp, dtype=float))
    running_peak = np.maximum.accumulate(np.concatenate([[0.0], cumulative]))[1:]
    return float((running_peak - cumulative).max())


def summarize(per_trade: pd.DataFrame, n_meetings: int) -> dict:
    """Section 17 outputs: bps/trade, hit rate, drawdown, turnover (+ caveat)."""
    require(n_meetings > 0, "n_meetings must be positive")
    net = per_trade["net_bp"].to_numpy(dtype=float) if not per_trade.empty else np.array([])
    return {
        "n_meetings": int(n_meetings),
        "n_trades": int(len(net)),
        "turnover": float(len(net) / n_meetings),
        "bps_per_trade": float(net.mean()) if len(net) else float("nan"),
        "total_bps": float(net.sum()),
        "hit_rate": float((net > 0).mean()) if len(net) else float("nan"),
        "max_drawdown_bps": max_drawdown_bps(net),
        "caveat": CAVEAT,
    }


def select_threshold(
    validation_trades: pd.DataFrame,
    thresholds_bp: tuple[float, ...] = DEFAULT_THRESHOLDS_BP,
    cost_bp: float = COST_SCENARIOS_BP["conservative"],
) -> float | None:
    """Theta from VALIDATION data only: maximize total net P&L at conservative
    costs; ties break toward the LARGER threshold (trade less). Returns None -
    trade nothing - when no threshold is profitable on validation."""
    require(bool(thresholds_bp), "empty threshold grid")
    best_theta, best_total = None, 0.0
    for theta in sorted(thresholds_bp):
        total = float(event_pnl(validation_trades, theta, cost_bp)["net_bp"].sum())
        if total > best_total or (best_theta is not None and total == best_total):
            best_theta, best_total = theta, total
    if best_theta is None:
        log.warning("no threshold earns positive validation P&L - the study trades nothing")
    return best_theta


def run_event_study(
    validation_trades: pd.DataFrame,
    test_trades: pd.DataFrame,
    thresholds_bp: tuple[float, ...] = DEFAULT_THRESHOLDS_BP,
    cost_scenarios_bp: dict[str, float] | None = None,
) -> dict:
    """Select theta on validation, evaluate the TEST period once per scenario."""
    costs = cost_scenarios_bp or COST_SCENARIOS_BP
    theta = select_threshold(validation_trades, thresholds_bp)
    scenarios = {}
    for name, cost in costs.items():
        per_trade = (
            event_pnl(test_trades, theta, cost)
            if theta is not None
            else pd.DataFrame(columns=["net_bp"])
        )
        scenarios[name] = summarize(per_trade, n_meetings=len(test_trades))
    return {"theta_bp": theta, "scenarios": scenarios, "caveat": CAVEAT}


def main() -> int:
    raise NotImplementedError(
        "the real event study runs in notebooks/05_walk_forward_results.ipynb "
        "(section 17 cells): validation trades via "
        "walk_forward.validation_predictions, test trades via the pooled "
        "out-of-sample predictions, both through build_trades_frame"
    )


if __name__ == "__main__":
    raise SystemExit(main())
