"""Offline synthetic tests for the section 17 event study: signal sign and
direction, the strict threshold gate, validation-only theta selection, cost
scenarios, summary statistics, entry/exit price legs, and the no-Kelly /
caveat-separation rules.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.pnl_event_study import (
    CAVEAT,
    COST_SCENARIOS_BP,
    entry_exit_prices,
    event_pnl,
    max_drawdown_bps,
    run_event_study,
    select_threshold,
    signal_bp,
    summarize,
)
from src.utils.dates import et_timestamp


def trade_row(
    meeting: str, model_mid: float, market_mid: float, entry: float, exit_price: float
) -> dict:
    return {
        "meeting_id": meeting,
        "expected_mid_model": model_mid,
        "expected_mid_market": market_mid,
        "entry_price": entry,
        "exit_price": exit_price,
    }


# ---------------------------------------------------------------------------
# Signal sign and trade direction.
# ---------------------------------------------------------------------------


def test_signal_sign_convention() -> None:
    assert signal_bp(4.30, 4.20) == pytest.approx(+10.0)  # model more hawkish
    assert signal_bp(4.10, 4.20) == pytest.approx(-10.0)  # model more dovish
    assert signal_bp(4.20, 4.20) == 0.0


def test_hawkish_signal_shorts_zq_and_profits_when_price_falls() -> None:
    trades = pd.DataFrame([trade_row("2025-06-18", 4.30, 4.20, 95.70, 95.60)])
    per_trade = event_pnl(trades, theta_bp=5.0, cost_bp=0.0)
    assert per_trade.iloc[0]["direction"] == "short_zq"
    assert per_trade.iloc[0]["gross_bp"] == pytest.approx(+10.0)  # (entry - exit) * 100
    # the same short LOSES when the price rises:
    rising = pd.DataFrame([trade_row("2025-07-30", 4.30, 4.20, 95.70, 95.80)])
    assert event_pnl(rising, 5.0, 0.0).iloc[0]["gross_bp"] == pytest.approx(-10.0)


def test_dovish_signal_longs_zq() -> None:
    trades = pd.DataFrame([trade_row("2025-06-18", 4.10, 4.20, 95.70, 95.80)])
    per_trade = event_pnl(trades, theta_bp=5.0, cost_bp=0.0)
    assert per_trade.iloc[0]["direction"] == "long_zq"
    assert per_trade.iloc[0]["gross_bp"] == pytest.approx(+10.0)  # (exit - entry) * 100


# ---------------------------------------------------------------------------
# The threshold gate: trade only when |s| > theta, strictly.
# ---------------------------------------------------------------------------


def test_threshold_gate_is_strict() -> None:
    trades = pd.DataFrame(
        [
            trade_row("m1", 4.225, 4.20, 95.7, 95.7),  # |s| = 2.5
            trade_row("m2", 4.30, 4.20, 95.7, 95.7),  # |s| = 10  (== theta: sits out)
            trade_row("m3", 4.05, 4.20, 95.7, 95.7),  # |s| = 15
        ]
    )
    traded = event_pnl(trades, theta_bp=10.0, cost_bp=0.0)
    assert traded["meeting_id"].tolist() == ["m3"]
    assert len(event_pnl(trades, theta_bp=0.0, cost_bp=0.0)) == 3


def test_missing_price_legs_never_trade() -> None:
    trades = pd.DataFrame(
        [
            trade_row("m1", 4.40, 4.20, np.nan, 95.6),
            trade_row("m2", 4.40, 4.20, 95.7, np.nan),
            trade_row("m3", 4.40, 4.20, 95.7, 95.6),
        ]
    )
    traded = event_pnl(trades, theta_bp=5.0, cost_bp=0.0)
    assert traded["meeting_id"].tolist() == ["m3"]


# ---------------------------------------------------------------------------
# Theta from validation only; refuse to trade when nothing is profitable.
# ---------------------------------------------------------------------------


def validation_frame() -> pd.DataFrame:
    """Small signals are coin flips that lose to costs; big signals win."""
    rows = []
    for i, (signal, win) in enumerate(
        [(3, False), (-3, True), (4, False), (-4, False), (15, True), (-18, True), (20, True)]
    ):
        model_mid = 4.20 + signal / 100.0
        move = 0.05 if win == (signal > 0) else -0.05  # price falls when shorts should win
        rows.append(trade_row(f"v{i}", model_mid, 4.20, 95.70, 95.70 - move))
    return pd.DataFrame(rows)


def test_threshold_selected_on_validation_filters_noise() -> None:
    theta = select_threshold(validation_frame(), thresholds_bp=(0.0, 5.0, 10.0))
    assert theta == 10.0  # keeps the three big winners, drops the noisy small ones


def test_no_profitable_threshold_means_no_trading() -> None:
    losers = pd.DataFrame(
        [trade_row(f"v{i}", 4.40, 4.20, 95.70, 95.80) for i in range(5)]  # shorts, price rises
    )
    assert select_threshold(losers, thresholds_bp=(0.0, 5.0)) is None
    study = run_event_study(losers, losers)
    assert study["theta_bp"] is None
    assert all(s["n_trades"] == 0 for s in study["scenarios"].values())


# ---------------------------------------------------------------------------
# Costs, summary statistics, and the run wrapper.
# ---------------------------------------------------------------------------


def test_cost_scenarios_monotonically_reduce_pnl() -> None:
    trades = pd.DataFrame([trade_row("m1", 4.40, 4.20, 95.70, 95.55)])  # +15 gross
    nets = {
        name: event_pnl(trades, 5.0, cost).iloc[0]["net_bp"]
        for name, cost in COST_SCENARIOS_BP.items()
    }
    assert nets["zero"] == pytest.approx(15.0)
    assert nets["zero"] > nets["conservative"] > nets["stressed"]
    assert nets["conservative"] == pytest.approx(14.0)


def test_summary_statistics_hand_check() -> None:
    per_trade = pd.DataFrame({"net_bp": [10.0, -20.0, 5.0]})
    stats = summarize(per_trade, n_meetings=6)
    assert stats["n_trades"] == 3
    assert stats["turnover"] == pytest.approx(0.5)
    assert stats["bps_per_trade"] == pytest.approx(-5.0 / 3)
    assert stats["hit_rate"] == pytest.approx(2 / 3)
    assert stats["max_drawdown_bps"] == pytest.approx(20.0)  # peak +10 -> trough -10
    assert stats["caveat"] == CAVEAT


def test_max_drawdown_edge_cases() -> None:
    assert max_drawdown_bps(np.array([])) == 0.0
    assert max_drawdown_bps(np.array([5.0, 5.0])) == 0.0  # monotone up: no drawdown
    assert max_drawdown_bps(np.array([-5.0, -5.0])) == pytest.approx(10.0)


def test_run_event_study_selects_on_validation_and_scores_test() -> None:
    test_frame = pd.DataFrame(
        [
            trade_row("t1", 4.40, 4.20, 95.70, 95.55),  # short, wins 15 gross
            trade_row("t2", 4.22, 4.20, 95.70, 95.90),  # |s|=2 below theta: no trade
        ]
    )
    study = run_event_study(validation_frame(), test_frame, thresholds_bp=(0.0, 5.0, 10.0))
    assert study["theta_bp"] == 10.0
    conservative = study["scenarios"]["conservative"]
    assert conservative["n_trades"] == 1
    assert conservative["bps_per_trade"] == pytest.approx(14.0)
    assert conservative["n_meetings"] == 2
    assert study["caveat"] == CAVEAT


# ---------------------------------------------------------------------------
# Entry/exit legs from settlements (chokepoint on entry, post-event exit).
# ---------------------------------------------------------------------------


def test_entry_uses_chokepoint_and_exit_is_first_post_announcement_print() -> None:
    announcement = dt.date(2025, 6, 18)
    settlements = pd.DataFrame(
        [
            {
                "contract_year": 2025,
                "contract_month": 6,
                "date": pd.Timestamp("2025-06-16"),
                "settle": 95.68,
            },
            {
                "contract_year": 2025,
                "contract_month": 6,
                "date": pd.Timestamp("2025-06-17"),
                "settle": 95.70,
            },
            {
                "contract_year": 2025,
                "contract_month": 6,
                "date": pd.Timestamp("2025-06-18"),
                "settle": 95.55,
            },  # announcement-day print: NEVER entry, ALWAYS the exit
            {
                "contract_year": 2025,
                "contract_month": 6,
                "date": pd.Timestamp("2025-06-19"),
                "settle": 95.50,
            },
        ]
    )
    forecast = et_timestamp(dt.date(2025, 6, 17), dt.time(16, 0))
    legs = entry_exit_prices(settlements, 2025, 6, announcement, forecast)
    assert legs == (95.70, 95.55)
    missing_exit = settlements[settlements["date"] < pd.Timestamp("2025-06-18")]
    assert entry_exit_prices(missing_exit, 2025, 6, announcement, forecast) is None


# ---------------------------------------------------------------------------
# No Kelly, and the section 17 separation is stamped on outputs.
# ---------------------------------------------------------------------------


def test_no_kelly_sizing_anywhere() -> None:
    source = Path("src/evaluation/pnl_event_study.py").read_text(encoding="utf-8").lower()
    assert "def kelly" not in source and "kelly_fraction" not in source
    assert "no kelly" in source  # the rule is stated, not just absent


def test_caveat_keeps_the_three_claims_separate() -> None:
    for phrase in ("forecast quality", "event p&l", "risk-premium"):
        assert phrase.lower() in CAVEAT.lower()
    assert "not proof of scalable alpha" in CAVEAT.lower()


# ---------------------------------------------------------------------------
# Real-data assembly helpers: expected mids and the trades frame.
# ---------------------------------------------------------------------------


def test_expected_mid_from_probs_hand_check() -> None:
    from src.evaluation.pnl_event_study import expected_mid_from_probs
    from src.features.market_features import MOVE_GRID_BP

    probs = np.zeros((2, len(MOVE_GRID_BP)))
    hold = MOVE_GRID_BP.index(0)
    probs[0, hold] = 1.0  # certain hold
    probs[1, hold] = 0.6
    probs[1, hold + 1] = 0.4  # 40% on +25bp
    mids = expected_mid_from_probs(probs, np.array([4.375, 4.375]))
    assert mids[0] == pytest.approx(4.375)
    assert mids[1] == pytest.approx(4.375 + 0.4 * 0.25)


def test_build_trades_frame_uses_chokepoint_entry_and_post_event_exit() -> None:
    from src.evaluation.pnl_event_study import build_trades_frame
    from src.features.market_features import MOVE_GRID_BP

    hold = MOVE_GRID_BP.index(0)
    frame = pd.DataFrame(
        {
            "meeting_id": ["2025-06-18"],
            "current_mid": [4.375],
            "market_expected_mid": [4.325],  # market leans cut
            "forecast_timestamp_et": [et_timestamp(dt.date(2025, 6, 17), dt.time(16, 0))],
        }
    )
    probs = np.zeros((1, len(MOVE_GRID_BP)))
    probs[0, hold] = 1.0  # model says hold -> hawkish vs market
    settlements = pd.DataFrame(
        {
            "contract_year": 2025,
            "contract_month": 6,
            "date": pd.to_datetime(["2025-06-16", "2025-06-17", "2025-06-18"]),
            "settle": [95.68, 95.70, 95.55],  # announcement-day print: exit, never entry
        }
    )
    trades = build_trades_frame(frame, probs, ["2025-06-18"], settlements)
    row = trades.iloc[0]
    assert row["expected_mid_model"] == pytest.approx(4.375)
    assert row["expected_mid_market"] == pytest.approx(4.325)
    assert (row["entry_price"], row["exit_price"]) == (95.70, 95.55)
    # a meeting with no post-announcement settlement keeps NaN legs (no trade)
    no_exit = settlements[settlements["date"] < pd.Timestamp("2025-06-18")]
    trades2 = build_trades_frame(frame, probs, ["2025-06-18"], no_exit)
    assert np.isnan(trades2.iloc[0]["entry_price"]) and np.isnan(trades2.iloc[0]["exit_price"])
