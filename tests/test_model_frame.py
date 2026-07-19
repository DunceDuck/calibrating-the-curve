"""Offline tests for the real model-frame assembly (src/features/model_frame.py)
and the availability-aware ablation sequence reduction. Synthetic fixtures only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.ablation import ABLATION_SEQUENCE, runnable_sequence, usable_columns
from src.features.market_features import MOVE_GRID_BP, PROB_COLUMNS
from src.features.model_frame import assemble_model_frame, outcome_index
from src.utils.validation import ValidationError

HOLD = MOVE_GRID_BP.index(0)
MEETINGS = ["2024-06-12", "2024-07-31", "2024-09-18"]
DELTAS = [0.0, 0.0, -50.0]
PRE_MIDS = [5.375, 5.375, 5.375]


def market_fixture() -> pd.DataFrame:
    rows = []
    for meeting, pre_mid in zip(MEETINGS, PRE_MIDS, strict=True):
        probs = np.full(len(MOVE_GRID_BP), 0.0)
        probs[HOLD] = 0.8
        probs[HOLD - 2] = 0.2  # 20% on a 50bp cut
        expected_delta = float(np.array(MOVE_GRID_BP) @ probs)
        rows.append(
            {
                "meeting_id": meeting,
                "horizon": "T-1d",
                "forecast_timestamp_et": pd.Timestamp(meeting, tz="America/New_York")
                - pd.Timedelta(days=1),
                **dict(zip(PROB_COLUMNS, probs, strict=True)),
                "market_expected_mid": pre_mid + expected_delta / 100.0,
                "market_expected_delta_bp": expected_delta,
                "market_entropy": 0.5,
                "market_max_prob": 0.8,
            }
        )
    return pd.DataFrame(rows)


def macro_fixture() -> pd.DataFrame:
    # Only the first two meetings have macro rows; one column is all-NaN.
    return pd.DataFrame(
        {
            "meeting_id": MEETINGS[:2],
            "horizon": "T-1d",
            "forecast_timestamp_et": pd.to_datetime(MEETINGS[:2]),
            "core_cpi_yoy": [3.4, 3.3],
            "core_cpi_nowcast_residual": [np.nan, np.nan],
        }
    )


def events_fixture(pre_mids: list[float] | None = None) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "meeting_id": MEETINGS,
            "scheduled_flag": True,
            "sep_flag": [True, False, True],
            "pre_target_mid": pre_mids or PRE_MIDS,
            "delta_mid_bp": DELTAS,
        }
    )


def test_assembles_labels_joins_and_reports() -> None:
    frame, report = assemble_model_frame(
        "T-1d",
        market=market_fixture(),
        macro=macro_fixture(),
        events=events_fixture(),
        documents=None,
        sep=None,
    )
    assert len(frame) == 3
    assert frame["outcome_idx"].tolist() == [HOLD, HOLD, HOLD - 2]
    assert frame["current_mid"].tolist() == PRE_MIDS
    # macro joined where present, reported where absent
    assert frame["core_cpi_yoy"].notna().tolist() == [True, True, False]
    assert "macro" in report and "2024-09-18" in report["macro"]
    assert "macro_empty_columns" in report  # the all-NaN residual column
    # regime block landed
    for column in ("easing_cycle_flag", "sep_meeting_flag", "market_uncertain_flag"):
        assert column in frame.columns
    assert frame["market_uncertain_flag"].tolist() == [1.0, 1.0, 1.0]  # max prob 0.8 < 0.9


def test_current_mid_must_match_pre_target_mid() -> None:
    with pytest.raises(ValidationError, match="pre_target_mid"):
        assemble_model_frame(
            "T-1d",
            market=market_fixture(),
            macro=macro_fixture(),
            events=events_fixture(pre_mids=[5.375, 5.125, 5.375]),
            documents=None,
            sep=None,
        )


def test_off_grid_label_fails_loudly() -> None:
    assert outcome_index(-50.0, "m") == HOLD - 2
    with pytest.raises(ValidationError, match="not on the move grid"):
        outcome_index(-87.5, "2008-12-16")


def test_runnable_sequence_drops_steps_with_no_usable_added_columns() -> None:
    frame, _ = assemble_model_frame(
        "T-1d",
        market=market_fixture(),
        macro=macro_fixture(),
        events=events_fixture(),
        documents=None,
        sep=None,
    )
    sequence, dropped = runnable_sequence(frame)
    kept = [step for step, _ in sequence]
    assert kept[:3] == ["market_raw", "market_calibrated", "market_plus_macro_vintages"]
    # residuals column exists but is all-NaN -> not usable -> step dropped
    assert "market_plus_macro_residuals" in dropped
    assert "market_plus_communication" in dropped
    # sep step survives via sep_meeting_flag (calendar knowledge, regime block)
    assert "market_plus_sep_residuals" in kept and "full_model" in kept
    assert "core_cpi_nowcast_residual" not in usable_columns(frame)
    # with every family populated, nothing is dropped
    full = frame.copy()
    from src.evaluation.ablation import feature_families

    for _family, columns in feature_families().items():
        for column in columns:
            if (
                "*" not in column
                and column not in full.columns
                or (column in full.columns and full[column].isna().all())
            ):
                full[column] = 1.0
    full_sequence, full_dropped = runnable_sequence(full)
    assert full_dropped == {}
    assert [s for s, _ in full_sequence] == [s for s, _ in ABLATION_SEQUENCE]
