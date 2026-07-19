"""Uncertainty-bucketed evaluation (plan section 15).

Many FOMC meetings are easy holds; a model can look good by predicting the
obvious. Metrics are therefore reported separately for every section 15
bucket - the headline likely comes from the UNCERTAIN buckets:

    all_scheduled, market_uncertain (max prob < 0.90), very_uncertain
    (< 0.75), hike_cut_cycle, sep_meetings, non_sep_meetings,
    tightening_cycles, easing_cycles, zlb_near_zlb, inflation_shock_2022

Bucket membership comes from point-in-time feature columns (market_max_prob,
cycle/zlb/sep flags) plus the meeting year for the 2022 stress bucket; NaN
flags never qualify a meeting for a bucket.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.scoring import (
    brier_score,
    expected_calibration_error,
    per_meeting_log_loss,
    ranked_probability_score,
)
from src.utils.validation import require, require_columns

#: Section 15 thresholds (mirrored in configs/evaluation.yaml).
MARKET_UNCERTAIN_THRESHOLD = 0.90
VERY_UNCERTAIN_THRESHOLD = 0.75

BUCKET_NAMES = (
    "all_scheduled",
    "market_uncertain",
    "very_uncertain",
    "hike_cut_cycle",
    "sep_meetings",
    "non_sep_meetings",
    "tightening_cycles",
    "easing_cycles",
    "zlb_near_zlb",
    "inflation_shock_2022",
)

REQUIRED_COLUMNS = (
    "meeting_id",
    "market_max_prob",
    "sep_meeting_flag",
    "easing_cycle_flag",
    "tightening_cycle_flag",
    "zlb_flag",
)


def bucket_masks(
    frame: pd.DataFrame,
    market_uncertain_threshold: float = MARKET_UNCERTAIN_THRESHOLD,
    very_uncertain_threshold: float = VERY_UNCERTAIN_THRESHOLD,
) -> dict[str, np.ndarray]:
    """Boolean membership per section 15 bucket, aligned to ``frame`` rows."""
    require_columns(frame, list(REQUIRED_COLUMNS), "bucket frame")
    max_prob = frame["market_max_prob"].to_numpy(dtype=float)
    easing = frame["easing_cycle_flag"].to_numpy(dtype=float) == 1.0
    tightening = frame["tightening_cycle_flag"].to_numpy(dtype=float) == 1.0
    sep = frame["sep_meeting_flag"].to_numpy(dtype=float) == 1.0
    zlb = frame["zlb_flag"].to_numpy(dtype=float) == 1.0
    years = np.array([pd.Timestamp(m).year for m in frame["meeting_id"]])
    with np.errstate(invalid="ignore"):  # NaN max_prob -> not in the bucket
        uncertain = max_prob < market_uncertain_threshold
        very_uncertain = max_prob < very_uncertain_threshold
    uncertain &= np.isfinite(max_prob)
    very_uncertain &= np.isfinite(max_prob)
    return {
        "all_scheduled": np.ones(len(frame), dtype=bool),
        "market_uncertain": uncertain,
        "very_uncertain": very_uncertain,
        "hike_cut_cycle": easing | tightening,
        "sep_meetings": sep,
        "non_sep_meetings": ~sep,
        "tightening_cycles": tightening,
        "easing_cycles": easing,
        "zlb_near_zlb": zlb,
        "inflation_shock_2022": years == 2022,
    }


def bucketed_scores(
    frame: pd.DataFrame,
    probabilities_by_model: dict[str, np.ndarray],
    outcome_column: str = "outcome_idx",
    raw_market_model: str | None = "market_raw",
    calibrated_model: str | None = "market_calibrated",
    min_meetings: int = 3,
) -> pd.DataFrame:
    """Tidy table: one row per (bucket, model) with section 14 metrics.

    Buckets smaller than ``min_meetings`` report their size but NaN metrics -
    a two-meeting bucket average is noise dressed as a number. Delta log loss
    is reported against the raw and calibrated market models when their
    predictions are present in ``probabilities_by_model``.
    """
    require_columns(frame, [outcome_column], "bucket frame")
    outcomes = frame[outcome_column].to_numpy(dtype=int)
    for name, probabilities in probabilities_by_model.items():
        require(
            probabilities.shape[0] == len(frame),
            f"{name}: {probabilities.shape[0]} prediction rows for {len(frame)} meetings",
        )
    masks = bucket_masks(frame)
    rows = []
    for bucket, mask in masks.items():
        for model, probabilities in probabilities_by_model.items():
            row: dict[str, object] = {"bucket": bucket, "model": model, "n": int(mask.sum())}
            if mask.sum() >= min_meetings:
                subset, y = probabilities[mask], outcomes[mask]
                model_ll = per_meeting_log_loss(subset, y)
                row["log_loss"] = float(model_ll.mean())
                row["brier"] = brier_score(subset, y)
                row["rps"] = ranked_probability_score(subset, y)
                row["ece"] = expected_calibration_error(subset, y)
                for benchmark_name, column in (
                    (raw_market_model, "delta_ll_vs_raw_nats"),
                    (calibrated_model, "delta_ll_vs_calibrated_nats"),
                ):
                    if benchmark_name and benchmark_name in probabilities_by_model:
                        benchmark_ll = per_meeting_log_loss(
                            probabilities_by_model[benchmark_name][mask], y
                        )
                        row[column] = float((model_ll - benchmark_ll).mean())
            else:
                for column in ("log_loss", "brier", "rps", "ece"):
                    row[column] = float("nan")
            rows.append(row)
    return pd.DataFrame(rows)
