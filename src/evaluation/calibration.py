"""Calibration ASSESSMENT of predicted distributions (plan sections 12, 14).

Reliability curves and expected calibration error for model and market
probabilities. Distinct from ``src.models.market_calibration``, which FITS
calibration maps inside walk-forward folds - this module only measures.
ECE itself is canonical in ``src.evaluation.scoring`` and re-exported here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.scoring import (
    DEFAULT_ECE_BINS,
    expected_calibration_error,
)
from src.models.market_calibration import validate_rows
from src.utils.validation import require

__all__ = ["expected_calibration_error", "reliability_curve", "calibration_summary"]


def reliability_curve(
    probabilities: np.ndarray,
    outcome_index: np.ndarray | list[int],
    n_bins: int = DEFAULT_ECE_BINS,
) -> pd.DataFrame:
    """Top-label reliability curve: one row per non-empty confidence bin.

    Columns: bin_low, bin_high, confidence (mean max-probability in the bin),
    accuracy (share of meetings whose realized outcome was the top label),
    count, and gap = accuracy - confidence (negative = overconfident).
    """
    matrix = validate_rows(probabilities)
    outcomes = np.asarray(outcome_index, dtype=int)
    require(
        outcomes.ndim == 1 and len(outcomes) == matrix.shape[0],
        "outcome_index must be one integer per meeting",
    )
    confidence = matrix.max(axis=1)
    correct = (matrix.argmax(axis=1) == outcomes).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        in_bin = (confidence > low) & (confidence <= high)
        if not in_bin.any():
            continue
        bin_confidence = float(confidence[in_bin].mean())
        bin_accuracy = float(correct[in_bin].mean())
        rows.append(
            {
                "bin_low": float(low),
                "bin_high": float(high),
                "confidence": bin_confidence,
                "accuracy": bin_accuracy,
                "count": int(in_bin.sum()),
                "gap": bin_accuracy - bin_confidence,
            }
        )
    require(bool(rows), "no meetings landed in any confidence bin")
    return pd.DataFrame(rows)


def calibration_summary(
    probabilities: np.ndarray,
    outcome_index: np.ndarray | list[int],
    n_bins: int = DEFAULT_ECE_BINS,
) -> dict:
    """ECE plus the reliability curve and the worst bin gap, in one call."""
    curve = reliability_curve(probabilities, outcome_index, n_bins)
    return {
        "ece": expected_calibration_error(probabilities, outcome_index, n_bins),
        "max_abs_gap": float(curve["gap"].abs().max()),
        "curve": curve,
    }
