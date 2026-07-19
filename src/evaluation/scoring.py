"""Proper probabilistic scoring rules (plan section 14).

Per-meeting log loss ``LL_i = -log p_i(y_i)``, paired delta log loss vs a
benchmark (negative = the model beats the benchmark) reported in nats AND
bits (bits = nats / ln 2), multiclass Brier score, ranked probability score
over the ORDERED move grid, and top-label expected calibration error.

All scorers take an (n_meetings, n_outcomes) probability matrix over the
shared move-bucket label space plus integer outcome indices, and validate
inputs loudly (rows must sum to 1). Probabilities below ``PROBABILITY_FLOOR``
are floored before taking logs - a documented convention so a market vector
with literal zero mass on the realized outcome yields a large finite penalty
instead of an infinite mean.
"""

from __future__ import annotations

import math

import numpy as np

from src.models.baselines import validate_probability_matrix
from src.utils.validation import require

PROBABILITY_FLOOR = 1e-10
DEFAULT_ECE_BINS = 10


def _validated(probabilities: np.ndarray, outcome_index: np.ndarray | list[int]):
    matrix = validate_probability_matrix(probabilities)
    outcomes = np.asarray(outcome_index, dtype=int)
    require(
        outcomes.ndim == 1 and len(outcomes) == matrix.shape[0],
        "outcome_index must be one integer per meeting",
    )
    require(
        bool((outcomes >= 0).all() and (outcomes < matrix.shape[1]).all()),
        "outcome indices outside the label grid",
    )
    return matrix, outcomes


def per_meeting_log_loss(
    probabilities: np.ndarray,
    outcome_index: np.ndarray | list[int],
    floor: float = PROBABILITY_FLOOR,
) -> np.ndarray:
    """LL_i = -log p_i(y_i) in nats, one value per meeting."""
    matrix, outcomes = _validated(probabilities, outcome_index)
    picked = matrix[np.arange(len(outcomes)), outcomes]
    return -np.log(np.clip(picked, floor, 1.0))


def delta_log_loss(
    model_probabilities: np.ndarray,
    benchmark_probabilities: np.ndarray,
    outcome_index: np.ndarray | list[int],
) -> np.ndarray:
    """Per-meeting LL_model - LL_benchmark (negative = model beats benchmark)."""
    model_ll = per_meeting_log_loss(model_probabilities, outcome_index)
    benchmark_ll = per_meeting_log_loss(benchmark_probabilities, outcome_index)
    return model_ll - benchmark_ll


def nats_to_bits(nats: float | np.ndarray) -> float | np.ndarray:
    """bits = nats / ln 2 (plan section 14)."""
    return nats / math.log(2.0)


def summarize_delta_log_loss(delta_nats: np.ndarray) -> dict[str, float]:
    """Mean paired delta-LL in both units (per meeting)."""
    mean_nats = float(np.mean(delta_nats))
    return {"mean_nats": mean_nats, "mean_bits": float(nats_to_bits(mean_nats))}


def brier_score(probabilities: np.ndarray, outcome_index: np.ndarray | list[int]) -> float:
    """Multiclass Brier: mean over meetings of sum_k (p_k - 1[y=k])^2."""
    matrix, outcomes = _validated(probabilities, outcome_index)
    one_hot = np.zeros_like(matrix)
    one_hot[np.arange(len(outcomes)), outcomes] = 1.0
    return float(((matrix - one_hot) ** 2).sum(axis=1).mean())


def ranked_probability_score(
    probabilities: np.ndarray, outcome_index: np.ndarray | list[int]
) -> float:
    """RPS over the ORDERED outcome grid: mean of sum_k (CDF_p - CDF_y)^2.

    Sensitive to distance in the ordered label space: predicting one bucket
    away scores better than predicting three buckets away (unlike log loss).
    """
    matrix, outcomes = _validated(probabilities, outcome_index)
    forecast_cdf = np.cumsum(matrix, axis=1)[:, :-1]  # last column is always 1
    one_hot = np.zeros_like(matrix)
    one_hot[np.arange(len(outcomes)), outcomes] = 1.0
    outcome_cdf = np.cumsum(one_hot, axis=1)[:, :-1]
    return float(((forecast_cdf - outcome_cdf) ** 2).sum(axis=1).mean())


def expected_calibration_error(
    probabilities: np.ndarray,
    outcome_index: np.ndarray | list[int],
    n_bins: int = DEFAULT_ECE_BINS,
) -> float:
    """Top-label ECE: bin meetings by max probability (confidence), average
    |accuracy - confidence| weighted by bin occupancy."""
    matrix, outcomes = _validated(probabilities, outcome_index)
    confidence = matrix.max(axis=1)
    predicted = matrix.argmax(axis=1)
    correct = (predicted == outcomes).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(outcomes)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        in_bin = (confidence > low) & (confidence <= high)
        if not in_bin.any():
            continue
        ece += (in_bin.sum() / total) * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def scoring_summary(
    probabilities: np.ndarray,
    outcome_index: np.ndarray | list[int],
    raw_market: np.ndarray | None = None,
    calibrated_market: np.ndarray | None = None,
) -> dict[str, float]:
    """One row of the section 14 core table: log loss, paired delta-LL vs the
    raw and calibrated market benchmarks (nats and bits), Brier, RPS, ECE."""
    row = {
        "log_loss": float(per_meeting_log_loss(probabilities, outcome_index).mean()),
        "brier": brier_score(probabilities, outcome_index),
        "rps": ranked_probability_score(probabilities, outcome_index),
        "ece": expected_calibration_error(probabilities, outcome_index),
    }
    if raw_market is not None:
        summary = summarize_delta_log_loss(delta_log_loss(probabilities, raw_market, outcome_index))
        row["delta_ll_vs_raw_nats"] = summary["mean_nats"]
        row["delta_ll_vs_raw_bits"] = summary["mean_bits"]
    if calibrated_market is not None:
        summary = summarize_delta_log_loss(
            delta_log_loss(probabilities, calibrated_market, outcome_index)
        )
        row["delta_ll_vs_calibrated_nats"] = summary["mean_nats"]
        row["delta_ll_vs_calibrated_bits"] = summary["mean_bits"]
    return row
