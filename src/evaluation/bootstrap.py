"""Bootstrap confidence intervals for paired score differences (plan section 14).

Two resampling schemes, both deterministic given a seed:

* ``paired_bootstrap_ci`` - resample MEETINGS i.i.d. with replacement (the
  primary CI for mean paired delta log loss);
* ``block_bootstrap_by_year_ci`` - resample YEARS with replacement, keeping
  each year's meetings together (robustness to within-year clustering).

With ~150 meetings the intervals matter as much as the point estimates -
every summary here reports mean AND interval, in nats and bits.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.evaluation.scoring import per_meeting_log_loss
from src.utils.validation import require

DEFAULT_RESAMPLES = 10_000
DEFAULT_CONFIDENCE = 0.95


def _validated_values(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    require(array.ndim == 1 and len(array) > 0, "need a non-empty 1-D value array")
    require(bool(np.isfinite(array).all()), "bootstrap values must be finite")
    return array


def _interval(means: np.ndarray, confidence: float) -> tuple[float, float]:
    tail = (1.0 - confidence) / 2.0
    return float(np.quantile(means, tail)), float(np.quantile(means, 1.0 - tail))


def paired_bootstrap_ci(
    values: np.ndarray,
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 0,
) -> dict[str, float]:
    """Percentile CI for the mean of per-meeting paired differences."""
    array = _validated_values(values)
    require(0.0 < confidence < 1.0, "confidence must be in (0, 1)")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), size=(n_resamples, len(array)))
    means = array[indices].mean(axis=1)
    lower, upper = _interval(means, confidence)
    return {"mean": float(array.mean()), "lower": lower, "upper": upper, "n": len(array)}


def block_bootstrap_by_year_ci(
    values: np.ndarray,
    years: np.ndarray,
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 0,
) -> dict[str, float]:
    """Percentile CI resampling whole YEARS (meetings stay clustered)."""
    array = _validated_values(values)
    year_array = np.asarray(years)
    require(len(year_array) == len(array), "one year per value")
    unique_years = np.unique(year_array)
    require(len(unique_years) >= 2, "block bootstrap needs at least two years")
    blocks = [array[year_array == year] for year in unique_years]
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    for i in range(n_resamples):
        chosen = rng.integers(0, len(blocks), size=len(blocks))
        means[i] = np.concatenate([blocks[j] for j in chosen]).mean()
    lower, upper = _interval(means, confidence)
    return {"mean": float(array.mean()), "lower": lower, "upper": upper, "n": len(array)}


def delta_log_loss_cis(
    model_probabilities: np.ndarray,
    benchmark_probabilities: np.ndarray,
    outcome_index: np.ndarray,
    meeting_ids: list[str],
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 0,
) -> dict[str, float]:
    """Mean paired delta-LL vs a benchmark with both CI schemes, nats and bits."""
    model_ll = per_meeting_log_loss(model_probabilities, outcome_index)
    benchmark_ll = per_meeting_log_loss(benchmark_probabilities, outcome_index)
    delta = model_ll - benchmark_ll
    years = np.array([pd.Timestamp(m).year for m in meeting_ids])
    paired = paired_bootstrap_ci(delta, n_resamples, confidence, seed)
    block = block_bootstrap_by_year_ci(delta, years, n_resamples, confidence, seed)
    to_bits = 1.0 / math.log(2.0)
    return {
        "mean_nats": paired["mean"],
        "mean_bits": paired["mean"] * to_bits,
        "paired_lower_nats": paired["lower"],
        "paired_upper_nats": paired["upper"],
        "block_lower_nats": block["lower"],
        "block_upper_nats": block["upper"],
        "paired_lower_bits": paired["lower"] * to_bits,
        "paired_upper_bits": paired["upper"] * to_bits,
        "n": paired["n"],
    }
