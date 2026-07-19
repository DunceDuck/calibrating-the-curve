"""Baseline models, tiers 0-3 (plan section 11.1).

All baselines emit probability vectors over the shared 25 bp MOVE-bucket
label space (``src.features.market_features.MOVE_GRID_BP``):

====  =================================  =============================================
tier  model                              purpose
====  =================================  =============================================
0     historical unconditional frequency sanity check
1     regime-conditioned frequency       better prior
2     raw market probabilities           the main wall to beat
3     temperature-calibrated market-only THE true null hypothesis (plan section 11.1)
====  =================================  =============================================

Tier 3 implements plan-section-12's primary calibration method (temperature
scaling, ``q_k proportional to p_k^(1/T)``) fit by maximum likelihood; the
richer calibration menu (ridge-on-logits, isotonic) belongs to
``src.models.market_calibration``. Anything a baseline is fit on must come
from the TRAINING fold only - fold discipline is the walk-forward layer's job
(plan section 13), and these classes never see dates, so they cannot cheat.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.market_features import MOVE_GRID_BP
from src.models.market_calibration import TemperatureScaling
from src.utils.logging import get_logger
from src.utils.validation import require

#: Additive (Laplace) smoothing for the frequency tiers: keeps every bucket's
#: probability positive so log loss stays finite on unseen outcomes.
DEFAULT_SMOOTHING = 0.5

REGIME_LABELS = ("easing", "hold", "tightening")

log = get_logger("models.baselines")


def bucket_index(move_bp: float) -> int:
    """Realized move (bp) -> index on the label grid (nearest 25, clipped)."""
    snapped = int(np.clip(np.round(move_bp / 25.0) * 25, MOVE_GRID_BP[0], MOVE_GRID_BP[-1]))
    return MOVE_GRID_BP.index(snapped)


def validate_probability_matrix(probabilities: np.ndarray) -> np.ndarray:
    """Shape/positivity/sum checks shared by every baseline output."""
    matrix = np.asarray(probabilities, dtype=float)
    require(matrix.ndim == 2, f"probability matrix must be 2-D, got shape {matrix.shape}")
    require(
        matrix.shape[1] == len(MOVE_GRID_BP),
        f"expected {len(MOVE_GRID_BP)} outcome columns, got {matrix.shape[1]}",
    )
    require(bool((matrix >= -1e-12).all()), "negative probabilities in matrix")
    require(
        bool(np.allclose(matrix.sum(axis=1), 1.0, atol=1e-6)),
        "probability rows do not sum to 1",
    )
    return matrix


def previous_move_regime(deltas_bp: pd.Series, initial: str = "hold") -> pd.Series:
    """Point-in-time regime label per meeting: the sign of the PREVIOUS
    meeting's move (easing / hold / tightening). The first meeting gets
    ``initial`` (its prior move predates the sample)."""
    require(
        bool(deltas_bp.index.is_monotonic_increasing),
        "deltas must be sorted by meeting date for regime derivation",
    )
    previous = deltas_bp.shift(1)
    labels = pd.Series(
        np.where(previous < 0, "easing", np.where(previous > 0, "tightening", "hold")),
        index=deltas_bp.index,
    )
    labels.iloc[0] = initial
    return labels


class HistoricalFrequencyBaseline:
    """Tier 0: smoothed unconditional frequency of realized move buckets."""

    def __init__(self, smoothing: float = DEFAULT_SMOOTHING) -> None:
        require(smoothing > 0, "smoothing must be positive (zero buckets break log loss)")
        self.smoothing = smoothing
        self.distribution_: np.ndarray | None = None

    def fit(self, train_moves_bp: pd.Series | np.ndarray) -> HistoricalFrequencyBaseline:
        moves = np.asarray(train_moves_bp, dtype=float)
        require(moves.size > 0, "cannot fit a frequency baseline on zero meetings")
        counts = np.full(len(MOVE_GRID_BP), self.smoothing)
        for move in moves:
            counts[bucket_index(move)] += 1.0
        self.distribution_ = counts / counts.sum()
        return self

    def predict_proba(self, n_meetings: int) -> np.ndarray:
        require(self.distribution_ is not None, "fit() before predict_proba()")
        return validate_probability_matrix(np.tile(self.distribution_, (n_meetings, 1)))


class RegimeFrequencyBaseline:
    """Tier 1: frequency conditioned on a point-in-time regime label.

    Regimes unseen in training fall back to the pooled distribution WITH a
    logged warning - a thin early fold (e.g. no tightening before 2015) must
    not crash the walk-forward, but the substitution is never silent.
    """

    def __init__(self, smoothing: float = DEFAULT_SMOOTHING) -> None:
        self.pooled = HistoricalFrequencyBaseline(smoothing)
        self.smoothing = smoothing
        self.by_regime_: dict[str, np.ndarray] = {}

    def fit(
        self, train_moves_bp: pd.Series | np.ndarray, train_regimes: pd.Series | np.ndarray
    ) -> RegimeFrequencyBaseline:
        moves = np.asarray(train_moves_bp, dtype=float)
        regimes = np.asarray(train_regimes, dtype=object)
        require(moves.shape == regimes.shape, "moves and regimes must align")
        self.pooled.fit(moves)
        self.by_regime_ = {}
        for regime in np.unique(regimes):
            counts = np.full(len(MOVE_GRID_BP), self.smoothing)
            for move in moves[regimes == regime]:
                counts[bucket_index(move)] += 1.0
            self.by_regime_[str(regime)] = counts / counts.sum()
        return self

    def predict_proba(self, regimes: pd.Series | np.ndarray) -> np.ndarray:
        require(bool(self.by_regime_), "fit() before predict_proba()")
        rows = []
        for regime in np.asarray(regimes, dtype=object):
            key = str(regime)
            if key not in self.by_regime_:
                log.warning("regime %r unseen in training - using pooled frequencies", key)
                rows.append(self.pooled.distribution_)
            else:
                rows.append(self.by_regime_[key])
        return validate_probability_matrix(np.vstack(rows))


class RawMarketBaseline:
    """Tier 2: the replication's probabilities, untouched (the wall to beat)."""

    def predict_proba(self, market_probabilities: np.ndarray) -> np.ndarray:
        return validate_probability_matrix(market_probabilities)


class TemperatureCalibratedMarket(TemperatureScaling):
    """Tier 3: market probabilities recalibrated by one temperature parameter.

    Exactly plan-section-12 temperature scaling
    (:class:`src.models.market_calibration.TemperatureScaling`), specialized
    to the shared move-bucket label grid: inputs are validated against the
    grid width before delegating. T is fit on the TRAINING fold only.
    """

    def fit(
        self, train_market: np.ndarray, train_outcome_index: np.ndarray | list[int]
    ) -> TemperatureCalibratedMarket:
        validate_probability_matrix(train_market)  # enforce the shared label grid
        super().fit(train_market, train_outcome_index)
        return self

    def predict_proba(self, market_probabilities: np.ndarray) -> np.ndarray:
        validate_probability_matrix(market_probabilities)
        return super().predict_proba(market_probabilities)
