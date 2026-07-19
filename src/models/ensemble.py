"""Simple log-linear pooling of member pipelines (plan section 11.2, optional).

A DELIBERATELY modest ensemble - member models are the section 11.2 stack;
combination is a weighted geometric mean of their calibrated probability
vectors,

    p_ens,k  proportional to  prod_i p_{i,k}^{w_i},   sum_i w_i = 1,

with the weight vector chosen on VALIDATION log loss from a coarse simplex
grid (no test contact; same fold discipline as everything else). Uniform
weights are always in the grid, so the ensemble never does worse on
validation than the plain average of its members. Not a leaderboard stack -
plan section 16 warns against model zoos.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from src.evaluation.scoring import per_meeting_log_loss
from src.models.market_calibration import validate_rows
from src.utils.logging import get_logger
from src.utils.validation import require

PROBABILITY_FLOOR = 1e-10
#: Simplex grid step for validation weight selection.
WEIGHT_STEP = 0.25

log = get_logger("models.ensemble")


def weight_grid(n_members: int, step: float = WEIGHT_STEP) -> list[tuple[float, ...]]:
    """All non-negative weight vectors on the step-grid that sum to 1."""
    ticks = int(round(1.0 / step))
    combos = [
        tuple(count / ticks for count in counts)
        for counts in itertools.product(range(ticks + 1), repeat=n_members)
        if sum(counts) == ticks
    ]
    require(bool(combos), "empty weight grid")
    return combos


def log_pool(member_probs: list[np.ndarray], weights: tuple[float, ...]) -> np.ndarray:
    """Weighted geometric mean of probability matrices, renormalized."""
    require(len(member_probs) == len(weights), "one weight per member")
    stacked = sum(
        weight * np.log(np.clip(validate_rows(probs), PROBABILITY_FLOOR, 1.0))
        for weight, probs in zip(weights, member_probs, strict=True)
    )
    pooled = np.exp(stacked)
    return validate_rows(pooled / pooled.sum(axis=1, keepdims=True))


class LogPoolEnsemble:
    """Walk-forward pipeline combining member pipelines by log-pooling."""

    def __init__(self, member_factories: dict[str, callable], label_column: str = "outcome_idx"):
        require(len(member_factories) >= 2, "an ensemble needs at least two members")
        require(len(member_factories) <= 4, "keep the ensemble small (plan section 16)")
        self.member_factories = member_factories
        self.label_column = label_column
        self.members_: dict[str, object] | None = None
        self.weights_: tuple[float, ...] | None = None

    def fit(self, train: pd.DataFrame, validation: pd.DataFrame) -> LogPoolEnsemble:
        self.members_ = {
            name: factory().fit(train, validation)
            for name, factory in self.member_factories.items()
        }
        y_val = validation[self.label_column].to_numpy(dtype=int)
        val_probs = [member.predict_proba(validation) for member in self.members_.values()]
        best_loss, best_weights = np.inf, None
        for weights in weight_grid(len(val_probs)):
            loss = float(per_meeting_log_loss(log_pool(val_probs, weights), y_val).mean())
            if loss < best_loss:
                best_loss, best_weights = loss, weights
        self.weights_ = best_weights
        log.info(
            "ensemble weights %s (validation log loss %.4f)",
            dict(zip(self.members_, best_weights, strict=True)),
            best_loss,
        )
        return self

    def predict_proba(self, test: pd.DataFrame) -> np.ndarray:
        require(self.weights_ is not None, "fit() before predict_proba()")
        member_probs = [member.predict_proba(test) for member in self.members_.values()]
        return log_pool(member_probs, self.weights_)
