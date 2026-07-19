"""Market-implied probability features (plan section 10.1) from the replication output.

Input: the tidy long table produced by
``src.market.fedwatch_replication.build_market_probability_table``
(one row per meeting x horizon x outcome midpoint). Output: one WIDE row per
(meeting, horizon) with exactly the section 10.1 features:

* ``market_prob_{bucket}`` - raw probability per target outcome, keyed by the
  move from the pre-meeting midpoint in 25 bp buckets (``down_100`` ..
  ``hold`` .. ``up_100``), so columns are comparable across meetings;
* ``market_expected_mid`` / ``market_expected_delta_bp``;
* ``market_entropy`` (nats) and ``market_max_prob``;
* ``prob_25bp_or_larger_move`` / ``prob_50bp_or_larger_move``;
* ``prob_mass_shift_1w`` / ``prob_mass_shift_1m`` - total-variation distance
  between the current vector and the same meeting's vector at the horizon
  ~1 week (5-10 days) / ~1 month (21-35 days) earlier; explicit NaN when no
  horizon falls in the window;
* ``next_meeting_expected_delta`` - market-implied path, computed inside the
  replication (it needs settlement access) and passed through here.

Rare off-grid outcomes (ZLB-floored levels) are bucketed to the nearest 25 bp
move; bucket probabilities are sums, so every row still sums to 1.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.logging import get_logger, setup_logging
from src.utils.validation import require, require_columns, require_file_exists

REPO_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = REPO_ROOT / "data" / "processed" / "market_probabilities.parquet"
OUTPUT_PATH = REPO_ROOT / "data" / "interim" / "market_features.parquet"

#: Move-bucket label grid in bp - matches the replication's +/-100 bp outcome
#: grid; moves outside are clipped into the edge buckets.
MOVE_GRID_BP: tuple[int, ...] = (-100, -75, -50, -25, 0, 25, 50, 75, 100)


def bucket_name(move_bp: int) -> str:
    """-50 -> 'down_50', 0 -> 'hold', 25 -> 'up_25'."""
    if move_bp == 0:
        return "hold"
    direction = "up" if move_bp > 0 else "down"
    return f"{direction}_{abs(move_bp)}"


PROB_COLUMNS = tuple(f"market_prob_{bucket_name(move)}" for move in MOVE_GRID_BP)

#: Windows (days) for the vector-shift features.
SHIFT_1W_WINDOW = (5, 10)
SHIFT_1M_WINDOW = (21, 35)

log = get_logger("features.market_features")


def bucket_move_bp(outcome_mid: float, current_mid: float) -> int:
    """Move bucket of an outcome: nearest 25 bp multiple, clipped to the grid."""
    raw_bp = (outcome_mid - current_mid) * 100.0
    snapped = int(np.round(raw_bp / 25.0) * 25)
    return int(np.clip(snapped, MOVE_GRID_BP[0], MOVE_GRID_BP[-1]))


def entropy_nats(probabilities: np.ndarray) -> float:
    """Shannon entropy in nats; 0*ln(0) treated as 0."""
    positive = probabilities[probabilities > 0]
    return float(-(positive * np.log(positive)).sum())


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    """Total-variation distance between two probability vectors: 0.5 * L1."""
    return float(0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum())


def wide_probabilities(table: pd.DataFrame) -> pd.DataFrame:
    """Long replication table -> one row per (meeting, horizon) on the move grid.

    Off-grid outcomes are summed into their nearest bucket; each row must sum
    to 1 or the input is broken.
    """
    require_columns(
        table,
        [
            "meeting_id",
            "horizon",
            "forecast_timestamp_et",
            "outcome_mid",
            "probability",
            "current_mid",
        ],
        "market probability table",
    )
    work = table.copy()
    work["move_bp"] = [
        bucket_move_bp(outcome, current)
        for outcome, current in zip(work["outcome_mid"], work["current_mid"], strict=True)
    ]
    grouped = (
        work.groupby(["meeting_id", "horizon", "move_bp"])["probability"].sum().unstack("move_bp")
    )
    for move in MOVE_GRID_BP:
        if move not in grouped.columns:
            grouped[move] = 0.0
    grouped = grouped[list(MOVE_GRID_BP)].fillna(0.0)
    sums = grouped.sum(axis=1)
    require(
        bool((sums - 1.0).abs().le(1e-6).all()),
        "bucketed probability rows do not all sum to 1 - broken replication table",
    )
    return grouped


def _shift_feature(
    vectors: pd.DataFrame, timestamps: pd.Series, window_days: tuple[int, int]
) -> pd.Series:
    """TV distance to the same meeting's vector ``window_days`` earlier (NaN if none)."""
    out: dict[tuple[str, str], float] = {}
    for _meeting_id, group_index in vectors.groupby(level="meeting_id").groups.items():
        rows = list(group_index)
        stamps = {key: timestamps.loc[key] for key in rows}
        for key in rows:
            gaps = {
                other: (stamps[key] - stamps[other]).days
                for other in rows
                if other != key and stamps[other] < stamps[key]
            }
            candidates = {
                other: gap for other, gap in gaps.items() if window_days[0] <= gap <= window_days[1]
            }
            if not candidates:
                out[key] = float("nan")
                continue
            reference = min(candidates, key=candidates.get)  # nearest earlier horizon
            out[key] = total_variation(
                vectors.loc[key].to_numpy(), vectors.loc[reference].to_numpy()
            )
    return pd.Series(out)


def build_market_features(table: pd.DataFrame) -> pd.DataFrame:
    """The section 10.1 feature block, one row per (meeting, horizon)."""
    vectors = wide_probabilities(table)
    grouped = table.groupby(["meeting_id", "horizon"])
    meta = grouped.agg(
        forecast_timestamp_et=("forecast_timestamp_et", "first"),
        current_mid=("current_mid", "first"),
        expected_post_mid=("expected_post_mid", "first"),
        expected_delta_bp=("expected_delta_bp", "first"),
    )
    if "next_meeting_expected_delta_bp" in table.columns:
        meta["next_meeting_expected_delta_bp"] = grouped["next_meeting_expected_delta_bp"].first()
    else:  # older tables predate the path column - explicit gap, not a guess
        meta["next_meeting_expected_delta_bp"] = np.nan
    meta = meta.loc[vectors.index]
    matrix = vectors.to_numpy()
    moves = np.array(MOVE_GRID_BP, dtype=float)

    features = pd.DataFrame(index=vectors.index)
    features["forecast_timestamp_et"] = meta["forecast_timestamp_et"]
    for move, column in zip(MOVE_GRID_BP, PROB_COLUMNS, strict=True):
        features[column] = vectors[move]
    features["market_expected_mid"] = meta["expected_post_mid"]
    features["market_expected_delta_bp"] = meta["expected_delta_bp"]
    features["market_entropy"] = [entropy_nats(row) for row in matrix]
    features["market_max_prob"] = matrix.max(axis=1)
    features["prob_25bp_or_larger_move"] = matrix[:, np.abs(moves) >= 25].sum(axis=1)
    features["prob_50bp_or_larger_move"] = matrix[:, np.abs(moves) >= 50].sum(axis=1)

    timestamps = pd.to_datetime(meta["forecast_timestamp_et"])
    features["prob_mass_shift_1w"] = _shift_feature(vectors, timestamps, SHIFT_1W_WINDOW)
    features["prob_mass_shift_1m"] = _shift_feature(vectors, timestamps, SHIFT_1M_WINDOW)
    features["next_meeting_expected_delta"] = meta["next_meeting_expected_delta_bp"]

    return features.reset_index()


def main() -> int:
    setup_logging()
    require_file_exists(
        INPUT_PATH,
        "market probability table - run 'python -m src.market.fedwatch_replication' "
        "(requires ZQ settlement data; see reports/data_feasibility.md)",
    )
    table = pd.read_parquet(INPUT_PATH)
    features = build_market_features(table)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(OUTPUT_PATH, index=False)
    print(f"market features -> {OUTPUT_PATH.relative_to(REPO_ROOT)} ({len(features)} rows)")
    shifts = features[["prob_mass_shift_1w", "prob_mass_shift_1m"]].notna().mean()
    print(f"shift-feature coverage: 1w {shifts.iloc[0]:.1%}, 1m {shifts.iloc[1]:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
