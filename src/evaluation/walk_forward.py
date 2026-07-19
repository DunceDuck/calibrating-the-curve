"""Expanding-window walk-forward evaluation by meeting date (plan section 13).

Fold boundaries live in ``configs/evaluation.yaml`` and must match the plan's
section 13 table EXACTLY (tests/test_walk_forward_splits.py pins them).
Loading validates, per fold, that train < validation < test in time and that
folds expand (each fold's training years are the previous fold's train +
validation years).

The runner enforces the section 13 discipline STRUCTURALLY:

1. features arrive already point-in-time (built through the as-of chokepoint
   upstream - nothing here can un-leak a leaky feature, so features must
   come from the audited builders);
2. preprocessing, PCA, hyperparameter selection, and calibration happen in
   ``pipeline.fit(train, validation)`` - the pipeline NEVER receives test
   rows before prediction (tests/test_calibration_within_fold.py proves it);
3. the test period is evaluated exactly once, via ``predict_proba(test)``.

The sample is scheduled-meetings-only throughout (the event table's primary
sample, plan section 4), which subsumes the table's "2020 scheduled only"
annotations.

Pipeline protocol (duck-typed):
    pipeline_factory(fold) -> object with
        .fit(train_frame, validation_frame) -> self
        .predict_proba(test_frame) -> (len(test_frame), K) probability matrix
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
import yaml

from src.models.market_calibration import validate_rows
from src.utils.logging import get_logger
from src.utils.validation import require, require_columns, require_file_exists

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "evaluation.yaml"

log = get_logger("evaluation.walk_forward")


class Pipeline(Protocol):
    def fit(self, train: pd.DataFrame, validation: pd.DataFrame) -> Pipeline: ...

    def predict_proba(self, test: pd.DataFrame) -> np.ndarray: ...


@dataclass(frozen=True)
class FoldDefinition:
    """One expanding-window fold, in whole meeting-years (section 13)."""

    index: int
    train_years: tuple[int, ...]
    validation_years: tuple[int, ...]
    test_years: tuple[int, ...]


@dataclass(frozen=True)
class FoldResult:
    """Out-of-sample predictions for one fold's test period."""

    fold: FoldDefinition
    test_meeting_ids: tuple[str, ...]
    probabilities: np.ndarray


def _parse_years(text: str | int) -> tuple[int, ...]:
    """'2008-2016' -> (2008..2016); '2017' or 2017 -> (2017,)."""
    raw = str(text).strip()
    if "-" in raw:
        start, end = raw.split("-", 1)
        start_year, end_year = int(start), int(end)
        require(start_year <= end_year, f"year range {raw!r} runs backwards")
        return tuple(range(start_year, end_year + 1))
    return (int(raw),)


def load_fold_definitions(config_path: Path = CONFIG_PATH) -> list[FoldDefinition]:
    """Section 13 folds from configs/evaluation.yaml, validated hard."""
    config = yaml.safe_load(require_file_exists(config_path).read_text(encoding="utf-8"))
    raw_folds = (config.get("walk_forward") or {}).get("folds")
    require(bool(raw_folds), f"{config_path.name}: walk_forward.folds is missing or empty")
    folds = []
    for position, entry in enumerate(raw_folds, start=1):
        require(
            isinstance(entry, dict) and {"train", "validation", "test"} <= set(entry),
            f"fold {position}: needs train/validation/test keys",
        )
        fold = FoldDefinition(
            index=position,
            train_years=_parse_years(entry["train"]),
            validation_years=_parse_years(entry["validation"]),
            test_years=_parse_years(entry["test"]),
        )
        require(
            max(fold.train_years)
            < min(fold.validation_years)
            <= max(fold.validation_years)
            < min(fold.test_years),
            f"fold {position}: train/validation/test years are not strictly ordered",
        )
        folds.append(fold)
    for previous, current in zip(folds[:-1], folds[1:], strict=False):
        require(
            set(current.train_years) == set(previous.train_years) | set(previous.validation_years),
            f"fold {current.index}: training window does not expand by the previous "
            "fold's validation years (section 13 expanding scheme)",
        )
    return folds


def meeting_year(meeting_id: str) -> int:
    """meeting_id is the ISO announcement date (event-table convention)."""
    return pd.Timestamp(meeting_id).year


def split_fold(
    frame: pd.DataFrame, fold: FoldDefinition, date_column: str = "meeting_id"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(train, validation, test) rows of ``frame`` for one fold.

    Rows outside all three windows are dropped (later years than the fold's
    test period stay entirely out of it). Every split must be non-empty - a
    fold with no validation or test meetings cannot run section 13.
    """
    require_columns(frame, [date_column], "walk-forward frame")
    years = frame[date_column].map(meeting_year)
    train = frame[years.isin(fold.train_years)]
    validation = frame[years.isin(fold.validation_years)]
    test = frame[years.isin(fold.test_years)]
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        require(
            not part.empty,
            f"fold {fold.index}: no meetings in the {name} window - cannot evaluate",
        )
    return train, validation, test


def run_walk_forward(
    frame: pd.DataFrame,
    folds: list[FoldDefinition],
    pipeline_factory,
    date_column: str = "meeting_id",
) -> list[FoldResult]:
    """Fit on train+validation, evaluate ONCE on test, per fold.

    ``pipeline_factory(fold)`` must return a FRESH pipeline per fold (no state
    may leak across folds). The pipeline sees test rows only in
    ``predict_proba`` - after fitting is complete.
    """
    results: list[FoldResult] = []
    for fold in folds:
        train, validation, test = split_fold(frame, fold, date_column)
        pipeline = pipeline_factory(fold)
        pipeline.fit(train, validation)
        probabilities = validate_rows(pipeline.predict_proba(test))
        require(
            probabilities.shape[0] == len(test),
            f"fold {fold.index}: pipeline returned {probabilities.shape[0]} rows "
            f"for {len(test)} test meetings",
        )
        log.info(
            "fold %d: train %d / validation %d / test %d meetings",
            fold.index,
            len(train),
            len(validation),
            len(test),
        )
        results.append(
            FoldResult(
                fold=fold,
                test_meeting_ids=tuple(test[date_column].astype(str)),
                probabilities=probabilities,
            )
        )
    return results


def validation_predictions(
    frame: pd.DataFrame,
    folds: list[FoldDefinition],
    pipeline_factory,
    date_column: str = "meeting_id",
) -> tuple[np.ndarray, list[str]]:
    """Pooled predictions on each fold's VALIDATION meetings (fresh pipelines).

    SECONDARY use only (plan section 17: the trade threshold theta is chosen
    on validation, never on the reported test period). Validation meetings
    already informed hyper-parameter and calibrator selection inside the fold,
    so these predictions are mildly optimistic - never report headline scores
    from them. Expanding folds have disjoint validation years, so the pooled
    ids are unique.
    """
    probabilities: list[np.ndarray] = []
    meeting_ids: list[str] = []
    for fold in folds:
        train, validation, _test = split_fold(frame, fold, date_column)
        pipeline = pipeline_factory(fold)
        pipeline.fit(train, validation)
        predictions = validate_rows(pipeline.predict_proba(validation))
        require(
            predictions.shape[0] == len(validation),
            f"fold {fold.index}: {predictions.shape[0]} rows for "
            f"{len(validation)} validation meetings",
        )
        probabilities.append(predictions)
        meeting_ids.extend(validation[date_column].astype(str))
    require(len(meeting_ids) == len(set(meeting_ids)), "overlapping validation years")
    return np.vstack(probabilities), meeting_ids


def concatenate_results(results: list[FoldResult]) -> tuple[np.ndarray, list[str]]:
    """Stack per-fold out-of-sample predictions into one pooled matrix."""
    require(bool(results), "no fold results to concatenate")
    probabilities = np.vstack([result.probabilities for result in results])
    meeting_ids = [mid for result in results for mid in result.test_meeting_ids]
    require(len(meeting_ids) == len(set(meeting_ids)), "duplicate meetings across fold tests")
    return probabilities, meeting_ids
