"""Prove no future meeting enters training and folds match plan section 13
EXACTLY (plan sections 13, 20). Offline synthetic fixtures.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.walk_forward import (
    FoldDefinition,
    concatenate_results,
    load_fold_definitions,
    meeting_year,
    run_walk_forward,
    split_fold,
)
from src.features.market_features import MOVE_GRID_BP
from src.utils.validation import ValidationError

K = len(MOVE_GRID_BP)


def synthetic_meetings(start_year: int = 2008, end_year: int = 2026) -> pd.DataFrame:
    """Two synthetic scheduled meetings per year (March and September)."""
    rows = []
    for year in range(start_year, end_year + 1):
        for month_day in ("03-15", "09-15"):
            rows.append({"meeting_id": f"{year}-{month_day}", "outcome_idx": 4})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Fold definitions: configs/evaluation.yaml == the section 13 table.
# ---------------------------------------------------------------------------


def test_fold_definitions_match_section_13_exactly() -> None:
    folds = load_fold_definitions()
    assert len(folds) == 8
    for offset, fold in enumerate(folds, start=1):
        assert fold.index == offset
        assert fold.train_years == tuple(range(2008, 2016 + offset))
        assert fold.validation_years == (2016 + offset,)
        assert fold.test_years == (2017 + offset,)
    # spot-check the table's first and last rows literally
    assert folds[0].train_years == tuple(range(2008, 2017))  # 2008-2016
    assert folds[0].validation_years == (2017,)
    assert folds[0].test_years == (2018,)
    assert folds[-1].train_years == tuple(range(2008, 2024))  # 2008-2023
    assert folds[-1].validation_years == (2024,)
    assert folds[-1].test_years == (2025,)


def test_windows_expand_by_previous_validation_years() -> None:
    folds = load_fold_definitions()
    for previous, current in zip(folds[:-1], folds[1:], strict=False):
        assert set(current.train_years) == set(previous.train_years) | set(
            previous.validation_years
        )


# ---------------------------------------------------------------------------
# Split discipline: the future never reaches training.
# ---------------------------------------------------------------------------


def test_no_future_meeting_enters_training_or_validation() -> None:
    meetings = synthetic_meetings()
    for fold in load_fold_definitions():
        train, validation, test = split_fold(meetings, fold)
        latest_fit_year = max(
            train["meeting_id"].map(meeting_year).max(),
            validation["meeting_id"].map(meeting_year).max(),
        )
        earliest_test_year = test["meeting_id"].map(meeting_year).min()
        assert latest_fit_year < earliest_test_year
        assert set(train["meeting_id"]).isdisjoint(test["meeting_id"])
        assert set(validation["meeting_id"]).isdisjoint(test["meeting_id"])
        assert set(train["meeting_id"]).isdisjoint(validation["meeting_id"])


def test_meetings_beyond_the_fold_are_excluded_entirely() -> None:
    meetings = synthetic_meetings(end_year=2026)
    folds = load_fold_definitions()
    for fold in folds:
        train, validation, test = split_fold(meetings, fold)
        seen = pd.concat([train, validation, test])["meeting_id"]
        years = seen.map(meeting_year)
        assert years.max() <= max(fold.test_years)
        assert not (years == 2026).any()  # 2026 is outside every section 13 fold


def test_empty_split_fails_loudly() -> None:
    thin = synthetic_meetings(start_year=2019, end_year=2020)  # no 2008-2016 train data
    with pytest.raises(ValidationError, match="no meetings in the train window"):
        split_fold(thin, load_fold_definitions()[0])


def test_misordered_or_non_expanding_definitions_rejected(tmp_path) -> None:
    misordered = tmp_path / "bad_order.yaml"
    misordered.write_text(
        "walk_forward:\n  folds:\n    - {train: '2008-2018', validation: '2017', test: '2019'}\n"
    )
    with pytest.raises(ValidationError, match="not strictly ordered"):
        load_fold_definitions(misordered)

    non_expanding = tmp_path / "bad_expand.yaml"
    non_expanding.write_text(
        "walk_forward:\n  folds:\n"
        "    - {train: '2008-2016', validation: '2017', test: '2018'}\n"
        "    - {train: '2008-2016', validation: '2018', test: '2019'}\n"
    )
    with pytest.raises(ValidationError, match="does not expand"):
        load_fold_definitions(non_expanding)


# ---------------------------------------------------------------------------
# The runner: fit never sees test, and test is evaluated exactly once.
# ---------------------------------------------------------------------------


class SpyPipeline:
    """Records exactly which meetings reach fit() vs predict_proba()."""

    def __init__(self, fold: FoldDefinition, journal: list) -> None:
        self.fold = fold
        self.journal = journal
        self.predict_calls = 0

    def fit(self, train: pd.DataFrame, validation: pd.DataFrame) -> SpyPipeline:
        self.journal.append(
            ("fit", self.fold.index, set(train["meeting_id"]) | set(validation["meeting_id"]))
        )
        return self

    def predict_proba(self, test: pd.DataFrame) -> np.ndarray:
        self.predict_calls += 1
        self.journal.append(("predict", self.fold.index, set(test["meeting_id"])))
        return np.full((len(test), K), 1.0 / K)


def test_runner_fit_never_sees_test_and_evaluates_once() -> None:
    meetings = synthetic_meetings()
    folds = load_fold_definitions()
    journal: list = []
    pipelines: list[SpyPipeline] = []

    def factory(fold: FoldDefinition) -> SpyPipeline:
        pipeline = SpyPipeline(fold, journal)
        pipelines.append(pipeline)
        return pipeline

    results = run_walk_forward(meetings, folds, factory)

    assert len(pipelines) == len(folds)  # a FRESH pipeline per fold
    assert all(pipeline.predict_calls == 1 for pipeline in pipelines)  # test used once
    fit_ids = {fold_index: ids for kind, fold_index, ids in journal if kind == "fit"}
    predict_ids = {fold_index: ids for kind, fold_index, ids in journal if kind == "predict"}
    for fold in folds:
        assert fit_ids[fold.index].isdisjoint(predict_ids[fold.index])
        assert {meeting_year(m) for m in predict_ids[fold.index]} == set(fold.test_years)

    probabilities, meeting_ids = concatenate_results(results)
    assert probabilities.shape == (len(meeting_ids), K)
    assert len(set(meeting_ids)) == len(meeting_ids)  # each test meeting scored once
    assert sorted({meeting_year(m) for m in meeting_ids}) == list(range(2018, 2026))
