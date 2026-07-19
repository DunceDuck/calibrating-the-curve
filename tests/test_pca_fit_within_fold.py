"""Prove v3 text embeddings/PCA are fit ONLY within the walk-forward fold
(plan sections 7.5, 13 step 3, 20). Offline synthetic fixtures.

The object under test is ``FrozenEmbeddingPCA``: PCA over FROZEN document
embeddings. Two disciplines are pinned here:

1. the rotation is fit on TRAINING-fold rows only - never validation, never
   test, never the pooled sample;
2. the rotation stays frozen after fit (transform verifies bit-identical
   components; nothing ever fine-tunes).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

from src.evaluation.walk_forward import (
    FoldDefinition,
    load_fold_definitions,
    meeting_year,
    run_walk_forward,
)
from src.features.communication_features import FrozenEmbeddingPCA, aggregate_window_embedding
from src.features.market_features import MOVE_GRID_BP
from src.utils.validation import ValidationError

K = len(MOVE_GRID_BP)
EMBEDDING_COLUMNS = [f"e{i}" for i in range(8)]


def embedded_meetings(seed: int = 21) -> pd.DataFrame:
    """Four synthetic meetings per year, each with a document-embedding vector
    whose distribution DRIFTS over time - so a PCA fit on early folds must
    differ from one fit on the pooled sample."""
    rng = np.random.default_rng(seed)
    rows = []
    for year in range(2008, 2026):
        drift = (year - 2008) / 4.0
        for month in (3, 6, 9, 12):
            embedding = rng.normal(size=8) + drift * np.arange(8)
            rows.append(
                {
                    "meeting_id": f"{year}-{month:02d}-15",
                    "outcome_idx": 4,
                    **dict(zip(EMBEDDING_COLUMNS, embedding, strict=True)),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Unit behavior: bounds, freeze, determinism.
# ---------------------------------------------------------------------------


def test_component_count_is_bounded_to_the_plan_range() -> None:
    for bad in (1, 2, 6, 10):
        with pytest.raises(ValidationError, match="3-5 PCA components"):
            FrozenEmbeddingPCA(n_components=bad)
    for ok in (3, 4, 5):
        FrozenEmbeddingPCA(n_components=ok)


def test_transform_before_fit_fails_loudly() -> None:
    with pytest.raises(ValidationError, match="TRAINING fold"):
        FrozenEmbeddingPCA(3).transform(np.zeros((4, 8)))


def test_fit_matches_plain_sklearn_pca_and_stays_frozen() -> None:
    train = embedded_meetings().head(40)[EMBEDDING_COLUMNS].to_numpy()
    test = embedded_meetings().tail(10)[EMBEDDING_COLUMNS].to_numpy()
    frozen = FrozenEmbeddingPCA(3).fit(train)
    reference = PCA(n_components=3, random_state=0).fit(train)
    np.testing.assert_allclose(frozen.transform(test), reference.transform(test), atol=1e-12)
    components_before = frozen.pca_.components_.copy()
    frozen.transform(test)  # transforming test data must not move the rotation
    np.testing.assert_array_equal(frozen.pca_.components_, components_before)
    # sabotage: mutate the rotation -> the freeze guard trips
    frozen.pca_.components_ = frozen.pca_.components_ + 1e-3
    with pytest.raises(ValidationError, match="frozen"):
        frozen.transform(test)


def test_aggregate_window_embedding_is_the_document_mean() -> None:
    docs = np.array([[1.0, 3.0], [3.0, 5.0]])
    np.testing.assert_allclose(aggregate_window_embedding(docs), [2.0, 4.0])
    with pytest.raises(ValidationError, match="at least one document"):
        aggregate_window_embedding(np.zeros((0, 2)))


# ---------------------------------------------------------------------------
# THE fold-discipline proof: PCA sees training rows only, per fold.
# ---------------------------------------------------------------------------


class RecordingV3Pipeline:
    """Fits FrozenEmbeddingPCA on the TRAIN split only and records what it saw."""

    def __init__(self, fold: FoldDefinition, journal: dict) -> None:
        self.fold = fold
        self.journal = journal
        self.pca = FrozenEmbeddingPCA(n_components=3)

    def fit(self, train: pd.DataFrame, validation: pd.DataFrame) -> RecordingV3Pipeline:
        # Section 13 step 3: PCA on the TRAINING period only - validation is
        # deliberately NOT concatenated in.
        self.pca.fit(train[EMBEDDING_COLUMNS].to_numpy())
        self.journal[self.fold.index] = {
            "fit_ids": set(train["meeting_id"]),
            "validation_ids": set(validation["meeting_id"]),
            "components": self.pca.pca_.components_.copy(),
        }
        return self

    def predict_proba(self, test: pd.DataFrame) -> np.ndarray:
        self.pca.transform(test[EMBEDDING_COLUMNS].to_numpy())  # frozen rotation applied
        self.journal[self.fold.index]["test_ids"] = set(test["meeting_id"])
        return np.full((len(test), K), 1.0 / K)


def test_pca_is_fit_only_on_the_training_fold() -> None:
    frame = embedded_meetings()
    folds = load_fold_definitions()
    journal: dict = {}
    pipelines: list[RecordingV3Pipeline] = []

    def factory(fold: FoldDefinition) -> RecordingV3Pipeline:
        pipeline = RecordingV3Pipeline(fold, journal)
        pipelines.append(pipeline)
        return pipeline

    run_walk_forward(frame, folds, factory)

    assert len(pipelines) == len(folds)  # a FRESH PCA per fold - no reuse
    for fold in folds:
        record = journal[fold.index]
        fit_years = {meeting_year(m) for m in record["fit_ids"]}
        assert fit_years == set(fold.train_years)  # training rows, all of them
        assert record["fit_ids"].isdisjoint(record["validation_ids"])
        assert record["fit_ids"].isdisjoint(record["test_ids"])
        assert record["validation_ids"].isdisjoint(record["test_ids"])
    # expanding training windows genuinely change the fitted rotation:
    assert not np.allclose(journal[1]["components"], journal[8]["components"])


def test_within_fold_rotation_differs_from_pooled_sample_rotation() -> None:
    """Why the discipline matters: a PCA fit on ALL years (leaky) is a
    measurably different rotation than the fold-1 training fit."""
    frame = embedded_meetings()
    fold1_train = frame[frame["meeting_id"].map(meeting_year) <= 2016]
    fold_fit = FrozenEmbeddingPCA(3).fit(fold1_train[EMBEDDING_COLUMNS].to_numpy())
    pooled_fit = FrozenEmbeddingPCA(3).fit(frame[EMBEDDING_COLUMNS].to_numpy())
    assert not np.allclose(fold_fit.pca_.components_, pooled_fit.pca_.components_, atol=1e-3)
