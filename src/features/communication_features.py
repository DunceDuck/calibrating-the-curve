"""Fed communication features (plan sections 7.5, 10.4) - PRE-forecast-timestamp
communication ONLY.

Allowed inputs: the PRIOR meeting's statement (and the one before it, for the
change score), the prior minutes IF their release is usable, and speeches /
testimony released before the forecast timestamp. Current-meeting statement,
statement diff, press conference, and SEP are post-announcement leakage and
are excluded twice over: by the section 6 availability rule AND by a hard
``release_date < announcement_date`` guard on every document.

Version plan (section 7.5):

* v1 - metadata only: ``days_since_last_speech``, ``blackout_started_flag``
  (blackout starts 12:00 a.m. ET on the SECOND Saturday before the meeting
  and runs through the day after it);
* v2 - adds the Fed hawkish/dovish lexicon scores: prior statement, prior
  statement change, prior minutes, mean speech sentiment since the last
  meeting, chair-only sentiment, voter-weighted sentiment;
* v3 (optional) - :class:`FrozenEmbeddingPCA`: FROZEN document embeddings
  with PCA fit ONLY on the training fold (section 13 step 3), 3-5 components,
  aggregated over the since-last-meeting window. NOTHING in this repository
  fine-tunes an embedding model (plan section 23) - ``fit`` here
  fits the PCA rotation, never the encoder.

The lexicon is a small, transparent starting point (documented word/bigram
lists, score = (hawkish - dovish) / (hawkish + dovish) in [-1, 1]); unigram
and bigram counts are independent (a bigram hit also counts its unigrams - a
documented simplification, not a bug).

Input corpus format (built by a later normalization pass over
data/raw/fomc/statements and the speeches feed; fails loudly when absent):

    data/interim/fed_documents.parquet
    columns: doc_type (statement|minutes|speech|testimony), release_date,
             text, speaker, is_chair (bool), is_voter (bool)
             [, release_timestamp_et]
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.features.asof_join import usable_from_timestamp
from src.utils.dates import ET, to_et
from src.utils.logging import get_logger
from src.utils.validation import require, require_columns, require_file_exists

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS_PATH = REPO_ROOT / "data" / "interim" / "fed_documents.parquet"

COMMUNICATION_FEATURES_V1 = ("days_since_last_speech", "blackout_started_flag")
COMMUNICATION_FEATURES_V2 = COMMUNICATION_FEATURES_V1 + (
    "prior_statement_hawkish_score",
    "prior_statement_change_score",
    "prior_minutes_hawkish_score",
    "speech_hawkish_score_mean",
    "chair_speech_hawkish_score",
    "voter_weighted_speech_score",
)

#: Fed-specific hawkish/dovish starting lexicon (v2). Deliberately small and
#: inspectable; extend via the ``lexicon`` argument, never by fine-tuning.
DEFAULT_LEXICON: dict[str, tuple[str, ...]] = {
    "hawkish": (
        "tighten",
        "tightening",
        "tighter",
        "hike",
        "hikes",
        "restrictive",
        "overheating",
        "elevated",
        "persistent",
        "robust",
        "vigilant",
        "firming",
        "hawkish",
        "upside risks",
        "inflation pressures",
        "above target",
        "additional firming",
        "further increases",
    ),
    "dovish": (
        "accommodative",
        "accommodation",
        "easing",
        "ease",
        "cut",
        "cuts",
        "patient",
        "gradual",
        "downside",
        "slack",
        "weak",
        "weakness",
        "subdued",
        "muted",
        "softening",
        "cooling",
        "dovish",
        "downside risks",
        "below target",
    ),
}

#: Voter weighting for ``voter_weighted_speech_score`` (chair counts as voter).
VOTER_WEIGHT = 1.0
NONVOTER_WEIGHT = 0.25

log = get_logger("features.communication_features")


# ---------------------------------------------------------------------------
# Lexicon scoring (v2).
# ---------------------------------------------------------------------------


def _count_term(text: str, term: str) -> int:
    return len(re.findall(rf"\b{re.escape(term)}\b", text))


def lexicon_score(text: str, lexicon: dict[str, tuple[str, ...]] | None = None) -> float:
    """Net hawkish score in [-1, 1]: (H - D) / (H + D); 0 when nothing matches."""
    require(isinstance(text, str), "text must be a string")
    vocab = lexicon or DEFAULT_LEXICON
    lowered = text.lower()
    hawkish = sum(_count_term(lowered, term) for term in vocab["hawkish"])
    dovish = sum(_count_term(lowered, term) for term in vocab["dovish"])
    if hawkish + dovish == 0:
        return 0.0
    return (hawkish - dovish) / (hawkish + dovish)


# ---------------------------------------------------------------------------
# Blackout window (section 7.5).
# ---------------------------------------------------------------------------


def blackout_start_et(announcement_date: dt.date) -> dt.datetime:
    """12:00 a.m. ET on the SECOND Saturday strictly before the meeting."""
    days_to_saturday = (announcement_date.weekday() - 5) % 7
    if days_to_saturday == 0:
        days_to_saturday = 7
    second_saturday = announcement_date - dt.timedelta(days=days_to_saturday + 7)
    return dt.datetime.combine(second_saturday, dt.time(0, 0), tzinfo=ET)


# ---------------------------------------------------------------------------
# Corpus loading and point-in-time document selection.
# ---------------------------------------------------------------------------


def load_fed_documents(path: Path | None = None) -> pd.DataFrame:
    """Normalized Fed document corpus; fails loudly when absent."""
    path = path or DOCUMENTS_PATH
    require_file_exists(
        path,
        "Fed document corpus - normalize data/raw/fomc statements/minutes and the "
        f"speeches feed into {path} (columns: doc_type,release_date,text,speaker,"
        "is_chair,is_voter[,release_timestamp_et])",
    )
    frame = pd.read_parquet(path)
    require_columns(frame, ["doc_type", "release_date", "text", "is_chair", "is_voter"], path.name)
    frame["release_date"] = pd.to_datetime(frame["release_date"])
    return frame


def usable_documents(
    documents: pd.DataFrame, announcement_date: dt.date, forecast_timestamp: dt.datetime
) -> pd.DataFrame:
    """Documents usable at the forecast timestamp, with the hard no-leakage guard.

    A document qualifies only if BOTH hold: its release is usable at ``t``
    under the section 6 rule (date-only -> next business day; exact
    ``release_timestamp_et`` honored), AND it was released strictly before
    the target meeting's announcement date - so current-meeting materials can
    never enter even from a mislabeled corpus row.
    """
    require_columns(documents, ["doc_type", "release_date", "text"], "documents")
    forecast = to_et(forecast_timestamp)
    has_exact = "release_timestamp_et" in documents.columns

    def is_usable(row: pd.Series) -> bool:
        release_day = pd.Timestamp(row["release_date"]).date()
        if release_day >= announcement_date:  # hard guard: pre-announcement only
            return False
        exact = row["release_timestamp_et"] if has_exact else None
        release = pd.Timestamp(exact).to_pydatetime() if pd.notna(exact) and exact else release_day
        return usable_from_timestamp(release) <= forecast

    if documents.empty:
        return documents
    mask = documents.apply(is_usable, axis=1)
    return documents[mask]


# ---------------------------------------------------------------------------
# The feature builder (v1 / v2).
# ---------------------------------------------------------------------------


def build_communication_features(
    forecasts: pd.DataFrame,
    documents: pd.DataFrame,
    announcements: list[dt.date],
    version: str = "v2",
    lexicon: dict[str, tuple[str, ...]] | None = None,
    strict: bool = True,
    timestamp_column: str = "forecast_timestamp_et",
) -> tuple[pd.DataFrame, dict[str, str]]:
    """v1/v2 communication features per forecast row.

    ``strict`` raises when no prior statement is usable (corpus absence);
    structurally missing fields (no speeches in the window, minutes not yet
    released, no earlier statement for the change score) are ALWAYS explicit
    NaN with a reason in the report. Nothing is imputed.
    """
    require(version in ("v1", "v2"), f"version must be v1 or v2, got {version!r}")
    require_columns(forecasts, ["meeting_id", timestamp_column], "forecasts")
    feature_names = COMMUNICATION_FEATURES_V1 if version == "v1" else COMMUNICATION_FEATURES_V2
    out = forecasts.copy()
    values: dict[str, list[float]] = {name: [] for name in feature_names}
    missing_counts: dict[str, int] = {}

    def note_missing(name: str) -> float:
        missing_counts[name] = missing_counts.get(name, 0) + 1
        return float("nan")

    def score(text: str) -> float:
        return lexicon_score(text, lexicon)

    for _, row in forecasts.iterrows():
        forecast = to_et(pd.Timestamp(row[timestamp_column]).to_pydatetime())
        announcement = pd.Timestamp(row["meeting_id"]).date()
        previous_meetings = [a for a in announcements if a < announcement]
        previous_announcement = max(previous_meetings) if previous_meetings else None
        usable = usable_documents(documents, announcement, forecast)

        speeches = usable[usable["doc_type"].isin(["speech", "testimony"])]
        if previous_announcement is not None and not speeches.empty:
            window = speeches[speeches["release_date"] > pd.Timestamp(previous_announcement)]
        else:
            window = speeches.iloc[0:0]

        # ----- v1 metadata
        if speeches.empty:
            values["days_since_last_speech"].append(note_missing("days_since_last_speech"))
        else:
            last_speech = pd.Timestamp(speeches["release_date"].max()).date()
            values["days_since_last_speech"].append(float((forecast.date() - last_speech).days))
        values["blackout_started_flag"].append(float(forecast >= blackout_start_et(announcement)))

        if version == "v1":
            continue

        # ----- v2 lexicon sentiment
        statements = usable[usable["doc_type"] == "statement"].sort_values("release_date")
        if statements.empty:
            require(not strict, f"no usable prior statement at {forecast.isoformat()}")
            values["prior_statement_hawkish_score"].append(
                note_missing("prior_statement_hawkish_score")
            )
            values["prior_statement_change_score"].append(
                note_missing("prior_statement_change_score")
            )
        else:
            prior_score = score(statements.iloc[-1]["text"])
            values["prior_statement_hawkish_score"].append(prior_score)
            if len(statements) >= 2:
                values["prior_statement_change_score"].append(
                    prior_score - score(statements.iloc[-2]["text"])
                )
            else:
                values["prior_statement_change_score"].append(
                    note_missing("prior_statement_change_score")
                )

        minutes = usable[usable["doc_type"] == "minutes"].sort_values("release_date")
        values["prior_minutes_hawkish_score"].append(
            score(minutes.iloc[-1]["text"])
            if not minutes.empty
            else note_missing("prior_minutes_hawkish_score")
        )

        if window.empty:
            for name in (
                "speech_hawkish_score_mean",
                "chair_speech_hawkish_score",
                "voter_weighted_speech_score",
            ):
                values[name].append(note_missing(name))
        else:
            speech_scores = window["text"].map(score)
            values["speech_hawkish_score_mean"].append(float(speech_scores.mean()))
            chair_scores = speech_scores[window["is_chair"].astype(bool)]
            values["chair_speech_hawkish_score"].append(
                float(chair_scores.mean())
                if not chair_scores.empty
                else note_missing("chair_speech_hawkish_score")
            )
            weights = np.where(window["is_voter"].astype(bool), VOTER_WEIGHT, NONVOTER_WEIGHT)
            values["voter_weighted_speech_score"].append(
                float(np.average(speech_scores.to_numpy(), weights=weights))
            )

    for name in feature_names:
        out[name] = values[name]
    report = {}
    for name, count in missing_counts.items():
        reason = f"{count}/{len(out)} rows unavailable point-in-time"
        report[name] = reason
        log.warning("%s: %s", name, reason)
    return out, report


# ---------------------------------------------------------------------------
# v3 (optional): frozen embeddings + PCA fit within the training fold only.
# ---------------------------------------------------------------------------


class FrozenEmbeddingPCA:
    """v3 building block: PCA over FROZEN document embeddings (section 7.5).

    * embeddings come from a frozen encoder (or are precomputed) - this class
      fits a PCA ROTATION, never the encoder; there is no gradient path to
      any transformer anywhere in this repository;
    * 3-5 components (the plan's range, enforced);
    * ``fit`` must be called with TRAINING-fold embeddings only (section 13
      step 3) - the walk-forward runner guarantees the opportunity and
      tests/test_pca_fit_within_fold.py proves the discipline;
    * the fitted rotation is snapshotted, and every transform verifies the
      components are bit-identical to the snapshot - transform can never
      silently refit or drift.
    """

    def __init__(self, n_components: int = 3) -> None:
        require(3 <= n_components <= 5, "plan section 7.5: keep 3-5 PCA components")
        self.n_components = n_components
        self.pca_: PCA | None = None
        self._components_snapshot: np.ndarray | None = None
        self.n_fit_rows_: int | None = None

    def fit(self, train_embeddings: np.ndarray) -> FrozenEmbeddingPCA:
        matrix = np.asarray(train_embeddings, dtype=float)
        require(matrix.ndim == 2, "embeddings must be 2-D (documents x dimensions)")
        require(bool(np.isfinite(matrix).all()), "embeddings contain non-finite values")
        require(
            matrix.shape[0] > self.n_components,
            f"need more than {self.n_components} training documents to fit PCA",
        )
        self.pca_ = PCA(n_components=self.n_components, random_state=0).fit(matrix)
        self._components_snapshot = self.pca_.components_.copy()
        self.n_fit_rows_ = matrix.shape[0]
        return self

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        require(self.pca_ is not None, "fit() (on the TRAINING fold) before transform()")
        require(
            bool(np.array_equal(self.pca_.components_, self._components_snapshot)),
            "PCA components changed after fit - the rotation must stay frozen",
        )
        return self.pca_.transform(np.asarray(embeddings, dtype=float))


def aggregate_window_embedding(embeddings: np.ndarray) -> np.ndarray:
    """Mean embedding over a meeting window's documents (v3 aggregation)."""
    matrix = np.asarray(embeddings, dtype=float)
    require(matrix.ndim == 2 and matrix.shape[0] > 0, "need at least one document embedding")
    return matrix.mean(axis=0)
