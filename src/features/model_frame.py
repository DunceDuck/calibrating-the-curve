"""Assemble the real walk-forward model frame (plan sections 10, 13, 19).

One row per (scheduled meeting, horizon): the section 10.1 market features
joined with the section 10.2 macro block, the section 10.5 regime flags, and
the event-table label. SEP and communication columns join only when their
manual data drops exist - absent families are REPORTED, never fabricated.

The label is ``outcome_idx``: the index of the realized midpoint move
(``delta_mid_bp``) on the shared move grid. ``current_mid`` (the target
midpoint in force at the forecast timestamp) is reconstructed exactly from
the market block via ``market_expected_mid - market_expected_delta_bp/100``
and must equal the event table's ``pre_target_mid`` for every scheduled
meeting in the priced sample - asserted, because the section 9 benchmark and
the trade signal both price off it.

``python -m src.features.model_frame`` writes all four horizons stacked to
``data/processed/feature_matrix.parquet`` (a section 19 artifact).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.features.market_features import MOVE_GRID_BP, PROB_COLUMNS
from src.features.regime_features import build_regime_features
from src.utils.dates import HORIZON_CALENDAR_DAYS
from src.utils.logging import get_logger, setup_logging
from src.utils.validation import require, require_columns, require_file_exists

REPO_ROOT = Path(__file__).resolve().parents[2]
MARKET_FEATURES_PATH = REPO_ROOT / "data" / "interim" / "market_features.parquet"
MACRO_FEATURES_PATH = REPO_ROOT / "data" / "interim" / "macro_features.parquet"
EVENT_TABLE_PATH = REPO_ROOT / "data" / "processed" / "fomc_event_table.parquet"
OUTPUT_PATH = REPO_ROOT / "data" / "processed" / "feature_matrix.parquet"

log = get_logger("features.model_frame")


def _load_sep_projections(path: Path):
    from src.features.sep_features import load_sep_projections

    return load_sep_projections(path)


def _load_zq_settlements():
    """Real ZQ settlements when present, else None (SEP market gap -> NaN)."""
    from src.data.fetch_zq_settlements import available_contracts, load_zq_settlements

    return load_zq_settlements() if available_contracts() else None


def outcome_index(delta_mid_bp: float, meeting_id: str) -> int:
    """Index of the realized move on the shared grid; fails loudly off-grid."""
    require(
        float(delta_mid_bp) in {float(m) for m in MOVE_GRID_BP},
        f"{meeting_id}: realized move {delta_mid_bp} bp is not on the move grid "
        f"{MOVE_GRID_BP} - extend the grid deliberately, never round a label",
    )
    return MOVE_GRID_BP.index(int(delta_mid_bp))


def assemble_model_frame(
    horizon: str,
    market: pd.DataFrame | None = None,
    macro: pd.DataFrame | None = None,
    events: pd.DataFrame | None = None,
    policy: pd.DataFrame | None = None,
    documents: pd.DataFrame | str | None = "auto",
    sep: pd.DataFrame | str | None = "auto",
    settlements: pd.DataFrame | str | None = "auto",
) -> tuple[pd.DataFrame, dict[str, str]]:
    """One labeled row per priced scheduled meeting at ``horizon``.

    Returns ``(frame, report)``; the report records every honest gap (macro
    rows missing for some meetings, families whose data drops are absent).
    Inputs default to the on-disk artifacts; tests inject synthetic frames.
    """
    require(
        horizon in HORIZON_CALENDAR_DAYS,
        f"unknown horizon {horizon!r}; expected one of {list(HORIZON_CALENDAR_DAYS)}",
    )
    if market is None:
        market = pd.read_parquet(require_file_exists(MARKET_FEATURES_PATH))
    if macro is None:
        macro = pd.read_parquet(require_file_exists(MACRO_FEATURES_PATH))
    if events is None:
        events = pd.read_parquet(require_file_exists(EVENT_TABLE_PATH))
    require_columns(market, ["meeting_id", "horizon", *PROB_COLUMNS], "market features")
    require_columns(macro, ["meeting_id", "horizon"], "macro features")
    require_columns(
        events, ["meeting_id", "scheduled_flag", "pre_target_mid", "delta_mid_bp"], "event table"
    )
    report: dict[str, str] = {}

    frame = market[market["horizon"] == horizon].copy()
    require(not frame.empty, f"no market features at horizon {horizon!r}")
    frame["current_mid"] = (
        frame["market_expected_mid"] - frame["market_expected_delta_bp"] / 100.0
    ).round(6)

    # Labels from the event table (scheduled meetings only, by construction of
    # the market block); current_mid must equal pre_target_mid exactly.
    indexed = events.set_index("meeting_id")
    scheduled = indexed.loc[frame["meeting_id"], "scheduled_flag"].to_numpy()
    require(bool(scheduled.all()), "market block contains a non-scheduled meeting")
    pre_mid = indexed.loc[frame["meeting_id"], "pre_target_mid"].astype(float).to_numpy()
    drift = np.abs(frame["current_mid"].to_numpy(dtype=float) - pre_mid)
    require(
        bool((drift < 1e-6).all()),
        "current_mid at the forecast differs from pre_target_mid for: "
        f"{frame.loc[drift >= 1e-6, 'meeting_id'].tolist()[:4]} - investigate "
        "(intermeeting move between forecast and announcement?)",
    )
    deltas = indexed.loc[frame["meeting_id"], "delta_mid_bp"].astype(float)
    frame["outcome_idx"] = [outcome_index(delta, meeting) for meeting, delta in deltas.items()]

    # Macro block (left join: meetings without macro rows are reported).
    macro_h = macro[macro["horizon"] == horizon].drop(columns=["horizon"])
    macro_cols = [c for c in macro_h.columns if c not in ("meeting_id", "forecast_timestamp_et")]
    before = len(frame)
    frame = frame.merge(
        macro_h.drop(columns=["forecast_timestamp_et"]), on="meeting_id", how="left"
    )
    require(len(frame) == before, "macro join changed the row count - duplicate macro rows?")
    missing_macro = frame.loc[frame[macro_cols].isna().all(axis=1), "meeting_id"].tolist()
    if missing_macro:
        report["macro"] = (
            f"{len(missing_macro)} meetings have no macro feature row "
            f"(e.g. {missing_macro[:3]}) - macro block predates them; NaN, in-fold imputed"
        )
    empty = [c for c in macro_cols if frame[c].isna().all()]
    if empty:
        report["macro_empty_columns"] = (
            f"{len(empty)} macro columns entirely NaN (manual nowcast drops absent): {empty}"
        )

    # Regime block (section 10.5) - built on the joined frame.
    regime, regime_report = build_regime_features(frame, events.reset_index(), policy=policy)
    regime_only = [c for c in regime.columns if c not in frame.columns]
    frame = pd.concat(
        [frame.reset_index(drop=True), regime[regime_only].reset_index(drop=True)], axis=1
    )
    report.update({f"regime:{k}": v for k, v in regime_report.items()})

    # SEP dot family (section 10.3): joins from the projections file, using
    # real ZQ settlements for the dots-vs-market gap. ``'auto'`` loads the
    # on-disk drops; tests pass None to stay hermetic. Not strict: meetings
    # before SEP medians existed (pre-2015) get explicit NaN, reported.
    sep_path = REPO_ROOT / "data" / "raw" / "sep" / "sep_projections.csv"
    if isinstance(sep, str) and sep == "auto":
        sep = _load_sep_projections(sep_path) if sep_path.exists() else None
    if sep is None:
        report["sep"] = (
            "sep_projections.csv absent - SEP dot features not joined "
            "(sep_meeting_flag still present via the regime block). Build it "
            "offline: python -m src.data.fetch_alfred --sep"
        )
    else:
        from src.features.sep_features import build_sep_features

        if isinstance(settlements, str) and settlements == "auto":
            settlements = _load_zq_settlements()
        sep_meeting_ids = set(events.loc[events["sep_flag"], "meeting_id"].astype(str))
        frame, sep_report = build_sep_features(
            frame, sep, sep_meeting_ids, settlements=settlements, strict=False
        )
        report.update({f"sep:{k}": v for k, v in sep_report.items()})
        if settlements is None:
            report["sep:market_gap"] = (
                "no ZQ settlements - sep_market_gap features are NaN (dots joined)"
            )

    # Communication family (section 10.4): joins from the document corpus.
    # ``documents='auto'`` loads the on-disk corpus when present; tests pass
    # an explicit frame or None to stay hermetic.
    documents_path = REPO_ROOT / "data" / "interim" / "fed_documents.parquet"
    if isinstance(documents, str) and documents == "auto":
        documents = pd.read_parquet(documents_path) if documents_path.exists() else None
    if documents is None:
        report["communication"] = (
            "document corpus absent - communication features not joined "
            "(build the statement layer offline: "
            "python -m src.data.fetch_fomc_docs --corpus-only)"
        )
    else:
        from src.features.communication_features import build_communication_features

        announcements = [
            pd.Timestamp(m).date() for m in events.loc[events["scheduled_flag"], "meeting_id"]
        ]
        frame, communication_report = build_communication_features(
            frame, documents, announcements, version="v2"
        )
        report.update({f"communication:{k}": v for k, v in communication_report.items()})

    frame = frame.sort_values("meeting_id").reset_index(drop=True)
    require(
        not frame["meeting_id"].duplicated().any(),
        "duplicate meeting rows in the assembled frame",
    )
    log.info(
        "%s frame: %d meetings %s..%s (%d report entries)",
        horizon,
        len(frame),
        frame["meeting_id"].iloc[0],
        frame["meeting_id"].iloc[-1],
        len(report),
    )
    return frame, report


def main() -> int:
    setup_logging()
    frames = []
    for horizon in HORIZON_CALENDAR_DAYS:
        frame, report = assemble_model_frame(horizon)
        for key, note in report.items():
            log.info("%s: %s: %s", horizon, key, note)
        frames.append(frame)
    matrix = pd.concat(frames, ignore_index=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_parquet(OUTPUT_PATH, index=False)
    print(f"{len(matrix)} rows ({len(frames)} horizons) -> {OUTPUT_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
