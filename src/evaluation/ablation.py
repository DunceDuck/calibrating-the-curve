"""Section 16 ablation sequence wired into the section 13 walk-forward runner.

One question per step - which information family adds incremental signal
over the market? - never a 25-model leaderboard:

    market_raw -> market_calibrated -> +macro vintages -> +macro residuals
    -> +SEP residuals -> +communication -> full model

Steps 3+ use the section 11.2 market-logit adjustment with the step's
cumulative feature families (names from configs/feature_sets.yaml,
intersected with the columns actually present - missing families are
REPORTED, never silently padded). Tiers 0-1 (historical / regime frequency)
and the constrained-GBM challenger complete the section 14 core table.

Outputs land in reports/tables/ as CSV + markdown: the section 14 core
results table (log loss, paired delta-LL vs raw and vs calibrated market in
nats/bits with paired and block-by-year bootstrap CIs, Brier, RPS, ECE) and
the section 16 ablation table.

``synthetic_demo_frame`` exists to validate the MACHINERY end-to-end while
real market data is gated on the ZQ provider decision (section 26). It is a
labeled synthetic sample - never a substitute for real results.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import softmax

from src.evaluation.bootstrap import delta_log_loss_cis
from src.evaluation.scoring import (
    brier_score,
    expected_calibration_error,
    per_meeting_log_loss,
    ranked_probability_score,
)
from src.evaluation.walk_forward import (
    FoldDefinition,
    concatenate_results,
    load_fold_definitions,
    meeting_year,
    run_walk_forward,
)
from src.features.market_features import MOVE_GRID_BP, PROB_COLUMNS
from src.models.baselines import (
    HistoricalFrequencyBaseline,
    RegimeFrequencyBaseline,
)
from src.models.market_calibration import TemperatureScaling, validate_rows
from src.models.model_pipeline import make_model_pipeline
from src.utils.logging import get_logger
from src.utils.validation import require, require_columns, require_file_exists

REPO_ROOT = Path(__file__).resolve().parents[2]
FEATURE_SETS_PATH = REPO_ROOT / "configs" / "feature_sets.yaml"
TABLES_DIR = REPO_ROOT / "reports" / "tables"

K = len(MOVE_GRID_BP)

#: Section 16 steps -> cumulative feature FAMILIES (feature_sets.yaml keys).
ABLATION_SEQUENCE: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("market_raw", ()),
    ("market_calibrated", ()),
    ("market_plus_macro_vintages", ("macro_vintage",)),
    ("market_plus_macro_residuals", ("macro_vintage", "macro_residuals")),
    ("market_plus_sep_residuals", ("macro_vintage", "macro_residuals", "sep")),
    (
        "market_plus_communication",
        ("macro_vintage", "macro_residuals", "sep", "communication"),
    ),
    (
        "full_model",
        ("macro_vintage", "macro_residuals", "sep", "communication", "regime"),
    ),
)

ABLATION_QUESTIONS = {
    "market_raw": "What does the futures market imply?",
    "market_calibrated": "Is the futures-implied distribution miscalibrated?",
    "market_plus_macro_vintages": "Does public macro data add anything beyond prices?",
    "market_plus_macro_residuals": "Do expectation errors matter?",
    "market_plus_sep_residuals": "Does the Fed's projected path help?",
    "market_plus_communication": "Does Fed language help?",
    "full_model": "Does the combination help?",
}

log = get_logger("evaluation.ablation")


# ---------------------------------------------------------------------------
# Benchmark pipelines (tiers 0-3) in walk-forward Pipeline shape.
# ---------------------------------------------------------------------------


class MarketPassthroughPipeline:
    """Tier 2: the raw replication probabilities, untouched."""

    def fit(self, train: pd.DataFrame, validation: pd.DataFrame) -> MarketPassthroughPipeline:
        return self

    def predict_proba(self, test: pd.DataFrame) -> np.ndarray:
        require_columns(test, list(PROB_COLUMNS), "market passthrough")
        return validate_rows(test[list(PROB_COLUMNS)].to_numpy(dtype=float))


class CalibratedMarketPipeline:
    """Tier 3: temperature-calibrated market-only (fit on train+validation,
    the section 12 allowance; never on test)."""

    def __init__(self) -> None:
        self.calibrator = TemperatureScaling()

    def fit(self, train: pd.DataFrame, validation: pd.DataFrame) -> CalibratedMarketPipeline:
        fit_frame = pd.concat([train, validation])
        market = validate_rows(fit_frame[list(PROB_COLUMNS)].to_numpy(dtype=float))
        self.calibrator.fit(market, fit_frame["outcome_idx"].to_numpy(dtype=int))
        return self

    def predict_proba(self, test: pd.DataFrame) -> np.ndarray:
        market = validate_rows(test[list(PROB_COLUMNS)].to_numpy(dtype=float))
        return self.calibrator.predict_proba(market)


class FrequencyPipeline:
    """Tiers 0-1: (regime-conditioned) historical frequency of realized moves."""

    def __init__(self, conditioned: bool) -> None:
        self.conditioned = conditioned
        self.model = RegimeFrequencyBaseline() if conditioned else HistoricalFrequencyBaseline()

    @staticmethod
    def _moves(frame: pd.DataFrame) -> np.ndarray:
        return np.array(MOVE_GRID_BP, dtype=float)[frame["outcome_idx"].to_numpy(dtype=int)]

    @staticmethod
    def _regimes(frame: pd.DataFrame) -> np.ndarray:
        require_columns(frame, ["easing_cycle_flag", "tightening_cycle_flag"], "regime tiers")
        easing = frame["easing_cycle_flag"].to_numpy(dtype=float) == 1.0
        tightening = frame["tightening_cycle_flag"].to_numpy(dtype=float) == 1.0
        return np.where(easing, "easing", np.where(tightening, "tightening", "hold"))

    def fit(self, train: pd.DataFrame, validation: pd.DataFrame) -> FrequencyPipeline:
        fit_frame = pd.concat([train, validation])
        if self.conditioned:
            self.model.fit(self._moves(fit_frame), self._regimes(fit_frame))
        else:
            self.model.fit(self._moves(fit_frame))
        return self

    def predict_proba(self, test: pd.DataFrame) -> np.ndarray:
        if self.conditioned:
            return self.model.predict_proba(self._regimes(test))
        return self.model.predict_proba(len(test))


# ---------------------------------------------------------------------------
# Feature-family resolution and the ablation run.
# ---------------------------------------------------------------------------


def feature_families(config_path: Path = FEATURE_SETS_PATH) -> dict[str, list[str]]:
    config = yaml.safe_load(require_file_exists(config_path).read_text(encoding="utf-8"))
    families = config.get("families") or {}
    require(bool(families), f"{config_path.name}: no feature families configured")
    return {name: list(columns) for name, columns in families.items()}


def columns_for_step(
    families: tuple[str, ...],
    family_config: dict[str, list[str]],
    available: set[str],
    report: dict[str, str],
    step: str,
) -> list[str]:
    columns: list[str] = []
    for family in families:
        require(family in family_config, f"unknown feature family {family!r}")
        present = [c for c in family_config[family] if c in available]
        absent = [c for c in family_config[family] if c not in available]
        if absent:
            report[f"{step}:{family}"] = f"{len(absent)} configured features absent: {absent[:4]}"
        columns.extend(present)
    return columns


def usable_columns(
    frame: pd.DataFrame, folds: list[FoldDefinition] | None = None
) -> set[str]:
    """Columns fit to be walk-forward features.

    Always excludes all-NaN columns (a manual data drop that has not
    happened). When ``folds`` is given, ALSO requires coverage in the earliest
    fold's training window: with expanding folds that window is the binding
    one, so a feature that only appears later (e.g. a nowcast series whose
    archive starts mid-sample) is all-NaN in early training folds and cannot
    be a consistent feature - it is excluded here rather than blowing up the
    per-fold preprocessor. Such columns stay in the artifact, reported, just
    not modeled.
    """
    present = {c for c in frame.columns if frame[c].notna().any()}
    if not folds:
        return present
    earliest = min(folds, key=lambda fold: (min(fold.train_years), len(fold.train_years)))
    years = frame["meeting_id"].map(meeting_year)
    train_rows = frame[years.isin(earliest.train_years)]
    return {c for c in present if train_rows[c].notna().any()}


def runnable_sequence(
    frame: pd.DataFrame,
    sequence: tuple[tuple[str, tuple[str, ...]], ...] = ABLATION_SEQUENCE,
    folds: list[FoldDefinition] | None = None,
) -> tuple[tuple[tuple[str, tuple[str, ...]], ...], dict[str, str]]:
    """Drop sequence steps whose NEWLY ADDED family has no usable columns.

    A step whose added family contributes nothing would silently duplicate
    the previous step's model under a new name - report it instead. Pass
    ``folds`` to apply the same earliest-training-window coverage rule the
    runner uses, so reporting matches what actually runs.
    """
    family_config = feature_families()
    usable = usable_columns(frame, folds)
    kept: list[tuple[str, tuple[str, ...]]] = []
    dropped: dict[str, str] = {}
    previous: tuple[str, ...] = ()
    for step, families in sequence:
        added = [f for f in families if f not in previous]
        if not added:  # market_raw / market_calibrated add no feature family
            kept.append((step, families))
            previous = families
            continue
        added_usable = [c for f in added for c in family_config.get(f, []) if c in usable]
        if added_usable:
            kept.append((step, families))
        else:
            dropped[step] = (
                f"skipped - added family {added} has no usable columns in the "
                "frame (manual data drop absent); running it would duplicate "
                "the previous step under a new name"
            )
        previous = families
    return tuple(kept), dropped


def run_ablation(
    frame: pd.DataFrame,
    folds: list[FoldDefinition] | None = None,
    grid_overrides: dict[str, list[dict]] | None = None,
    include_gbm: bool = True,
    sequence: tuple[tuple[str, tuple[str, ...]], ...] = ABLATION_SEQUENCE,
) -> tuple[dict[str, tuple[np.ndarray, list[str]]], dict[str, str]]:
    """Run tiers 0-1, the section 16 sequence, and the GBM challenger.

    Returns ``(results, report)`` where results maps model name to pooled
    out-of-sample ``(probabilities, meeting_ids)`` across all folds. Every
    model sees identical folds, so pooled meeting orders match exactly.
    ``sequence`` defaults to the full section 16 ladder; pass the output of
    ``runnable_sequence`` when some families' data drops are absent.
    """
    require_columns(frame, ["meeting_id", "outcome_idx"] + list(PROB_COLUMNS), "ablation frame")
    folds = folds or load_fold_definitions()
    family_config = feature_families()
    available = usable_columns(frame, folds)
    report: dict[str, str] = {}
    overrides = grid_overrides or {}

    # Columns present in the frame but absent from the earliest training fold
    # are real data that simply starts too late to be a walk-forward feature -
    # report them so their exclusion is never silent.
    late_only = usable_columns(frame) - available
    configured = {c for cols in family_config.values() for c in cols}
    for column in sorted(late_only & configured):
        report[f"coverage:{column}"] = (
            "present but all-NaN in the earliest training fold (data starts "
            "mid-sample); excluded from modeling, kept in the artifact"
        )

    def adjustment_factory(columns: list[str]):
        def factory(fold: FoldDefinition):
            pipeline = make_model_pipeline("market_logit_adjustment", columns)
            if "market_logit_adjustment" in overrides:
                pipeline.grid = overrides["market_logit_adjustment"]
            return pipeline

        return factory

    runs: dict[str, object] = {
        "historical_frequency": lambda fold: FrequencyPipeline(conditioned=False),
        "regime_frequency": lambda fold: FrequencyPipeline(conditioned=True),
    }
    full_columns: list[str] = []
    for step, families in sequence:
        if step == "market_raw":
            runs[step] = lambda fold: MarketPassthroughPipeline()
        elif step == "market_calibrated":
            runs[step] = lambda fold: CalibratedMarketPipeline()
        else:
            columns = columns_for_step(families, family_config, available, report, step)
            require(bool(columns), f"{step}: no configured feature columns present in the frame")
            runs[step] = adjustment_factory(columns)
            full_columns = columns
    if include_gbm:
        try:
            import lightgbm  # noqa: F401

            gbm_columns = full_columns[:15]  # section 11.3 small-feature cap
            runs["constrained_gbm"] = lambda fold: make_model_pipeline(
                "constrained_gbm", gbm_columns
            )
        except ImportError:
            report["constrained_gbm"] = "lightgbm not installed - challenger row skipped"

    results: dict[str, tuple[np.ndarray, list[str]]] = {}
    reference_ids: list[str] | None = None
    for name, factory in runs.items():
        log.info("ablation: running %s over %d folds", name, len(folds))
        fold_results = run_walk_forward(frame, folds, factory)
        probabilities, meeting_ids = concatenate_results(fold_results)
        if reference_ids is None:
            reference_ids = meeting_ids
        require(meeting_ids == reference_ids, f"{name}: pooled meeting order mismatch")
        results[name] = (probabilities, meeting_ids)
    return results, report


# ---------------------------------------------------------------------------
# Section 14 core table and section 16 ablation table.
# ---------------------------------------------------------------------------


def _outcomes_for(frame: pd.DataFrame, meeting_ids: list[str]) -> np.ndarray:
    indexed = frame.set_index("meeting_id")["outcome_idx"]
    return indexed.loc[list(meeting_ids)].to_numpy(dtype=int)


def core_results_table(
    frame: pd.DataFrame,
    results: dict[str, tuple[np.ndarray, list[str]]],
    n_resamples: int = 2_000,
) -> pd.DataFrame:
    """The section 14 core table with bootstrap CIs on the paired deltas."""
    require("market_raw" in results and "market_calibrated" in results, "benchmarks missing")
    meeting_ids = results["market_raw"][1]
    outcomes = _outcomes_for(frame, meeting_ids)
    raw_probs = results["market_raw"][0]
    calibrated_probs = results["market_calibrated"][0]
    rows = []
    for name, (probabilities, _) in results.items():
        row: dict[str, object] = {
            "model": name,
            "n": len(outcomes),
            "log_loss": float(per_meeting_log_loss(probabilities, outcomes).mean()),
            "brier": brier_score(probabilities, outcomes),
            "rps": ranked_probability_score(probabilities, outcomes),
            "ece": expected_calibration_error(probabilities, outcomes),
        }
        for benchmark, prefix in ((raw_probs, "vs_raw"), (calibrated_probs, "vs_calibrated")):
            cis = delta_log_loss_cis(
                probabilities, benchmark, outcomes, meeting_ids, n_resamples=n_resamples
            )
            row[f"delta_ll_{prefix}_nats"] = cis["mean_nats"]
            row[f"delta_ll_{prefix}_bits"] = cis["mean_bits"]
            row[f"delta_ll_{prefix}_paired_ci"] = (
                f"[{cis['paired_lower_nats']:+.4f}, {cis['paired_upper_nats']:+.4f}]"
            )
            row[f"delta_ll_{prefix}_block_ci"] = (
                f"[{cis['block_lower_nats']:+.4f}, {cis['block_upper_nats']:+.4f}]"
            )
        rows.append(row)
    return pd.DataFrame(rows)


def ablation_table(
    core: pd.DataFrame,
    sequence: tuple[tuple[str, tuple[str, ...]], ...] = ABLATION_SEQUENCE,
) -> pd.DataFrame:
    """The section 16 view: the ordered sequence, one question per step."""
    steps = [name for name, _ in sequence]
    view = core[core["model"].isin(steps)].copy()
    view["order"] = view["model"].map({name: i for i, name in enumerate(steps)})
    view = view.sort_values("order").drop(columns=["order"])
    view.insert(1, "question", view["model"].map(ABLATION_QUESTIONS))
    return view[
        [
            "model",
            "question",
            "n",
            "log_loss",
            "delta_ll_vs_raw_nats",
            "delta_ll_vs_calibrated_nats",
            "delta_ll_vs_calibrated_bits",
            "delta_ll_vs_calibrated_paired_ci",
            "delta_ll_vs_calibrated_block_ci",
        ]
    ]


def write_table(table: pd.DataFrame, stem: str, directory: Path = TABLES_DIR) -> list[Path]:
    """CSV + minimal markdown, no extra dependencies."""
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / f"{stem}.csv"
    table.to_csv(csv_path, index=False)
    rendered = table.copy()
    for column in rendered.columns:
        if rendered[column].dtype.kind == "f":
            rendered[column] = rendered[column].map(lambda x: f"{x:.4f}")
    header = "| " + " | ".join(rendered.columns) + " |"
    divider = "|" + "|".join("---" for _ in rendered.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in rendered.to_numpy()]
    md_path = directory / f"{stem}.md"
    md_path.write_text("\n".join([header, divider, *body]) + "\n", encoding="utf-8")
    return [csv_path, md_path]


# ---------------------------------------------------------------------------
# Synthetic machinery-demonstration sample (LABELED as such; see docstring).
# ---------------------------------------------------------------------------


def synthetic_demo_frame(n_per_year: int = 8, seed: int = 0) -> pd.DataFrame:
    """Synthetic 2008-2025 sample exercising every ablation family.

    MACHINERY VALIDATION ONLY - results on this frame say nothing about
    markets. The data-generating process plants signal in one macro residual
    and the SEP gap so the ablation sequence has something honest to find,
    and the synthetic market is a noisy version of the truth so calibration
    and adjustment both have work to do.
    """
    rng = np.random.default_rng(seed)
    hold = MOVE_GRID_BP.index(0)
    rows = []
    for year in range(2008, 2026):
        for i in range(n_per_year):
            residual_signal = float(rng.normal())
            sep_signal = float(rng.normal())
            signal = 0.9 * residual_signal + 0.6 * sep_signal
            true_local = softmax(np.array([-signal, 0.4, signal]))
            outcome_local = int(rng.choice(3, p=true_local))
            market_local = 0.7 * true_local + 0.3 * np.full(3, 1 / 3)
            market = np.full(K, 1e-4)
            market[hold - 1 : hold + 2] += market_local
            market /= market.sum()
            easing = 1.0 if rng.uniform() < 0.3 else 0.0
            tightening = 1.0 if easing == 0.0 and rng.uniform() < 0.3 else 0.0
            rows.append(
                {
                    "meeting_id": f"{year}-{i + 2:02d}-15",
                    "outcome_idx": hold - 1 + outcome_local,
                    **dict(zip(PROB_COLUMNS, market, strict=True)),
                    "market_max_prob": float(market.max()),
                    # macro_vintage family (no planted signal)
                    "core_cpi_yoy": float(rng.normal(2.5, 1.0)),
                    "unemployment_gap": float(rng.normal(0.0, 1.0)),
                    # macro_residuals family (planted signal)
                    "core_cpi_nowcast_residual": residual_signal,
                    "gdpnow_residual": float(rng.normal()),
                    # sep family (planted signal)
                    "sep_market_gap_current_year": sep_signal,
                    "sep_shift_since_prior": float(rng.normal(0.0, 0.25)),
                    # communication family (noise)
                    "prior_statement_hawkish_score": float(rng.uniform(-1, 1)),
                    "speech_hawkish_score_mean": float(rng.uniform(-1, 1)),
                    # regime family
                    "days_since_last_meeting": 45.0,
                    "sep_meeting_flag": float(i % 2 == 0),
                    "easing_cycle_flag": easing,
                    "tightening_cycle_flag": tightening,
                    "zlb_flag": float(year in (2009, 2010, 2020, 2021)),
                    "qt_qe_regime": 0.0,
                    "market_uncertain_flag": float(market.max() < 0.90),
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    """Real-data entrypoint: fails loudly until the replication gate is passed."""
    from src.utils.logging import setup_logging

    setup_logging()
    require_file_exists(
        REPO_ROOT / "data" / "interim" / "market_features.parquet",
        "market feature block - the ablation needs real market probabilities "
        "(run the replication pipeline once ZQ settlements exist; plan section 26)",
    )
    raise NotImplementedError(
        "real-data ablation assembly is wired in notebooks/05_walk_forward_results.ipynb; "
        "run it once the section 26 replication gate is passed"
    )


if __name__ == "__main__":
    raise SystemExit(main())
