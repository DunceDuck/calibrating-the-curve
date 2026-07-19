"""Offline tests for the evaluation tail: section 15 uncertainty buckets,
section 14 bootstrap CIs (paired + block-by-year), and the section 16 ablation
sequence wired through the walk-forward runner.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import yaml

from src.evaluation.ablation import (
    ABLATION_SEQUENCE,
    ablation_table,
    core_results_table,
    run_ablation,
    synthetic_demo_frame,
    write_table,
)
from src.evaluation.bootstrap import (
    block_bootstrap_by_year_ci,
    delta_log_loss_cis,
    paired_bootstrap_ci,
)
from src.evaluation.uncertainty_buckets import bucket_masks, bucketed_scores
from src.evaluation.walk_forward import load_fold_definitions
from src.features.market_features import MOVE_GRID_BP
from src.utils.validation import ValidationError

K = len(MOVE_GRID_BP)
HOLD = MOVE_GRID_BP.index(0)


# ---------------------------------------------------------------------------
# Section 15 buckets.
# ---------------------------------------------------------------------------


def bucket_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "meeting_id": ["2019-06-19", "2020-03-11", "2022-06-15", "2022-12-14", "2024-09-18"],
            "outcome_idx": [HOLD, HOLD - 1, HOLD + 2, HOLD + 2, HOLD - 1],
            "market_max_prob": [0.95, 0.60, 0.85, np.nan, 0.72],
            "sep_meeting_flag": [1.0, 0.0, 1.0, 1.0, 1.0],
            "easing_cycle_flag": [0.0, 1.0, 0.0, 0.0, 1.0],
            "tightening_cycle_flag": [0.0, 0.0, 1.0, 1.0, 0.0],
            "zlb_flag": [0.0, 1.0, 0.0, 0.0, 0.0],
        }
    )


def test_bucket_masks_cover_every_section_15_bucket() -> None:
    masks = bucket_masks(bucket_frame())
    assert masks["all_scheduled"].sum() == 5
    assert masks["market_uncertain"].tolist() == [False, True, True, False, True]  # NaN -> out
    assert masks["very_uncertain"].tolist() == [False, True, False, False, True]
    assert masks["hike_cut_cycle"].tolist() == [False, True, True, True, True]
    assert masks["sep_meetings"].sum() == 4 and masks["non_sep_meetings"].sum() == 1
    assert masks["tightening_cycles"].tolist() == [False, False, True, True, False]
    assert masks["easing_cycles"].tolist() == [False, True, False, False, True]
    assert masks["zlb_near_zlb"].tolist() == [False, True, False, False, False]
    assert masks["inflation_shock_2022"].tolist() == [False, False, True, True, False]


def test_bucketed_scores_report_size_and_respect_min_meetings() -> None:
    frame = bucket_frame()
    outcomes = frame["outcome_idx"].to_numpy()
    perfect = np.zeros((len(frame), K))
    perfect[np.arange(len(frame)), outcomes] = 1.0
    uniform = np.full((len(frame), K), 1.0 / K)
    table = bucketed_scores(
        frame,
        {"market_raw": uniform, "full_model": perfect},
        raw_market_model="market_raw",
        calibrated_model=None,
        min_meetings=3,
    )
    all_row = table[(table["bucket"] == "all_scheduled") & (table["model"] == "full_model")]
    assert all_row["n"].iloc[0] == 5
    assert all_row["log_loss"].iloc[0] == pytest.approx(0.0)
    assert all_row["delta_ll_vs_raw_nats"].iloc[0] == pytest.approx(-math.log(K))
    zlb_row = table[(table["bucket"] == "zlb_near_zlb") & (table["model"] == "full_model")]
    assert zlb_row["n"].iloc[0] == 1  # size always reported ...
    assert np.isnan(zlb_row["log_loss"].iloc[0])  # ... metrics suppressed below min_meetings


# ---------------------------------------------------------------------------
# Section 14 bootstrap.
# ---------------------------------------------------------------------------


def test_paired_bootstrap_is_deterministic_and_covers_the_mean() -> None:
    rng = np.random.default_rng(1)
    values = rng.normal(-0.05, 0.2, size=150)
    first = paired_bootstrap_ci(values, n_resamples=2000, seed=7)
    second = paired_bootstrap_ci(values, n_resamples=2000, seed=7)
    assert first == second  # seeded determinism
    assert first["lower"] <= first["mean"] <= first["upper"]
    assert first["mean"] == pytest.approx(values.mean())
    degenerate = paired_bootstrap_ci(np.zeros(50), n_resamples=500)
    assert degenerate["lower"] == degenerate["upper"] == 0.0


def test_block_bootstrap_widens_under_year_clustering() -> None:
    """Values that move together within a year: resampling meetings i.i.d.
    understates uncertainty; resampling year blocks must widen the CI."""
    rng = np.random.default_rng(3)
    years = np.repeat(np.arange(2008, 2026), 8)
    year_effects = rng.normal(0.0, 0.30, size=18)
    values = year_effects[years - 2008] + rng.normal(0.0, 0.01, size=len(years))
    paired = paired_bootstrap_ci(values, n_resamples=3000, seed=0)
    block = block_bootstrap_by_year_ci(values, years, n_resamples=3000, seed=0)
    assert (block["upper"] - block["lower"]) > 1.5 * (paired["upper"] - paired["lower"])


def test_delta_log_loss_cis_units_and_keys() -> None:
    outcomes = [HOLD] * 40
    model = np.zeros((40, K))
    model[:, HOLD] = 1.0
    benchmark = np.full((40, K), 0.0)
    benchmark[:, HOLD] = 0.5
    benchmark[:, HOLD - 1] = 0.5
    meeting_ids = [f"{2008 + i % 10}-06-15" for i in range(40)]
    cis = delta_log_loss_cis(model, benchmark, outcomes, meeting_ids, n_resamples=500)
    assert cis["mean_nats"] == pytest.approx(-math.log(2.0))
    assert cis["mean_bits"] == pytest.approx(-1.0)
    assert cis["paired_lower_nats"] <= cis["mean_nats"] <= cis["paired_upper_nats"]
    assert {"block_lower_nats", "block_upper_nats", "n"} <= set(cis)


def test_bootstrap_input_validation() -> None:
    with pytest.raises(ValidationError, match="non-empty"):
        paired_bootstrap_ci(np.array([]))
    with pytest.raises(ValidationError, match="two years"):
        block_bootstrap_by_year_ci(np.ones(4), np.array([2020] * 4))


# ---------------------------------------------------------------------------
# Section 16 ablation through the runner.
# ---------------------------------------------------------------------------


FAST_GRID = {
    "market_logit_adjustment": [{"alpha_penalty": 1.0, "beta_penalty": 1.0, "gamma_penalty": 1.0}]
}


@pytest.fixture(scope="module")
def ablation_run():
    frame = synthetic_demo_frame()
    folds = load_fold_definitions()[:3]
    results, report = run_ablation(frame, folds, grid_overrides=FAST_GRID, include_gbm=False)
    return frame, results, report


def test_ablation_covers_the_configured_sequence(ablation_run) -> None:
    frame, results, _ = ablation_run
    config = yaml.safe_load(open("configs/feature_sets.yaml", encoding="utf-8"))
    assert [name for name, _ in ABLATION_SEQUENCE] == config["ablation_sequence"]
    expected = {"historical_frequency", "regime_frequency"} | {
        name for name, _ in ABLATION_SEQUENCE
    }
    assert expected <= set(results)
    reference_ids = results["market_raw"][1]
    for _name, (probabilities, meeting_ids) in results.items():
        assert meeting_ids == reference_ids  # identical pooled meetings
        assert probabilities.shape == (len(meeting_ids), K)
        assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)


def test_core_and_ablation_tables(ablation_run, tmp_path) -> None:
    frame, results, _ = ablation_run
    core = core_results_table(frame, results, n_resamples=300)
    indexed = core.set_index("model")
    assert indexed.loc["market_raw", "delta_ll_vs_raw_nats"] == pytest.approx(0.0, abs=1e-12)
    assert core["log_loss"].notna().all()
    # The planted signal (macro residual + SEP gap) is recovered by the step
    # that completes those families - beating the raw market AND beating pure
    # recalibration. The full model then adds only NOISE families and is
    # allowed to be worse: that is the section 16 finding, not a bug.
    sep_step = indexed.loc["market_plus_sep_residuals", "delta_ll_vs_raw_nats"]
    calibrated = indexed.loc["market_calibrated", "delta_ll_vs_raw_nats"]
    assert sep_step < 0.0
    assert sep_step < calibrated
    assert np.isfinite(indexed.loc["full_model", "log_loss"])
    table = ablation_table(core)
    assert table["model"].tolist() == [name for name, _ in ABLATION_SEQUENCE]
    assert table["question"].notna().all()
    written = write_table(table, "ablation_test", directory=tmp_path)
    assert all(path.exists() for path in written)
    assert (tmp_path / "ablation_test.md").read_text().startswith("| model |")
