"""Offline synthetic tests for the section 11.2/11.3 model stack: every model
outputs a calibrated full-grid probability vector, plugs into the walk-forward
runner, and the market-logit adjustment reproduces p_market EXACTLY at
alpha=0, beta=1, gamma=0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax

from src.evaluation.scoring import per_meeting_log_loss
from src.evaluation.walk_forward import load_fold_definitions, run_walk_forward
from src.features.market_features import MOVE_GRID_BP, PROB_COLUMNS
from src.models.constrained_gbm import ConstrainedGBM
from src.models.ensemble import LogPoolEnsemble, log_pool, weight_grid
from src.models.market_logit_adjustment import MarketLogitAdjustment
from src.models.model_pipeline import (
    FoldPipeline,
    load_model_grid,
    make_model_pipeline,
)
from src.models.ordinal_logit import ProportionalOddsOrdinal
from src.utils.validation import ValidationError

K = len(MOVE_GRID_BP)
HOLD = MOVE_GRID_BP.index(0)
FEATURES = ["x_signal", "x_noise", "x_gappy"]


def synthetic_frame(n_per_year: int = 6, seed: int = 0) -> pd.DataFrame:
    """Meetings 2008-2025 whose outcome depends on one informative feature.

    True distribution lives on {cut 25, hold, hike 25}; the market sees a
    noisy version of it; ``x_signal`` drives the true logits; ``x_gappy`` has
    missing values to exercise the explicit imputation path.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for year in range(2008, 2026):
        for i in range(n_per_year):
            x_signal = float(rng.normal())
            true_local = softmax(np.array([-x_signal, 0.5, x_signal]))
            outcome_local = rng.choice(3, p=true_local)
            market_local = 0.75 * true_local + 0.25 * np.full(3, 1 / 3)
            market = np.full(K, 1e-4)
            market[HOLD - 1 : HOLD + 2] += market_local
            market /= market.sum()
            rows.append(
                {
                    "meeting_id": f"{year}-{i + 2:02d}-15",
                    "outcome_idx": HOLD - 1 + int(outcome_local),
                    "x_signal": x_signal,
                    "x_noise": float(rng.normal()),
                    "x_gappy": float(rng.normal()) if rng.uniform() > 0.15 else np.nan,
                    **dict(zip(PROB_COLUMNS, market, strict=True)),
                }
            )
    return pd.DataFrame(rows)


def year_split(frame: pd.DataFrame):
    years = frame["meeting_id"].str.slice(0, 4).astype(int)
    return frame[years <= 2020], frame[(years > 2020) & (years <= 2022)], frame[years > 2022]


# ---------------------------------------------------------------------------
# Every registered model: calibrated, full-grid, sums to 1.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["multinomial_logit", "ordinal_logit", "bayesian_shrinkage", "market_logit_adjustment"],
)
def test_registered_models_produce_valid_calibrated_vectors(name: str) -> None:
    train, validation, test = year_split(synthetic_frame())
    pipeline = make_model_pipeline(name, FEATURES)
    pipeline.fit(train, validation)
    probabilities = pipeline.predict_proba(test)
    assert probabilities.shape == (len(test), K)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-9)
    assert (probabilities >= 0).all()
    assert pipeline.best_params_ in load_model_grid(name)
    assert pipeline.calibrator_ is not None  # section 12 calibration happened


def test_constrained_gbm_pipeline_when_lightgbm_available() -> None:
    pytest.importorskip("lightgbm")
    train, validation, test = year_split(synthetic_frame())
    pipeline = make_model_pipeline("constrained_gbm", FEATURES)
    pipeline.fit(train, validation)
    probabilities = pipeline.predict_proba(test)
    assert probabilities.shape == (len(test), K)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-9)


# ---------------------------------------------------------------------------
# The section 11.2 identity: alpha=0, beta=1, gamma=0 -> p_market exactly.
# ---------------------------------------------------------------------------


def test_market_logit_recovers_market_exactly_at_identity_parameters() -> None:
    frame = synthetic_frame().head(40)
    market = frame[list(PROB_COLUMNS)].to_numpy()
    features = frame[["x_signal", "x_noise"]].to_numpy()
    recovered = MarketLogitAdjustment.probabilities(
        market, features, alpha=np.zeros(K), beta=1.0, gamma=np.zeros((K, 2))
    )
    assert np.allclose(recovered, market, atol=1e-9)


def test_market_logit_with_huge_penalties_stays_at_the_market() -> None:
    frame = synthetic_frame().head(80).fillna(0.0)
    market = frame[list(PROB_COLUMNS)].to_numpy()
    features = frame[["x_signal", "x_noise"]].to_numpy()
    labels = frame["outcome_idx"].to_numpy()
    model = MarketLogitAdjustment(alpha_penalty=1e6, beta_penalty=1e6, gamma_penalty=1e6)
    model.fit(features, labels, market)
    assert np.allclose(model.predict_proba(features, market), market, atol=1e-3)
    assert model.beta_ == pytest.approx(1.0, abs=1e-2)


def test_market_logit_never_scores_worse_than_the_market_in_sample() -> None:
    """The optimizer STARTS at the market (alpha=0, beta=1, gamma=0), so the
    penalized fit can only match or improve the training log loss."""
    frame = synthetic_frame().fillna(0.0)
    market = frame[list(PROB_COLUMNS)].to_numpy()
    features = frame[["x_signal", "x_noise"]].to_numpy()
    labels = frame["outcome_idx"].to_numpy()
    model = MarketLogitAdjustment(gamma_penalty=0.1).fit(features, labels, market)
    fitted_nll = per_meeting_log_loss(model.predict_proba(features, market), labels).mean()
    market_nll = per_meeting_log_loss(market, labels).mean()
    assert fitted_nll <= market_nll + 1e-6


# ---------------------------------------------------------------------------
# Ordinal model: uses the outcome ORDER.
# ---------------------------------------------------------------------------


def test_ordinal_model_learns_monotone_direction() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(size=(300, 1))
    latent = 1.5 * x[:, 0] + rng.logistic(size=300)
    y = np.clip(np.digitize(latent, [-2.0, 0.0, 2.0]) + HOLD - 2, 0, K - 1)
    model = ProportionalOddsOrdinal(ridge_lambda=0.1).fit(x, y)
    grid_levels = np.arange(K, dtype=float)
    low = model.predict_proba(np.array([[-2.0]]))[0] @ grid_levels
    high = model.predict_proba(np.array([[2.0]]))[0] @ grid_levels
    assert high > low  # larger signal -> higher expected bucket
    probs = model.predict_proba(x)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-9)


# ---------------------------------------------------------------------------
# Section 11.3 constraints are hard caps.
# ---------------------------------------------------------------------------


def test_gbm_constraints_are_enforced_before_any_training() -> None:
    with pytest.raises(ValidationError, match="shallow-tree cap"):
        ConstrainedGBM(max_depth=6)
    with pytest.raises(ValidationError, match="below the floor"):
        ConstrainedGBM(min_child_samples=5)
    with pytest.raises(ValidationError, match="few-estimators cap"):
        ConstrainedGBM(n_estimators=500)
    wide = np.zeros((100, 16))
    with pytest.raises(ValidationError, match="small-feature-set cap"):
        ConstrainedGBM().fit(wide, np.zeros(100, dtype=int))


def test_fold_pipeline_enforces_small_feature_set() -> None:
    with pytest.raises(ValidationError, match="deliberately small"):
        FoldPipeline(
            name="too_wide",
            estimator_factory=ProportionalOddsOrdinal,
            grid=[{}],
            feature_columns=[f"f{i}" for i in range(41)],
        )


# ---------------------------------------------------------------------------
# Ensemble (optional, section 11.2).
# ---------------------------------------------------------------------------


def test_log_pool_identities_and_weight_grid() -> None:
    grid = weight_grid(2)
    assert (1.0, 0.0) in grid and (0.5, 0.5) in grid
    assert all(abs(sum(weights) - 1.0) < 1e-12 for weights in grid)
    frame = synthetic_frame().head(10)
    p = frame[list(PROB_COLUMNS)].to_numpy()
    q = np.roll(p, 1, axis=1)
    q /= q.sum(axis=1, keepdims=True)
    assert np.allclose(log_pool([p, q], (1.0, 0.0)), p, atol=1e-9)


def test_ensemble_pipeline_combines_members() -> None:
    train, validation, test = year_split(synthetic_frame())
    ensemble = LogPoolEnsemble(
        {
            "multinomial": lambda: make_model_pipeline("multinomial_logit", FEATURES),
            "market_adjustment": lambda: make_model_pipeline("market_logit_adjustment", FEATURES),
        }
    )
    ensemble.fit(train, validation)
    probabilities = ensemble.predict_proba(test)
    assert probabilities.shape == (len(test), K)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-9)
    assert sum(ensemble.weights_) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Everything plugs into the section 13 walk-forward runner.
# ---------------------------------------------------------------------------


def test_model_pipeline_plugs_into_walk_forward_runner() -> None:
    frame = synthetic_frame()
    folds = load_fold_definitions()
    results = run_walk_forward(
        frame, folds, lambda fold: make_model_pipeline("multinomial_logit", FEATURES)
    )
    assert len(results) == len(folds)
    for fold, result in zip(folds, results, strict=True):
        assert result.probabilities.shape == (len(result.test_meeting_ids), K)
        assert {int(m[:4]) for m in result.test_meeting_ids} == set(fold.test_years)


# ---------------------------------------------------------------------------
# Config registry.
# ---------------------------------------------------------------------------


def test_model_grids_load_from_config() -> None:
    assert len(load_model_grid("multinomial_logit")) == 3
    assert len(load_model_grid("market_logit_adjustment")) == 3
    assert len(load_model_grid("constrained_gbm")) == 8
    with pytest.raises(ValidationError, match="no grid for model"):
        load_model_grid("fine_tuned_bert")  # never (plan section 7.5)
