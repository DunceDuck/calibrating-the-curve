"""Calibration of market-implied probabilities (plan section 12).

The full menu, with the plan's usage guidance encoded:

======================  =====================================================
``temperature``         PRIMARY. One parameter: q_k proportional to p_k^(1/T),
                        fit by maximum likelihood.
``ridge_on_market_logits``  PRIMARY ALTERNATIVE. Vector scaling on market
                        log-probabilities - softmax(w * log p + b) - with a
                        ridge penalty anchoring (w, b) to the identity
                        (w=1, b=0), so sparsely observed outcome classes stay
                        close to the raw market probabilities.
``isotonic``            OPTIONAL, only with enough validation data (a loud
                        minimum-sample guard enforces this).
``dirichlet``           APPENDIX ONLY (likely too flexible): full-matrix
                        scaling softmax(A log p + b) with ridge toward A=I;
                        emits a UserWarning on fit.
======================  =====================================================

FOLD DISCIPLINE: every calibrator here must be fit STRICTLY on train /
validation data inside a walk-forward fold - never on the test period. The
runner in ``src.evaluation.walk_forward`` enforces this structurally (fit
never receives test rows) and ``tests/test_calibration_within_fold.py``
proves it. Calibrators are label-space agnostic (any number of ordered
outcome columns).
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.isotonic import IsotonicRegression

from src.utils.validation import require

#: Probability floor before logs/powers - keeps zero-mass buckets finite.
PROBABILITY_FLOOR = 1e-10


def validate_rows(probabilities: np.ndarray) -> np.ndarray:
    """Generic probability-matrix check: 2-D, non-negative, rows sum to 1."""
    matrix = np.asarray(probabilities, dtype=float)
    require(matrix.ndim == 2, f"probability matrix must be 2-D, got shape {matrix.shape}")
    require(bool((matrix >= -1e-12).all()), "negative probabilities in matrix")
    require(bool(np.allclose(matrix.sum(axis=1), 1.0, atol=1e-6)), "rows must sum to 1")
    return matrix


def _validated_fit_inputs(
    probabilities: np.ndarray, outcome_index
) -> tuple[np.ndarray, np.ndarray]:
    matrix = validate_rows(probabilities)
    outcomes = np.asarray(outcome_index, dtype=int)
    require(
        outcomes.ndim == 1 and len(outcomes) == matrix.shape[0],
        "outcome_index must be one integer per row",
    )
    require(
        bool((outcomes >= 0).all() and (outcomes < matrix.shape[1]).all()),
        "outcome indices outside the label grid",
    )
    return matrix, outcomes


def _log_probs(matrix: np.ndarray) -> np.ndarray:
    return np.log(np.clip(matrix, PROBABILITY_FLOOR, 1.0))


class TemperatureScaling:
    """Section 12 primary: q_k proportional to p_k^(1/T), T fit by MLE.

    T > 1 flattens an overconfident market, T < 1 sharpens, and T = 1 is kept
    whenever the optimizer cannot beat it - calibration never loses to the
    raw market in-sample.
    """

    floor = PROBABILITY_FLOOR

    def __init__(self) -> None:
        self.temperature_: float | None = None

    def _apply(self, matrix: np.ndarray, temperature: float) -> np.ndarray:
        powered = np.clip(matrix, self.floor, 1.0) ** (1.0 / temperature)
        return powered / powered.sum(axis=1, keepdims=True)

    def fit(self, probabilities: np.ndarray, outcome_index) -> TemperatureScaling:
        matrix, outcomes = _validated_fit_inputs(probabilities, outcome_index)

        def negative_log_likelihood(log_temperature: float) -> float:
            calibrated = self._apply(matrix, float(np.exp(log_temperature)))
            return float(-np.log(calibrated[np.arange(len(outcomes)), outcomes]).sum())

        result = minimize_scalar(
            negative_log_likelihood, bounds=(np.log(0.1), np.log(10.0)), method="bounded"
        )
        require(bool(result.success), f"temperature fit failed: {result.message}")
        best = float(np.exp(result.x))
        self.temperature_ = 1.0 if negative_log_likelihood(0.0) < result.fun else best
        return self

    def predict_proba(self, probabilities: np.ndarray) -> np.ndarray:
        require(self.temperature_ is not None, "fit() before predict_proba()")
        return validate_rows(self._apply(validate_rows(probabilities), self.temperature_))


class RidgeLogitCalibration:
    """Section 12 primary alternative: ridge multinomial calibration on logits.

    Vector scaling ``softmax(w * log p + b)`` with penalty
    ``alpha * (||w - 1||^2 + ||b||^2)`` anchoring the map to the identity:
    with no evidence (or for outcome classes rarely realized in training) the
    calibrated probabilities stay near the raw market ones.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        require(alpha >= 0, "alpha must be non-negative")
        self.alpha = alpha
        self.weights_: np.ndarray | None = None
        self.bias_: np.ndarray | None = None

    def _scores(self, log_probs: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
        return log_probs * weights + bias

    def fit(self, probabilities: np.ndarray, outcome_index) -> RidgeLogitCalibration:
        matrix, outcomes = _validated_fit_inputs(probabilities, outcome_index)
        n_outcomes = matrix.shape[1]
        log_probs = _log_probs(matrix)
        rows = np.arange(len(outcomes))

        def objective(theta: np.ndarray) -> float:
            weights, bias = theta[:n_outcomes], theta[n_outcomes:]
            scores = self._scores(log_probs, weights, bias)
            nll = float(-(scores[rows, outcomes] - logsumexp(scores, axis=1)).sum())
            penalty = self.alpha * (((weights - 1.0) ** 2).sum() + (bias**2).sum())
            return nll + penalty

        initial = np.concatenate([np.ones(n_outcomes), np.zeros(n_outcomes)])
        result = minimize(objective, initial, method="L-BFGS-B")
        require(bool(result.success), f"ridge logit calibration failed: {result.message}")
        self.weights_ = result.x[:n_outcomes]
        self.bias_ = result.x[n_outcomes:]
        return self

    def predict_proba(self, probabilities: np.ndarray) -> np.ndarray:
        require(self.weights_ is not None, "fit() before predict_proba()")
        scores = self._scores(_log_probs(validate_rows(probabilities)), self.weights_, self.bias_)
        return validate_rows(softmax(scores, axis=1))


class IsotonicCalibration:
    """Section 12: isotonic regression, ONLY with enough validation data.

    One-vs-rest isotonic per outcome column, renormalized. The minimum-sample
    guard is the plan's "only if enough validation data" made executable.
    """

    def __init__(self, min_samples: int = 50) -> None:
        self.min_samples = min_samples
        self.calibrators_: list[IsotonicRegression] | None = None

    def fit(self, probabilities: np.ndarray, outcome_index) -> IsotonicCalibration:
        matrix, outcomes = _validated_fit_inputs(probabilities, outcome_index)
        require(
            len(outcomes) >= self.min_samples,
            f"isotonic calibration needs >= {self.min_samples} meetings "
            f"(got {len(outcomes)}) - plan section 12: only with enough validation data",
        )
        self.calibrators_ = []
        for column in range(matrix.shape[1]):
            target = (outcomes == column).astype(float)
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            self.calibrators_.append(iso.fit(matrix[:, column], target))
        return self

    def predict_proba(self, probabilities: np.ndarray) -> np.ndarray:
        require(self.calibrators_ is not None, "fit() before predict_proba()")
        matrix = validate_rows(probabilities)
        calibrated = np.column_stack(
            [iso.predict(matrix[:, k]) for k, iso in enumerate(self.calibrators_)]
        )
        calibrated = np.clip(calibrated, PROBABILITY_FLOOR, None)
        return validate_rows(calibrated / calibrated.sum(axis=1, keepdims=True))


class DirichletCalibration(RidgeLogitCalibration):
    """Section 12 APPENDIX ONLY - likely too flexible for ~150 meetings.

    Full-matrix scaling ``softmax(A log p + b)`` with ridge toward A = I,
    b = 0. Emits a UserWarning on fit so it cannot slip into headline results
    unnoticed.
    """

    def _scores(self, log_probs: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
        n_outcomes = log_probs.shape[1]
        return log_probs @ weights.reshape(n_outcomes, n_outcomes).T + bias

    def fit(self, probabilities: np.ndarray, outcome_index) -> DirichletCalibration:
        warnings.warn(
            "DirichletCalibration is appendix-only (plan section 12) - likely too "
            "flexible for the FOMC sample size",
            UserWarning,
            stacklevel=2,
        )
        matrix, outcomes = _validated_fit_inputs(probabilities, outcome_index)
        n_outcomes = matrix.shape[1]
        log_probs = _log_probs(matrix)
        rows = np.arange(len(outcomes))
        identity = np.eye(n_outcomes).ravel()

        def objective(theta: np.ndarray) -> float:
            weights, bias = theta[: n_outcomes**2], theta[n_outcomes**2 :]
            scores = self._scores(log_probs, weights, bias)
            nll = float(-(scores[rows, outcomes] - logsumexp(scores, axis=1)).sum())
            penalty = self.alpha * (((weights - identity) ** 2).sum() + (bias**2).sum())
            return nll + penalty

        initial = np.concatenate([identity, np.zeros(n_outcomes)])
        result = minimize(objective, initial, method="L-BFGS-B")
        require(bool(result.success), f"dirichlet calibration failed: {result.message}")
        self.weights_ = result.x[: n_outcomes**2]
        self.bias_ = result.x[n_outcomes**2 :]
        return self


#: Registry keyed exactly like configs/model_grid.yaml's calibration section.
CALIBRATORS = {
    "temperature": TemperatureScaling,
    "ridge_on_market_logits": RidgeLogitCalibration,
    "isotonic": IsotonicCalibration,
    "dirichlet": DirichletCalibration,
}


def make_calibrator(name: str, **kwargs):
    """Instantiate a calibrator by its config name (loud on unknown names)."""
    require(name in CALIBRATORS, f"unknown calibrator {name!r}; choose from {sorted(CALIBRATORS)}")
    return CALIBRATORS[name](**kwargs)
