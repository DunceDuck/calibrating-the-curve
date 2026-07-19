"""Offline tests for the communication (plan section 10.4) and regime
(section 10.5) feature blocks: lexicon scoring, the blackout window, hard
exclusion of current-meeting materials, voter weighting, cycle/ZLB/QT-QE
flags, and the no-election-features rule.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src.features.communication_features import (
    COMMUNICATION_FEATURES_V1,
    COMMUNICATION_FEATURES_V2,
    blackout_start_et,
    build_communication_features,
    lexicon_score,
    usable_documents,
)
from src.features.regime_features import (
    REGIME_FEATURES,
    build_regime_features,
    cycle_flags,
    qt_qe_regime,
)
from src.utils.dates import ET, et_timestamp
from src.utils.validation import ValidationError

MEETING = dt.date(2025, 6, 18)
PREVIOUS_MEETING = dt.date(2025, 5, 7)
CALENDAR = [dt.date(2025, 3, 19), PREVIOUS_MEETING, MEETING, dt.date(2025, 7, 30)]

HAWKISH_TEXT = "Inflation pressures remain elevated; further tightening may be appropriate."
DOVISH_TEXT = "The committee stands ready to ease; downside risks and weakness warrant cuts."


def doc(
    doc_type: str,
    release: str,
    text: str,
    speaker: str = "",
    is_chair: bool = False,
    is_voter: bool = False,
    release_timestamp_et: dt.datetime | None = None,
) -> dict:
    return {
        "doc_type": doc_type,
        "release_date": pd.Timestamp(release),
        "text": text,
        "speaker": speaker,
        "is_chair": is_chair,
        "is_voter": is_voter,
        "release_timestamp_et": release_timestamp_et,
    }


def corpus() -> pd.DataFrame:
    return pd.DataFrame(
        [
            doc("statement", "2025-03-19", DOVISH_TEXT),
            doc("statement", "2025-05-07", HAWKISH_TEXT),
            doc("minutes", "2025-05-28", HAWKISH_TEXT),
            doc("speech", "2025-05-20", HAWKISH_TEXT, "Chair", is_chair=True, is_voter=True),
            doc("speech", "2025-06-02", DOVISH_TEXT, "NonVoter", is_voter=False),
            # current-meeting materials that must NEVER leak:
            doc("statement", "2025-06-18", HAWKISH_TEXT),
            doc("minutes", "2025-07-09", HAWKISH_TEXT),
        ]
    )


def build_single(timestamp: dt.datetime, version: str = "v2", **kwargs):
    forecasts = pd.DataFrame(
        {"meeting_id": [MEETING.isoformat()], "forecast_timestamp_et": [timestamp]}
    )
    features, report = build_communication_features(
        forecasts, corpus(), CALENDAR, version=version, **kwargs
    )
    return features.iloc[0], report


# ---------------------------------------------------------------------------
# Lexicon scoring.
# ---------------------------------------------------------------------------


def test_lexicon_scores_sign_and_range() -> None:
    assert lexicon_score(HAWKISH_TEXT) > 0.5
    assert lexicon_score(DOVISH_TEXT) < -0.5
    assert lexicon_score("The committee met and had lunch.") == 0.0
    assert -1.0 <= lexicon_score(HAWKISH_TEXT + " " + DOVISH_TEXT) <= 1.0


# ---------------------------------------------------------------------------
# Blackout window: second Saturday before the meeting, 00:00 ET.
# ---------------------------------------------------------------------------


def test_blackout_starts_second_saturday_at_midnight() -> None:
    start = blackout_start_et(MEETING)  # Wed 2025-06-18 -> Sat 2025-06-07
    assert start == dt.datetime(2025, 6, 7, 0, 0, tzinfo=ET)
    assert start.weekday() == 5


def test_blackout_flag_across_horizons() -> None:
    inside, _ = build_single(et_timestamp(dt.date(2025, 6, 11), dt.time(16, 0)))  # T-7d
    outside, _ = build_single(et_timestamp(dt.date(2025, 6, 4), dt.time(16, 0)))  # T-14d
    boundary, _ = build_single(et_timestamp(dt.date(2025, 6, 7), dt.time(0, 0)))
    just_before, _ = build_single(
        et_timestamp(dt.date(2025, 6, 7), dt.time(0, 0)) - dt.timedelta(seconds=1)
    )
    assert inside["blackout_started_flag"] == 1.0
    assert outside["blackout_started_flag"] == 0.0
    assert boundary["blackout_started_flag"] == 1.0
    assert just_before["blackout_started_flag"] == 0.0


# ---------------------------------------------------------------------------
# NO current-meeting materials, ever.
# ---------------------------------------------------------------------------


def test_current_meeting_statement_never_enters() -> None:
    t_1d = et_timestamp(dt.date(2025, 6, 17), dt.time(16, 0))
    usable = usable_documents(corpus(), MEETING, t_1d)
    assert not (pd.to_datetime(usable["release_date"]).dt.date >= MEETING).any()
    row, _ = build_single(t_1d)
    # prior statement = May 7 (hawkish), NOT the June 18 statement:
    assert row["prior_statement_hawkish_score"] == pytest.approx(lexicon_score(HAWKISH_TEXT))


def test_hard_guard_blocks_mislabeled_same_day_documents() -> None:
    """Even a corpus row claiming an early-morning announcement-day release is
    refused: release_date >= announcement_date is out, unconditionally."""
    poisoned = corpus()
    poisoned.loc[len(poisoned)] = doc(
        "statement",
        MEETING.isoformat(),
        DOVISH_TEXT,
        release_timestamp_et=dt.datetime(2025, 6, 18, 8, 0, tzinfo=ET),
    )
    late_forecast = et_timestamp(dt.date(2025, 6, 18), dt.time(10, 0))
    usable = usable_documents(poisoned, MEETING, late_forecast)
    assert not (pd.to_datetime(usable["release_date"]).dt.date >= MEETING).any()


def test_minutes_only_after_their_release_is_usable() -> None:
    before, _ = build_single(et_timestamp(dt.date(2025, 5, 28), dt.time(16, 0)))
    after, _ = build_single(et_timestamp(dt.date(2025, 5, 29), dt.time(16, 0)))
    assert np.isnan(before["prior_minutes_hawkish_score"])  # date-only: next business day
    assert after["prior_minutes_hawkish_score"] == pytest.approx(lexicon_score(HAWKISH_TEXT))


# ---------------------------------------------------------------------------
# v1 / v2 feature values.
# ---------------------------------------------------------------------------


def test_v1_is_metadata_only() -> None:
    row, _ = build_single(et_timestamp(dt.date(2025, 6, 11), dt.time(16, 0)), version="v1")
    assert set(COMMUNICATION_FEATURES_V1) <= set(row.index)
    assert "prior_statement_hawkish_score" not in row.index


def test_statement_change_score_is_prior_minus_before_prior() -> None:
    row, _ = build_single(et_timestamp(dt.date(2025, 6, 17), dt.time(16, 0)))
    expected = lexicon_score(HAWKISH_TEXT) - lexicon_score(DOVISH_TEXT)
    assert row["prior_statement_change_score"] == pytest.approx(expected)


def test_speech_scores_window_weighting_and_recency() -> None:
    row, _ = build_single(et_timestamp(dt.date(2025, 6, 17), dt.time(16, 0)))
    chair_score = lexicon_score(HAWKISH_TEXT)
    nonvoter_score = lexicon_score(DOVISH_TEXT)
    assert row["speech_hawkish_score_mean"] == pytest.approx((chair_score + nonvoter_score) / 2)
    assert row["chair_speech_hawkish_score"] == pytest.approx(chair_score)
    weighted = (1.0 * chair_score + 0.25 * nonvoter_score) / 1.25
    assert row["voter_weighted_speech_score"] == pytest.approx(weighted)
    assert row["days_since_last_speech"] == float((dt.date(2025, 6, 17) - dt.date(2025, 6, 2)).days)


def test_missing_pieces_are_reported_never_imputed() -> None:
    early = et_timestamp(dt.date(2025, 3, 25), dt.time(16, 0))
    forecasts = pd.DataFrame(
        {"meeting_id": [dt.date(2025, 5, 7).isoformat()], "forecast_timestamp_et": [early]}
    )
    features, report = build_communication_features(
        forecasts, corpus(), CALENDAR, version="v2", strict=False
    )
    row = features.iloc[0]
    assert np.isnan(row["prior_minutes_hawkish_score"])  # May minutes not out yet
    assert "prior_minutes_hawkish_score" in report
    assert set(COMMUNICATION_FEATURES_V2) <= set(features.columns)


def test_strict_requires_a_usable_prior_statement() -> None:
    forecasts = pd.DataFrame(
        {
            "meeting_id": ["2025-06-18"],
            "forecast_timestamp_et": [et_timestamp(dt.date(2025, 6, 17), dt.time(16, 0))],
        }
    )
    empty = corpus().iloc[0:0]
    with pytest.raises(ValidationError, match="no usable prior statement"):
        build_communication_features(forecasts, empty, CALENDAR, version="v2", strict=True)


# ---------------------------------------------------------------------------
# Regime features (section 10.5).
# ---------------------------------------------------------------------------


def event_table() -> pd.DataFrame:
    rows = [
        ("2025-03-19", True, True, 0.0, 4.375),
        ("2025-05-07", True, False, -25.0, 4.375),
        ("2025-06-18", True, True, 0.0, 4.125),
        ("2025-07-30", True, False, 0.0, 4.125),
    ]
    return pd.DataFrame(
        rows,
        columns=["meeting_id", "scheduled_flag", "sep_flag", "delta_mid_bp", "pre_target_mid"],
    )


def regime_row(meeting: str, timestamp: dt.datetime, **extra):
    forecasts = pd.DataFrame(
        {"meeting_id": [meeting], "forecast_timestamp_et": [timestamp], **extra}
    )
    features, report = build_regime_features(forecasts, event_table())
    return features.iloc[0], report


def test_spacing_sep_flag_and_cycle_flags() -> None:
    row, _ = regime_row("2025-06-18", et_timestamp(dt.date(2025, 6, 11), dt.time(16, 0)))
    assert row["days_since_last_meeting"] == float((MEETING - PREVIOUS_MEETING).days)
    assert row["sep_meeting_flag"] == 1.0
    # last non-zero prior move is the May 7 cut; the March hold does not vote:
    assert row["easing_cycle_flag"] == 1.0
    assert row["tightening_cycle_flag"] == 0.0


def test_cycle_flags_survive_holds_and_flip_on_hikes() -> None:
    assert cycle_flags([-25.0, 0.0, 0.0]) == (1.0, 0.0)
    assert cycle_flags([-25.0, 25.0, 0.0]) == (0.0, 1.0)
    assert cycle_flags([0.0, 0.0]) == (0.0, 0.0)
    assert cycle_flags([]) == (0.0, 0.0)


def test_zlb_flag_from_policy_series_asof() -> None:
    policy = pd.DataFrame(
        {"lower": 0.00, "upper": 0.25},
        index=pd.date_range("2025-01-01", "2025-12-31", freq="D"),
        dtype=float,
    )
    forecasts = pd.DataFrame(
        {
            "meeting_id": ["2025-06-18"],
            "forecast_timestamp_et": [et_timestamp(dt.date(2025, 6, 11), dt.time(16, 0))],
        }
    )
    features, _ = build_regime_features(forecasts, event_table(), policy=policy)
    assert features.iloc[0]["zlb_flag"] == 1.0
    row, report = regime_row("2025-06-18", et_timestamp(dt.date(2025, 6, 11), dt.time(16, 0)))
    assert row["zlb_flag"] == 0.0  # pre_target_mid fallback: 4.125
    assert "zlb_flag" in report  # the fallback is reported, not silent


def test_qt_qe_episode_lookup() -> None:
    assert qt_qe_regime(dt.date(2021, 1, 15)) == 1.0  # pandemic QE
    assert qt_qe_regime(dt.date(2023, 6, 15)) == -1.0  # QT2
    assert qt_qe_regime(dt.date(2016, 6, 15)) == 0.0  # between episodes
    assert qt_qe_regime(dt.date(2018, 3, 21)) == -1.0  # QT1


def test_market_uncertain_flag_threshold_and_nan_passthrough() -> None:
    certain, _ = regime_row(
        "2025-06-18", et_timestamp(dt.date(2025, 6, 11), dt.time(16, 0)), market_max_prob=[0.95]
    )
    uncertain, _ = regime_row(
        "2025-06-18", et_timestamp(dt.date(2025, 6, 11), dt.time(16, 0)), market_max_prob=[0.70]
    )
    missing, report = regime_row("2025-06-18", et_timestamp(dt.date(2025, 6, 11), dt.time(16, 0)))
    assert certain["market_uncertain_flag"] == 0.0
    assert uncertain["market_uncertain_flag"] == 1.0
    assert np.isnan(missing["market_uncertain_flag"])
    assert "market_uncertain_flag" in report


def test_no_election_cycle_features() -> None:
    """Section 10.5's explicit warning, enforced."""
    for name in REGIME_FEATURES + COMMUNICATION_FEATURES_V2:
        assert "election" not in name.lower()
