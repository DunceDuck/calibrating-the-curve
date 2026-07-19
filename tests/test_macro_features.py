"""Offline unit tests for the macro feature layer (plan sections 7.4, 10.2):
first-release extraction, honest nowcast-residual computations, snapshot
transforms, and the fail-loud availability contract. Synthetic fixtures only.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src.features.asof_join import latest_value_asof
from src.features.macro_features import (
    ALL_MACRO_FEATURES,
    annualized_3m_percent,
    avg_4wk,
    avg_monthly_change_3m,
    build_macro_features,
    cleveland_residual_events,
    first_release_events,
    gdpnow_residual_events,
    mom_percent_first_release,
    residual_panel,
    spf_residual_events,
    yoy_percent,
)
from src.utils.dates import et_timestamp
from src.utils.validation import ValidationError


def panel_rows(series_id: str, vintage: str, obs_values: dict[str, float]) -> list[dict]:
    return [
        {
            "series_id": series_id,
            "vintage_date": pd.Timestamp(vintage),
            "obs_date": pd.Timestamp(obs),
            "value": value,
        }
        for obs, value in obs_values.items()
    ]


def core_cpi_panel() -> pd.DataFrame:
    """Two vintages: April first print (MoM +0.5%), then May first print
    (MoM +0.3%) with April REVISED - the revision must never touch the
    first-print residual."""
    rows = panel_rows(
        "CPILFESL", "2025-05-13", {"2025-03-01": 320.0, "2025-04-01": 321.6}
    ) + panel_rows(
        "CPILFESL",
        "2025-06-11",
        # May's first-print MoM is measured against April AS REVISED in this
        # same vintage (321.8): 321.8 * 1.003 = 322.7654 -> +0.3%.
        {"2025-03-01": 320.0, "2025-04-01": 321.8, "2025-05-01": 322.7654},
    )
    return pd.DataFrame(rows)


def core_cpi_nowcasts() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "series": "core_cpi",
            "target_month": pd.to_datetime(
                ["2025-04-01", "2025-04-01", "2025-04-01", "2025-04-01", "2025-05-01", "2025-05-01"]
            ),
            "nowcast_date": pd.to_datetime(
                ["2025-05-09", "2025-05-12", "2025-05-13", "2025-05-14", "2025-06-02", "2025-06-10"]
            ),
            "mom_percent": [0.32, 0.34, 0.50, 0.50, 0.25, 0.28],
        }
    )


# ---------------------------------------------------------------------------
# First-release extraction.
# ---------------------------------------------------------------------------


def test_first_release_events_keep_first_prints_not_revisions() -> None:
    events = first_release_events(core_cpi_panel(), "CPILFESL").set_index("obs_date")
    april = events.loc[pd.Timestamp("2025-04-01")]
    assert april["first_value"] == 321.6  # NOT the revised 321.8
    assert april["release_date"] == pd.Timestamp("2025-05-13")
    assert april["prev_value"] == 320.0  # March, from the SAME vintage


def test_mom_first_release_uses_same_vintage_prior_month() -> None:
    mom = mom_percent_first_release(core_cpi_panel(), "CPILFESL").set_index("obs_date")
    assert mom.loc[pd.Timestamp("2025-04-01"), "actual"] == pytest.approx(0.5, abs=1e-9)
    assert mom.loc[pd.Timestamp("2025-05-01"), "actual"] == pytest.approx(0.3, abs=1e-9)


# ---------------------------------------------------------------------------
# Cleveland nowcast residuals (section 7.4: actual first release minus the
# LAST pre-release nowcast; release-day nowcasts are excluded).
# ---------------------------------------------------------------------------


def test_cleveland_residual_uses_last_strictly_prerelease_nowcast() -> None:
    events = cleveland_residual_events(
        core_cpi_panel(), core_cpi_nowcasts(), "CPILFESL", "core_cpi"
    ).set_index("obs_date")
    april = events.loc[pd.Timestamp("2025-04-01")]
    assert april["nowcast_date"] == pd.Timestamp("2025-05-12")  # not the 05-13 print
    assert april["nowcast"] == pytest.approx(0.34)
    assert april["residual"] == pytest.approx(0.5 - 0.34, abs=1e-9)
    may = events.loc[pd.Timestamp("2025-05-01")]
    assert may["residual"] == pytest.approx(0.3 - 0.28, abs=1e-9)


def test_month_with_only_release_day_nowcast_is_dropped_not_leaked() -> None:
    nowcasts = core_cpi_nowcasts()
    only_release_day = nowcasts[
        ~((nowcasts["target_month"] == "2025-04-01") & (nowcasts["nowcast_date"] < "2025-05-13"))
    ]
    events = cleveland_residual_events(core_cpi_panel(), only_release_day, "CPILFESL", "core_cpi")
    assert pd.Timestamp("2025-04-01") not in set(events["obs_date"])  # dropped
    assert pd.Timestamp("2025-05-01") in set(events["obs_date"])  # unaffected


# ---------------------------------------------------------------------------
# GDPNow residual (advance estimate vs last pre-release model run).
# ---------------------------------------------------------------------------


def test_gdpnow_residual_from_advance_estimate() -> None:
    panel = pd.DataFrame(
        panel_rows("GDPC1", "2025-04-30", {"2024-10-01": 20000.0, "2025-01-01": 20150.0})
    )
    gdpnow = pd.DataFrame(
        {
            "forecast_date": pd.to_datetime(["2025-04-25", "2025-04-30"]),
            "target_quarter": pd.to_datetime(["2025-01-01", "2025-01-01"]),
            "growth_annualized": [2.5, 3.0],  # release-day run must be ignored
        }
    )
    events = gdpnow_residual_events(panel, gdpnow)
    assert len(events) == 1
    advance_growth = ((20150.0 / 20000.0) ** 4 - 1.0) * 100.0  # 3.0339%
    assert events.iloc[0]["actual"] == pytest.approx(advance_growth, abs=1e-9)
    assert events.iloc[0]["nowcast"] == pytest.approx(2.5)
    assert events.iloc[0]["residual"] == pytest.approx(advance_growth - 2.5, abs=1e-9)


# ---------------------------------------------------------------------------
# SPF residual (realized quarterly average of first prints vs prior median).
# ---------------------------------------------------------------------------


def test_spf_unemployment_residual() -> None:
    panel = pd.DataFrame(
        panel_rows("UNRATE", "2025-05-02", {"2025-04-01": 4.2})
        + panel_rows("UNRATE", "2025-06-06", {"2025-04-01": 4.2, "2025-05-01": 4.3})
        + panel_rows(
            "UNRATE", "2025-07-03", {"2025-04-01": 4.2, "2025-05-01": 4.3, "2025-06-01": 4.4}
        )
    )
    spf = pd.DataFrame(
        {
            "variable": ["UNRATE", "UNRATE"],
            "release_date": pd.to_datetime(["2025-05-16", "2025-08-15"]),
            "target_quarter": pd.to_datetime(["2025-04-01", "2025-04-01"]),
            "median": [4.1, 4.3],  # the August survey is AFTER realization: excluded
        }
    )
    events = spf_residual_events(panel, spf, "UNRATE")
    assert len(events) == 1
    event = events.iloc[0]
    assert event["obs_date"] == pd.Timestamp("2025-04-01")  # Q2-2025
    assert event["actual"] == pytest.approx((4.2 + 4.3 + 4.4) / 3, abs=1e-9)
    assert event["nowcast"] == pytest.approx(4.1)
    assert event["release_date"] == pd.Timestamp("2025-07-03")  # known once June printed
    assert event["residual"] == pytest.approx(4.3 - 4.1, abs=1e-9)


# ---------------------------------------------------------------------------
# Residual events flow through the same as-of availability rule.
# ---------------------------------------------------------------------------


def test_residual_invisible_until_release_becomes_usable() -> None:
    events = cleveland_residual_events(
        core_cpi_panel(), core_cpi_nowcasts(), "CPILFESL", "core_cpi"
    )
    panel = residual_panel(events, "core_cpi_nowcast_residual")
    release_day_close = et_timestamp(dt.date(2025, 5, 13), dt.time(16, 0))
    with pytest.raises(ValidationError, match="refusing to fall back"):
        latest_value_asof(panel, "core_cpi_nowcast_residual", release_day_close)
    next_midnight = et_timestamp(dt.date(2025, 5, 14), dt.time(0, 0))
    value, obs_date, _ = latest_value_asof(panel, "core_cpi_nowcast_residual", next_midnight)
    assert value == pytest.approx(0.16, abs=1e-9)
    assert obs_date == dt.date(2025, 4, 1)


# ---------------------------------------------------------------------------
# Snapshot transforms.
# ---------------------------------------------------------------------------


def monthly_snapshot(values: list[float], end: str = "2025-04-01") -> pd.Series:
    index = pd.date_range(end=end, periods=len(values), freq="MS")
    return pd.Series(values, index=index, name="SYN")


def test_transforms_on_synthetic_snapshots() -> None:
    flat_then_rising = monthly_snapshot([100.0] * 10 + [101.0, 102.0, 102.5])
    assert yoy_percent(flat_then_rising) == pytest.approx(2.5, abs=1e-9)
    assert annualized_3m_percent(flat_then_rising) == pytest.approx(
        (1.025**4 - 1.0) * 100.0, abs=1e-9
    )
    payrolls = monthly_snapshot([150000.0, 150100.0, 150250.0, 150400.0])
    assert avg_monthly_change_3m(payrolls) == pytest.approx((100 + 150 + 150) / 3, abs=1e-9)
    claims = monthly_snapshot([220.0, 230.0, 210.0, 240.0])
    assert avg_4wk(claims) == pytest.approx(225.0)


def test_transforms_fail_loudly_without_enough_history() -> None:
    with pytest.raises(ValidationError, match="12 months"):
        yoy_percent(monthly_snapshot([100.0] * 6))
    with pytest.raises(ValidationError, match="4 observations"):
        avg_monthly_change_3m(monthly_snapshot([1.0, 2.0]))


# ---------------------------------------------------------------------------
# The builder: derived features, explicit gaps, strictness, honest names.
# ---------------------------------------------------------------------------


def small_real_shape_panel() -> pd.DataFrame:
    pce_levels = {f"2024-{m:02d}-01": 100.0 for m in range(4, 13)} | {
        "2025-01-01": 100.0,
        "2025-02-01": 101.0,
        "2025-03-01": 102.0,
        "2025-04-01": 102.5,
    }
    rows = (
        panel_rows("PCEPILFE", "2025-05-30", pce_levels)
        + panel_rows("UNRATE", "2025-06-06", {"2025-04-01": 4.2, "2025-05-01": 4.3})
        + panel_rows("NROU", "2025-02-01", {"2025-01-01": 4.0})
    )
    return pd.DataFrame(rows)


def forecast_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "meeting_id": ["2025-06-18"],
            "horizon": ["T-1d"],
            "forecast_timestamp_et": [et_timestamp(dt.date(2025, 6, 17), dt.time(16, 0))],
        }
    )


def test_builder_computes_derived_features_and_reports_gaps() -> None:
    features, report = build_macro_features(
        forecast_frame(), small_real_shape_panel(), strict=False
    )
    row = features.iloc[0]
    assert row["core_pce_yoy"] == pytest.approx(2.5, abs=1e-9)
    assert row["core_pce_minus_target"] == pytest.approx(0.5, abs=1e-9)
    assert row["unemployment_gap"] == pytest.approx(4.3 - 4.0, abs=1e-9)
    # No nowcast files were provided: residual columns are explicit NaN + reason.
    assert np.isnan(row["core_cpi_nowcast_residual"])
    assert report["core_cpi_nowcast_residual"] == "Cleveland nowcast file not loaded"
    assert report["gdpnow_latest"] == "GDPNow history file not loaded"
    # Series absent from the panel (e.g. NFCI) are NaN with a counted reason.
    assert np.isnan(row["nfci"])
    assert "rows have no usable vintage" in report["nfci"]


def test_builder_strict_mode_raises_instead_of_nan() -> None:
    with pytest.raises(ValidationError, match="core_cpi_yoy"):
        build_macro_features(forecast_frame(), small_real_shape_panel(), strict=True)


def test_feature_names_are_honest() -> None:
    """Section 7.4: no feature may masquerade as a 'consensus surprise'."""
    for name in ALL_MACRO_FEATURES:
        assert "consensus" not in name.lower()
        assert "surprise" not in name.lower()
    assert all(name.endswith("_residual") for name in ALL_MACRO_FEATURES if "nowcast" in name)


# ---------------------------------------------------------------------------
# Nowcast normalizers (SPF / GDPNow local Excel; Cleveland Wayback parsers).
# ---------------------------------------------------------------------------


def test_spf_rows_melt_horizons_to_target_quarters() -> None:
    import pandas as pd

    from src.features.macro_features import spf_release_date, spf_rows

    wide = pd.DataFrame(
        {
            "YEAR": [2024],
            "QUARTER": [2],
            "UNEMP1": [3.9],  # 2024Q1 (survey quarter - 1)
            "UNEMP2": [4.0],  # 2024Q2 (nowcast)
            "UNEMP3": [4.1],  # 2024Q3
            "UNEMP4": [4.2],
            "UNEMP5": [4.3],
            "UNEMP6": [float("nan")],  # missing horizon dropped
        }
    )
    rows = spf_rows(wide, "UNRATE").set_index("target_quarter")
    assert rows.loc["2024-01-01", "median"] == 3.9  # UNEMP1 -> prior quarter
    assert rows.loc["2024-04-01", "median"] == 4.0  # UNEMP2 -> nowcast
    assert rows.loc["2024-10-01", "median"] == 4.2
    assert "2025-07-01" not in rows.index  # UNEMP6 was NaN
    assert (rows["variable"] == "UNRATE").all()
    # Q2 survey -> released mid-May (2nd month of the quarter, day 15)
    assert spf_release_date(2024, 2) == __import__("datetime").date(2024, 5, 15)
    assert (rows["release_date"] == "2024-05-15").all()


def test_gdpnow_rows_union_and_quarter_start() -> None:
    import pandas as pd

    from src.features.macro_features import gdpnow_rows

    archives = pd.DataFrame(
        {
            "Forecast Date": ["2014-05-01", "2014-05-02"],
            "Quarter being forecasted": ["2014-06-30", "2014-06-30"],
            "GDP Nowcast": [4.5, 4.6],
        }
    )
    deep = pd.DataFrame(
        {
            "Forecast Date": ["2011-08-25", "2011-08-30"],
            "Quarter being forecasted": ["2011-09-30", "2011-09-30"],
            "GDP Nowcast": [0.7, float("nan")],  # NaN nowcast dropped
        }
    )
    frame = gdpnow_rows({"TrackingArchives": archives, "TrackingDeepArchives": deep})
    assert len(frame) == 3  # one deep row dropped for NaN
    assert set(frame["target_quarter"].astype(str)) == {"2014-04-01", "2011-07-01"}
    assert frame.sort_values("forecast_date").iloc[0]["growth_annualized"] == 0.7


def test_cleveland_csv_parser_resolves_publish_dates() -> None:
    import datetime as dt

    from src.data.fetch_cleveland_nowcasts import parse_nowcast_csv

    text = (
        "Month,CPI,Core CPI,PCE,Core PCE,Updated\n"
        "October 2025,0.24,0.25,0.23,0.24,10/08\n"
        "December 2025,0.30,0.28,0.26,0.25,01/06\n"  # published Jan of NEXT year
    )
    rows = parse_nowcast_csv(text, dt.date(2026, 1, 10))
    by = {(r["series"], r["target_month"]): r for r in rows}
    assert by[("core_cpi", "2025-10-01")]["mom_percent"] == 0.25
    # 10/08 resolves to 2025 (<= capture), 01/06 to 2026 (the capture year)
    assert by[("cpi", "2025-10-01")]["nowcast_date"] == "2025-10-08"
    assert by[("core_pce", "2025-12-01")]["nowcast_date"] == "2026-01-06"
    assert {r["series"] for r in rows} == {"cpi", "core_cpi", "pce", "core_pce"}


def test_cleveland_json_parser_skips_stale_templates() -> None:
    import datetime as dt
    import json

    from src.data.fetch_cleveland_nowcasts import parse_nowcast_json

    good = json.dumps(
        [
            {
                "chart": {"_comment": "2023-08-30 00:00"},
                "categories": [{"category": [{"label": "08/30"}, {"label": "Core PCE Aug"}]}],
                "dataset": [
                    {
                        "seriesname": "Core PCE Inflation",
                        "data": [{"value": ""}, {"value": "0.21"}],
                    },
                ],
            }
        ]
    )
    rows = parse_nowcast_json(good, dt.date(2023, 8, 31))
    assert rows == [
        {
            "series": "core_pce",
            "target_month": "2023-08-01",
            "nowcast_date": "2023-08-31",
            "mom_percent": 0.21,
        }
    ]
    # A capture whose embedded comment is years from the capture date is skipped.
    stale = json.dumps(
        [
            {
                "chart": {"_comment": "2013-07-01"},
                "categories": [{"category": [{"label": "PCE Jul"}]}],
                "dataset": [{"seriesname": "PCE Inflation", "data": [{"value": "0.1"}]}],
            }
        ]
    )
    assert parse_nowcast_json(stale, dt.date(2023, 1, 25)) == []
