# Data feasibility report (Phase 0)

Generated 2026-07-11 04:53:34 UTC by `scripts/data_feasibility_check.py`.
Machine-generated from live probes - do not edit; re-run the script to refresh.

Probes are HTTP reachability checks and tiny credentialed requests (a few KB at
most) - they demonstrate access, not data quality. Dataset-level validation
happens in Phases 1-3 (PROJECT_PLAN.md section 21).

## Bottom line

- **Available now**: `fomc_documents`, `fed_speeches`, `nyfed_effr`, `alfred`, `cleveland_inflation_nowcast`, `atlanta_gdpnow`, `philly_spf`
- **Needs a free API key**: (none)
- **Needs a paid subscription / account**: `zq_settlements.cme_datamine`, `zq_settlements.databento`, `fedwatch_api`
- **Has failing checks right now** (see details): `zq_settlements.cme_datamine`, `zq_settlements.cme_settlements_page`, `fedwatch_api`
- **Manual verification / decision pending**: `zq_settlements`, `sep_materials`

## Summary

| Source | Verdict |
|---|---|
| `fomc_documents` | AVAILABLE NOW - free, no credentials required |
| `fed_speeches` | AVAILABLE NOW - free, no credentials required |
| `zq_settlements` | PROVIDER DECISION PENDING (Phase 0 gate) - see per-provider verdicts |
| `zq_settlements.cme_datamine` | NEEDS PAID SUBSCRIPTION - no machine credentials defined; manual sign-up |
| `zq_settlements.databento` | NEEDS PAID SUBSCRIPTION - credentials not set |
| `zq_settlements.cme_settlements_page` | UNREACHABLE from this machine - see details |
| `fedwatch_api` | NEEDS PAID SUBSCRIPTION - credentials not set |
| `nyfed_effr` | AVAILABLE NOW - free, no credentials required |
| `alfred` | AVAILABLE NOW - credentials verified by live probe |
| `cleveland_inflation_nowcast` | AVAILABLE NOW - free, no credentials required |
| `atlanta_gdpnow` | AVAILABLE NOW - free, no credentials required |
| `philly_spf` | AVAILABLE NOW - free, no credentials required |
| `sep_materials` | NO AUTOMATED CHECKS - covered elsewhere or verify manually |

---

## `fomc_documents`

**Verdict: AVAILABLE NOW - free, no credentials required**

FOMC meeting calendars, statements, implementation notes, minutes, and SEP projection materials from the Federal Reserve Board website. Canonical source for data/processed/fomc_event_table.parquet.

- **Cost** (from config, plan section 7): Free, public.
- **Coverage** (from config, plan section 7): Statements since February 1994 (initially issued only when policy changed); a statement after every scheduled meeting since May 1999, formalized January 2000 - so full statement coverage for the 2008+ sample. Minutes released ~3 weeks after each meeting; SEP quarterly since October 2007 (dot plot since January 2012); press conferences quarterly April 2011 - December 2018, every meeting since January 2019. Calendar pages distinguish scheduled from unscheduled meetings. Announcement times MUST be sourced per meeting - three regimes: ~14:15 ET before April 2011 (and at non-press-conference meetings through 2012), 12:30 ET at press-conference meetings April 2011 - December 2012, 14:00 ET since March 2013.

| Check | Target | Status | Observed |
|---|---|---|---|
| calendar_page | `https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm` | OK | HTTP 200 |
| historical_archive | `https://www.federalreserve.gov/monetarypolicy/fomc_historical_year.htm` | OK | HTTP 200 |
| materials_search | `https://www.federalreserve.gov/monetarypolicy/materials/` | OK | HTTP 200 |

## `fed_speeches`

**Verdict: AVAILABLE NOW - free, no credentials required**

Federal Reserve speeches and testimony (plan section 7.5) - only documents timestamped BEFORE a forecast timestamp may become features.

- **Cost** (from config, plan section 7): Free, public.
- **Coverage** (from config, plan section 7): Board speeches archived on the site back to ~1996; regional Fed presidents' speeches live on the regional bank sites (collect in v2 as needed for voter-weighted scores). Blackout windows per plan section 7.5.

| Check | Target | Status | Observed |
|---|---|---|---|
| speeches_index | `https://www.federalreserve.gov/newsevents/speeches.htm` | OK | HTTP 200 |
| speeches_rss | `https://www.federalreserve.gov/feeds/speeches.xml` | OK | HTTP 200 |

## `zq_settlements`

**Verdict: PROVIDER DECISION PENDING (Phase 0 gate) - see per-provider verdicts**

Contract-level 30-Day Fed Funds (ZQ) daily settlement prices by contract month - required for the FedWatch replication. Continuous front-month series are NOT acceptable for the final benchmark (plan section 7.2).

- **Cost** (from config, plan section 7): Paid at any provider with full history; decision pending.
- **Coverage** (from config, plan section 7): Fed funds futures trade since 1988, so full 2008-2025 coverage exists at the official source. Provider decision is THE Phase 0 gate (plan section 21): if 2008-2010 contract-level data is unobtainable at reasonable cost, fall back to the validated 2015-2025 sample rather than faking earlier data (plan section 4).
- **Notes** (from config, plan section 7): CME licensing: raw settlement files must never be committed or redistributed.
- **Auth**: provider-dependent - see providers

### `zq_settlements.cme_datamine`

**Verdict: NEEDS PAID SUBSCRIPTION - no machine credentials defined; manual sign-up**

Official CME historical data store (EOD settlement files).

- **Cost** (from config, plan section 7): Paid, per-dataset EOD pricing. Official and complete. VERIFY quote in Phase 0.
- **Coverage** (from config, plan section 7): Full ZQ history, all contract months.
- **Notes** (from config, plan section 7): cmegroup.com properties reject scripted clients (bot protection: HTTP 403 or TLS handshake failure), so a FAIL here does not mean the portal is down - verify interactively in a browser.
- **Auth**: CME DataMine account

| Check | Target | Status | Observed |
|---|---|---|---|
| datamine_portal | `https://datamine.cmegroup.com` | FAIL | SSLError: HTTPSConnectionPool(host='datamine.cmegroup.com', port=443): Max retries exceeded with url: / (Caused by SSLError(SSLError(1, '[SSL: SSLV3_ALERT_HANDSHAKE_FAILURE] sslv3 alert handshake failure (_ssl.c:1000)'))) |

### `zq_settlements.databento`

**Verdict: NEEDS PAID SUBSCRIPTION - credentials not set**

Modern market-data API redistributing CME Globex MDP3 history.

- **Cost** (from config, plan section 7): Pay-as-you-go; EOD ZQ settlements for 15 years are cheap (dollars, not hundreds). VERIFY exact quote.
- **Coverage** (from config, plan section 7): CME Globex (GLBX.MDP3) dataset begins June 2010 - VERIFY; leaves a 2008-2010 gap vs the extended sample.
- **Auth**: API key (usage-based billing) — register at https://databento.com/signup
- **Credentials in environment**: `DATABENTO_API_KEY` NOT SET

| Check | Target | Status | Observed |
|---|---|---|---|
| databento_site | `https://databento.com` | OK | HTTP 200 |
| databento_key_probe | `DATABENTO_API_KEY` | SKIPPED | skipped - DATABENTO_API_KEY not set (usage-based subscription) |

### `zq_settlements.cme_settlements_page`

**Verdict: UNREACHABLE from this machine - see details**

Free daily settlements page - recent sessions only; validation use.

- **Cost** (from config, plan section 7): Free.
- **Coverage** (from config, plan section 7): Current/recent sessions only - sanity checks, not history.
- **Notes** (from config, plan section 7): cmegroup.com serves HTTP 403 to non-browser clients (bot protection); the page works interactively. A FAIL below reflects scripted access only.

| Check | Target | Status | Observed |
|---|---|---|---|
| settlements_page | `https://www.cmegroup.com/markets/interest-rates/stirs/30-day-federal-fund.settlements.html` | FAIL | HTTP 403 (expected [200]) |

## `fedwatch_api`

**Verdict: NEEDS PAID SUBSCRIPTION - credentials not set**

Official CME FedWatch probabilities (end-of-day) - the validated market benchmark for 2015+ (plan sections 4, 7.2).

- **Cost** (from config, plan section 7): Advertised "for as little as $25/month" (plan section 7.2). Requires CME Group Login plus API entitlement.
- **Coverage** (from config, plan section 7): End-of-day probabilities with extended history back to 2015 (the validated sample, plan section 4). Intraday (60-second) FedWatch history begins only 2025-11-01 - far too short for a backtest, so the T-1h horizon stays appendix-only (plan section 5).
- **Notes** (from config, plan section 7): cmegroup.com serves HTTP 403 to non-browser clients (bot protection), so the product-page check failing does not mean the API is down; the real access test is the OAuth probe once credentials exist.
- **Auth**: OAuth 2.0 client-credentials with entitled CME client API ID — register at https://www.cmegroup.com/market-data/market-data-api/fedwatch-api.html
- **Credentials in environment**: `CME_API_CLIENT_ID` NOT SET, `CME_API_CLIENT_SECRET` NOT SET

| Check | Target | Status | Observed |
|---|---|---|---|
| product_page | `https://www.cmegroup.com/market-data/market-data-api/fedwatch-api.html` | FAIL | HTTP 403 (expected [200]) |
| cme_oauth_probe | `CME_API_CLIENT_ID / CME_API_CLIENT_SECRET` | SKIPPED | skipped - credentials not set (paid subscription; plan section 7.2) |

## `nyfed_effr`

**Verdict: AVAILABLE NOW - free, no credentials required**

NY Fed reference-rate API for the daily effective federal funds rate (EFFR) - needed for the EFFR-target wedge (plan section 8.3) and the calendar-weighting mechanics (section 8.2).

- **Cost** (from config, plan section 7): Free, public API.
- **Coverage** (from config, plan section 7): The markets API serves daily EFFR back to at least July 2000 (values before 2016-03-01 are under the prior methodology; the methodology change itself is 2016-03-01) - fully covering the 2008+ sample. FRED series (EFFR from 2000-07, DFF from 1954) remain available as an optional cross-check / longer backfill.

| Check | Target | Status | Observed |
|---|---|---|---|
| effr_api_last | `https://markets.newyorkfed.org/api/rates/unsecured/effr/last/1.json` | OK | HTTP 200 |

## `alfred`

**Verdict: AVAILABLE NOW - credentials verified by live probe**

FRED/ALFRED point-in-time macro vintages. ALWAYS request vintage_dates - never revised series (no-leakage rule; tests/test_no_revised_macro_leakage.py).

- **Cost** (from config, plan section 7): Free.
- **Coverage** (from config, plan section 7): Vintage depth varies by series; most core macro series have ALFRED vintages predating 2008. Per-series vintage start dates are verified in Phase 3 (the leakage tests depend on them).
- **Auth**: free API key — register at https://fredaccount.stlouisfed.org/apikeys
- **Credentials in environment**: `FRED_API_KEY` set

| Check | Target | Status | Observed |
|---|---|---|---|
| api_reachable_keyless | `https://api.stlouisfed.org/fred/series?series_id=UNRATE&file_type=json` | OK | HTTP 400 |
| fred_key_probe | `https://api.stlouisfed.org/fred/series?series_id=UNRATE&file_type=json&api_key=***` | OK | HTTP 200 - key accepted |
| alfred_vintage_probe | `https://api.stlouisfed.org/fred/series/observations?series_id=UNRATE&file_type=json&vintage_dates=2015-01-01&observation_start=2014-06-01&observation_end=2014-06-01&api_key=***` | OK | HTTP 200 - key accepted |

## `cleveland_inflation_nowcast`

**Verdict: AVAILABLE NOW - free, no credentials required**

Cleveland Fed daily inflation nowcasts (CPI, core CPI, PCE, core PCE) - the pre-release side of the CPI/PCE nowcast residual features.

- **Cost** (from config, plan section 7): Free.
- **Coverage** (from config, plan section 7): Daily nowcasts published in real time since ~2014; downloadable archive of historical nowcasts on the same page - VERIFY archive depth and per-day timestamps in Phase 0 before relying on pre-2014 residuals.

| Check | Target | Status | Observed |
|---|---|---|---|
| nowcast_page | `https://www.clevelandfed.org/indicators-and-data/inflation-nowcasting` | OK | HTTP 200 |

## `atlanta_gdpnow`

**Verdict: AVAILABLE NOW - free, no credentials required**

Atlanta Fed GDPNow running nowcast of real GDP growth - the pre-release side of the gdpnow_residual feature.

- **Cost** (from config, plan section 7): Free.
- **Coverage** (from config, plan section 7): Public real-time estimates since 2014, with the model's archived estimate history (spreadsheet on the page) reaching back to ~2011 - VERIFY archive depth and vintage timestamps in Phase 0.

| Check | Target | Status | Observed |
|---|---|---|---|
| gdpnow_page | `https://www.atlantafed.org/cqer/research/gdpnow` | OK | HTTP 200 |
| plan_cited_url | `https://www.atlantafed.org/research-and-data/data/gdpnow` | OK | HTTP 200 |

## `philly_spf`

**Verdict: AVAILABLE NOW - free, no credentials required**

Philadelphia Fed Survey of Professional Forecasters - median/mean forecast history for the SPF residual features.

- **Cost** (from config, plan section 7): Free.
- **Coverage** (from config, plan section 7): Quarterly since 1968Q4 (ASA/NBER origins; Philadelphia Fed since 1990). Release dates are documented per survey - use them for point-in-time joins (a survey is usable only after its release date).

| Check | Target | Status | Observed |
|---|---|---|---|
| spf_page | `https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/survey-of-professional-forecasters` | OK | HTTP 200 |

## `sep_materials`

**Verdict: NO AUTOMATED CHECKS - covered elsewhere or verify manually**

Summary of Economic Projections tables/PDFs - subset of the FOMC projection materials; kept as a separate raw directory for the SEP feature builder (plan section 10.3).

- **Cost** (from config, plan section 7): Free, public.
- **Coverage** (from config, plan section 7): Quarterly since October 2007; median dots since January 2012.

