# Feature contract

Every feature in `configs/feature_sets.yaml` is listed here with its
definition, source, **availability timestamp** (the earliest moment it may
enter a forecast), and the **leakage guard** that enforces that timing in
code. This is the §6/§10 contract: a feature used at forecast timestamp *t*
(16:00 ET on the horizon's forecast date) must have been knowable at *t*.

Universal rules (PROJECT_PLAN.md §6):

1. **Timestamp rule** — a data point with release timestamp `r` is usable iff
   `r ≤ t`. Date-only releases get the conservative rule: usable from
   **midnight ET of the next business day** (`release_usable_timestamp_et`);
   an exact `release_timestamp_et`, where the source provides one, overrides.
2. **Futures rule** — ZQ daily settlements are struck 14:59–15:00 ET, *after*
   the 14:00 ET statement: **an announcement-day settlement is never
   pre-announcement data.** All settlement access flows through the single
   chokepoint `pre_announcement_settlements` (see
   [no_announcement_day_settlement_leakage.md](no_announcement_day_settlement_leakage.md)).
3. **Vintage rule** — macro history is read from the ALFRED vintage that was
   current at *t*, never from today's revised series (`vintage_asof`; the
   join refuses to fall back and writes `{series}_obs_date` /
   `{series}_vintage` audit columns).
4. **Missing means missing** — a feature that cannot be computed as-of *t*
   is NaN and is counted in the build's availability report. Nothing is
   imputed, forward-filled, or silently defaulted.

Proof tests: `tests/test_asof_joins.py`,
`tests/test_no_revised_macro_leakage.py`,
`tests/test_no_announcement_day_settlement.py`,
`tests/test_market_probability_sums.py`, `tests/test_macro_features.py`,
`tests/test_sep_and_risk_premium.py`, `tests/test_communication_and_regime.py`,
`tests/test_pca_fit_within_fold.py`.

---

## 1. Market family (§10.1) — `src/features/market_features.py`

**Source:** contract-level ZQ settlements → FedWatch-style replication
(`src/market/fedwatch_replication.py`). **Availability:** a settlement dated
*d* is available from 15:00 ET on *d*; each feature at forecast timestamp *t*
uses the latest settlement with `settle date < announcement date` and
availability `≤ t`. **Guard:** every price reaches the replication through
`pre_announcement_settlements` — there is no other read path.

| Feature | Definition |
|---|---|
| `market_prob_*` (9 columns, `down_100`…`hold`…`up_100`) | Replicated market-implied probability of each 25 bp move bucket around the current target midpoint |
| `market_expected_mid` | Probability-weighted post-meeting target midpoint, % |
| `market_expected_delta_bp` | `100 × (market_expected_mid − current_mid)` |
| `market_entropy` | Shannon entropy of the probability vector, nats |
| `market_max_prob` | Largest single-outcome probability (certainty proxy; drives the §15 uncertainty buckets) |
| `prob_25bp_or_larger_move` | Total probability on buckets with \|move\| ≥ 25 bp |
| `prob_50bp_or_larger_move` | Total probability on buckets with \|move\| ≥ 50 bp |
| `prob_mass_shift_1w` | Total-variation distance between the distribution at *t* and the same meeting's distribution 5–10 business days earlier (NaN if none exists — reported, not filled) |
| `prob_mass_shift_1m` | Same, against a snapshot 21–35 business days earlier |
| `next_meeting_expected_delta` | Expected move at the *following* meeting, from the multi-meeting convolution tree |

Both distributions in a shift feature are historical snapshots taken at or
before *t*, so the comparison itself introduces no look-ahead.

## 2. Macro vintage family (§10.2) — `src/features/macro_features.py`

**Source:** `data/interim/alfred_vintage_panel.parquet` (ALFRED).
**Availability:** vintage dated *d* → usable from midnight ET of the next
business day after *d*. **Guard:** `vintage_asof` snapshot per feature; every
transform operates on one usable vintage snapshot only.

| Feature | Definition | ALFRED series |
|---|---|---|
| `core_cpi_yoy` | Year-over-year % change, latest observation in the usable vintage | `CPILFESL` |
| `core_pce_yoy` | Year-over-year % change | `PCEPILFE` |
| `core_cpi_3m_annualized` | `((x_t/x_{t−3m})^4 − 1) × 100` | `CPILFESL` |
| `core_pce_3m_annualized` | Same transform | `PCEPILFE` |
| `core_pce_minus_target` | `core_pce_yoy − 2.0` (distance from the objective) | derived |
| `unemployment_rate` | Latest level, % | `UNRATE` |
| `unemployment_gap` | `unemployment_rate − NROU`, both as-of *t* (NROU is itself revised — CBO vintages via ALFRED) | `UNRATE`, `NROU` |
| `payroll_growth_3m` | Mean of the last three month-over-month changes, thousands | `PAYEMS` |
| `initial_claims_4wk` | 4-week average of weekly claims (ALFRED vintages begin 2009-05 — earlier meetings are NaN, reported) | `ICSA` |
| `indpro_yoy` | Year-over-year % change | `INDPRO` |
| `retail_sales_yoy` | Year-over-year % change | `RSAFS` |
| `nfci` | Latest level (vintages begin 2011-05 — earlier NaN, reported) | `NFCI` |
| `yield_curve_2s10s` | Latest 10y−2y spread (daily market data, append-only: no revisions to guard) | `T10Y2Y` |
| `credit_spread_baa10y` | Latest Baa−10y spread (append-only) | `BAA10YM` |
| `gdpnow_latest` | Latest GDPNow estimate published strictly at or before *t* | manual `gdpnow.csv` |

## 3. Macro residual family (§7.4) — `src/features/macro_features.py`

**Definition pattern:** `actual first release − last nowcast published
before that release`. **Naming is deliberate:** these are *nowcast
residuals*, never "consensus surprises" — the nowcasts are model/median
proxies, not the survey consensus a trading desk would use (§7.4; enforced
by a naming test). **Availability:** each residual event becomes usable at
the *first release's* usable timestamp (the residual cannot exist before the
actual prints). **Guard:** the nowcast leg must be dated strictly before the
release; the release leg is the ALFRED first vintage; the event feed then
passes through the standard as-of join.

| Feature | Release leg (ALFRED first vintage) | Nowcast leg (manual drop) |
|---|---|---|
| `core_cpi_nowcast_residual` | Core CPI m/m first print | Cleveland Fed inflation nowcast |
| `pce_nowcast_residual` | Core PCE m/m first print | Cleveland Fed inflation nowcast |
| `gdpnow_residual` | Real GDP advance estimate (annualized) | Last pre-release GDPNow |
| `spf_unemployment_residual` | Unemployment rate first print | Last pre-release SPF median for the quarter |

## 4. SEP family (§10.3) — `src/features/sep_features.py`

**Source:** manual `data/raw/sep/sep_projections.csv`. **Availability:** an
SEP released with the 14:00 ET statement on date *d* is usable from its
`release_timestamp_et` when present, else midnight ET next business day.
**Guard:** `usable_sep_releases` returns only SEPs released **strictly before
*t*** — a meeting's own SEP can never inform its own forecast. The market
leg of the gap feature reads year-end pricing through the settlement
chokepoint.

| Feature | Definition |
|---|---|
| `sep_current_year_median` | Latest usable median dot for the current year, % |
| `sep_next_year_median` | Median dot for next year, % |
| `sep_longer_run_median` | Longer-run median dot, % |
| `sep_dispersion_iqr` | `p75 − p25` of the current-year dots (disagreement inside the Committee) |
| `sep_market_gap_current_year` | `sep_current_year_median − year-end market-implied rate` — the key dots-vs-futures signal |
| `sep_shift_since_prior` | Current-year median minus the previous SEP's median for the same year |
| `sep_meeting_flag` | Whether the *upcoming* meeting releases an SEP — published calendar knowledge, known ex ante |

## 5. Communication family (§10.4) — `src/features/communication_features.py`

**Source:** manual `data/interim/fed_documents.parquet`. **Availability:**
statements from their release timestamp; minutes only from
`minutes_release_date` (~3 weeks after their meeting); speeches from their
release timestamp. **Guard:** `usable_documents` applies a dual test — the
§6 timestamp rule **and** `release_date` strictly before the upcoming
announcement — so no current-meeting document (statement, diff, presser) can
ever appear; that is a §23 named leak. Blackout starts the second Saturday
before the meeting (`blackout_start_et`).

| Feature | Version | Definition |
|---|---|---|
| `days_since_last_speech` | v1 (metadata only) | Days from the last usable speech to *t* |
| `blackout_started_flag` | v1 | Whether *t* falls after blackout start |
| `prior_statement_hawkish_score` | v2 (lexicon) | `(H − D)/(H + D)` term counts on the *previous* meeting's statement |
| `prior_statement_change_score` | v2 | Change in that score vs the statement before it |
| `prior_minutes_hawkish_score` | v2 | Lexicon score of the latest *released* minutes |
| `speech_hawkish_score_mean` | v2 | Mean lexicon score over usable inter-meeting speeches |
| `chair_speech_hawkish_score` | v2 | Same, Chair speeches only (`is_chair`) |
| `voter_weighted_speech_score` | v2 | Same, weighted toward current voters (`is_voter`) |

The lexicon is a small, inspectable hawkish/dovish term list — extended by
editing the list, never by fitting on outcomes. The optional v3 layer
(frozen sentence embeddings + 3–5 PCA components) fits PCA **inside the
training fold only** (`FrozenEmbeddingPCA`; proven by
`tests/test_pca_fit_within_fold.py`); the embedding model is never
fine-tuned (§23).

## 6. Regime family (§10.5) — `src/features/regime_features.py`

**Source:** the event table, the policy series as-of *t*, and (for one flag)
the market block. No election-cycle features — a §23 named overfitting risk.

| Feature | Definition | Availability / guard |
|---|---|---|
| `days_since_last_meeting` | Calendar days since the previous scheduled announcement | Published calendar — ex ante |
| `sep_meeting_flag` | Upcoming meeting releases an SEP | Published calendar — ex ante |
| `easing_cycle_flag` | Last **non-zero** decision strictly before *t* was a cut | Uses only completed meetings; by construction stale at turning points — a documented stress case, not a bug |
| `tightening_cycle_flag` | Last non-zero prior decision was a hike | Same |
| `zlb_flag` | Target midpoint in force at *t* ≤ 0.25% | Policy series as-of *t* |
| `qt_qe_regime` | +1 during balance-sheet expansion, −1 during runoff, 0 otherwise | Hard-coded public episode dates announced before or at their start; the QT2 end date carries a VERIFY note in the source |
| `market_uncertain_flag` | `market_max_prob < 0.90` (§15 threshold) | Inherits the market family's settlement guard |
