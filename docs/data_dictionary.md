# Data dictionary

Column-level documentation for every dataset the pipeline reads or writes
(PROJECT_PLAN.md §7). Each artifact is marked **PRESENT** (built, on disk) or
**GATED** (schema and loader implemented; the data itself awaits an access
decision or a manual download — the loaders fail loudly with instructions,
they never fabricate).

Rate levels are **percent per annum**; deltas are **basis points**; all
timestamps are **America/New_York (ET)** unless stated otherwise.

---

## `data/processed/fomc_event_table.parquet` — PRESENT (plan §7.1)

One row per completed FOMC decision, 2008–2026: **151 rows = 147 scheduled
meetings + 4 emergency decisions** (2008-01-22, 2008-10-08, 2020-03-03,
2020-03-15; appendix only). The **primary sample is the 143 scheduled
meetings 2008–2025** (§4); the 4 completed 2026 meetings were added only to
price the replication for the live CME validation and never enter the
evaluation folds. Built by
`src/data/build_fomc_event_table.py` from the Federal Reserve calendar pages,
statements, and the DFEDTAR/DFEDTARU/DFEDTARL policy series.

| Column | Type | Description |
|---|---|---|
| `meeting_id` | string | Stable unique id — ISO announcement date, e.g. `2025-06-18` |
| `meeting_start_date` | date | First day of the meeting |
| `meeting_end_date` | date | Decision day (equals the announcement day for scheduled meetings) |
| `announcement_timestamp_et` | timestamp, America/New_York | Statement release time — sourced per meeting; the horizon logic keys off it (plan §6). Three historical regimes: ~14:15 ET before Apr 2011 (and at non-press-conference meetings through 2012); 12:30 ET at press-conference meetings Apr 2011 – Dec 2012; 14:00 ET since Mar 2013 |
| `scheduled_flag` | bool | Regularly scheduled meeting — defines the primary sample (plan §4) |
| `emergency_flag` | bool | Unscheduled/emergency decision — excluded from the primary sample, appendix only |
| `sep_flag` | bool | Meeting released a Summary of Economic Projections |
| `press_conference_flag` | bool | Chair press conference (quarterly Apr 2011 – Dec 2018, every meeting since Jan 2019) — historical context feature |
| `pre_target_lower` | float, % | Target-range lower bound in force before the meeting |
| `pre_target_upper` | float, % | Target-range upper bound in force before the meeting |
| `pre_target_mid` | float, % | `(pre_target_lower + pre_target_upper) / 2` |
| `post_target_lower` | float, % | Lower bound after the decision |
| `post_target_upper` | float, % | Upper bound after the decision |
| `post_target_mid` | float, % | `(post_target_lower + post_target_upper) / 2` — **the label** (plan §3) |
| `delta_mid_bp` | float, bp | `100 × (post_target_mid − pre_target_mid)` — transformed label. Float, not int: the Dec 2008 move to the 0–0.25% range gives a −87.5 bp midpoint change |
| `statement_url` | string | Federal Reserve press-release URL for the statement |
| `minutes_release_date` | date | ~3 weeks after the meeting; minutes become usable as features only from this date (plan §7.5) |
| `projection_materials_url` | string or null | SEP materials URL; null when `sep_flag` is false |
| `implementation_note_url` | string or null | Implementation note URL (issued since Dec 2015); null before |

### Conventions and invariants (enforced by `tests/test_fomc_labels.py`)

- `post_target_mid = (post_target_lower + post_target_upper) / 2` exactly.
- `pre_target_mid` of meeting *i* equals `post_target_mid` of meeting *i−1*
  unless an intermeeting move occurred (which appears as its own
  `emergency_flag` row).
- Decisions before 2008-12-16 set a **single target rate**, not a range:
  store `lower = upper = target`, so the midpoint equals the target. This
  covers the seven scheduled 2008 meetings before December and the 2008
  intermeeting rows; for the December 15–16 meeting itself the
  `pre_target_*` fields are the single 1.00% target while its
  `post_target_*` fields are the first genuine range (0–0.25%, mid 0.125%
  — the −87.5 bp example above).
- The label space is the set of historically realized midpoints — never a
  fixed five-class move (plan §3).
- Probability vectors defined over outcomes for a meeting must sum to 1
  (`tests/test_market_probability_sums.py`).

### Upstream caches — PRESENT

- `data/raw/fomc/` — Federal Reserve calendar pages (`fomccalendars.htm`,
  `fomchistorical{YYYY}.htm`) and 151 cached statement pages under
  `statements/`. Public documents; cached so the build is reproducible offline.
- `data/raw/fred_alfred/{DFEDTAR,DFEDTARU,DFEDTARL,EFFR}.json` — raw policy
  target and EFFR series pulls used for labels and the EFFR-target wedge.
- `data/interim/fomc_meetings.json` — parsed meeting calendar (intermediate).

---

## `data/raw/zq_settlements/ZQ_YYYY-MM.csv` — PRESENT (plan §7.2, §26)

Daily settlement prices for one 30-Day Fed Funds (ZQ) futures **contract
month** per file — never a stitched continuous front-month series (a §23
disallowed shortcut). Written by `src/data/fetch_zq_settlements.py` (Databento
GLBX.MDP3 statistics schema, settlement stat type); read by
`load_zq_settlements()`.

| Column | Type | Description |
|---|---|---|
| `date` | date | Trading date the settlement applies to (from the statistics `ts_ref` session reference — dissemination timestamps include evening/Sunday re-broadcasts and are NOT used for dating) |
| `settle` | float | Daily settlement price; implied monthly-average rate = `100 − settle` (IMM convention) |

Status: **on disk** — 253 contract files, ~179k settlements, trading dates
2010-06-04 through the present, contract listings out to 2031. Conversion
excludes (loudly, with counts logged) calendar-spread instruments and
placeholder zero-price settlements on deep-deferred months; validated
against realized EFFR: each expired contract's final settle vs its month's
realized average EFFR agrees to a median 0.13 bp across 193 contracts.
Coverage limit: the Databento GLBX dataset begins 2010-06-06, so 2008–2010
needs CME DataMine or an equivalent source — meetings there are skipped and
logged, never guessed. The fetch runs in resumable yearly slices cached
under `.chunk_cache/`. Licensed vendor data: **never commit** (the
directory is gitignored).

---

## `data/interim/alfred_vintage_panel.parquet` — PRESENT (plan §7.3)

Point-in-time macro vintages from ALFRED: 560,876 rows, 17 series. Built by
`src/data/fetch_alfred.py` via `AlfredClient` (real `vintage_dates`; requires
`FRED_API_KEY` in `.env`; fails loudly without it).

| Column | Type | Description |
|---|---|---|
| `series_id` | string | FRED/ALFRED mnemonic (e.g. `CPILFESL`, `UNRATE`, `NROU`) |
| `vintage_date` | date | The ALFRED vintage — the date this snapshot of history became available |
| `obs_date` | date | Observation period the value describes |
| `value` | float | Value of `obs_date` as reported in the `vintage_date` snapshot |
| `source` | string | `alfred_vintage` for true multi-vintage pulls; `append_only` for daily market series treated as unrevised (`T10Y2Y`, `BAA10YM`, `T5YIE`, `T10YIE`) |

Availability rule: a vintage dated *d* is usable from **midnight ET of the
next business day after d** (`release_usable_timestamp_et`), the conservative
§6 rule for date-only stamps. The as-of join (`src/features/asof_join.py`)
refuses to fall back to revised data — see `tests/test_asof_joins.py` and
`tests/test_no_revised_macro_leakage.py`.

---

## `data/interim/macro_features.parquet` — PRESENT (plan §10.2)

The macro feature block: 588 rows = 147 scheduled meetings × 4 horizons
(T-30d, T-14d, T-7d, T-1d). Built by `src/features/macro_features.py`
strictly through the as-of join. Columns: `meeting_id`, `horizon`,
`forecast_timestamp_et`, then the 15 vintage/derived features and 4 residual
features defined in [feature_contract.md](feature_contract.md). Residual
columns are NaN until the manual nowcast files below are dropped —
reported in the build's availability report, never imputed.

---

## `data/processed/market_probabilities.parquet` — PRESENT (plan §7.2, §8)

Market-implied target-rate distributions: one row per (scheduled meeting,
horizon, outcome midpoint) — 511 meeting-horizon vectors, meetings
2010-06-23 through 2026-06-17 (earlier meetings lack settlement coverage and
are skipped with logged reasons). Built by
`src/market/fedwatch_replication.build_market_probability_table`;
probability vectors are validated to sum to 1. The §26 replication gate is
**passed**: notebook 03 scores the §20 criteria against a live same-day CME
FedWatch read (July 2026, within 1.9 pp — the residual is a one-day
settlement lag) plus three dated April/June references (max gap 3.2 pp), all
main outcomes and directions matching.

| Column | Type | Description |
|---|---|---|
| `meeting_id` | string | FOMC meeting id |
| `horizon` | string | `T-30d` / `T-14d` / `T-7d` / `T-1d` |
| `forecast_timestamp_et` | timestamp | 16:00 ET on the horizon's forecast date (§6) |
| `outcome_mid` | float, % | Candidate post-meeting target midpoint (25 bp grid around the current mid) |
| `probability` | float | Market-implied probability of that midpoint |
| `current_mid` | float, % | Target midpoint in force at the forecast timestamp |
| `expected_post_mid` | float, % | Market-implied mean post-meeting midpoint |
| `expected_delta_bp` | float, bp | `100 × (expected_post_mid − current_mid)` |
| `omega` | float, pp | EFFR-target wedge applied (§8.3) |
| `wedge_version` | string | `constant` / `regime` / `zero` |
| `start_rate_estimator` | string | How the pre-meeting rate was estimated (e.g. `prior_month_contract`) |
| `post_rate_estimator` | string | How the post-meeting rate was estimated (e.g. `meeting_month_inversion`) |
| `next_meeting_expected_delta_bp` | float, bp | Expected move at the *next* meeting from the convolution tree |

## `data/interim/market_features.parquet` — PRESENT (plan §10.1)

The §10.1 feature block derived from the table above by
`src/features/market_features.build_market_features`: one row per (meeting,
horizon) with `market_prob_*` (9 columns over the −100…+100 bp move grid),
`market_expected_mid`, `market_expected_delta_bp`, `market_entropy`,
`market_max_prob`, `prob_25bp_or_larger_move`, `prob_50bp_or_larger_move`,
`prob_mass_shift_1w`, `prob_mass_shift_1m`, `next_meeting_expected_delta`.
Definitions and guards: [feature_contract.md](feature_contract.md).

---

## Manual-input contracts (loaders fail loudly with these schemas)

### `data/raw/nowcasts/cleveland_inflation_nowcasts.csv` — GATED (plan §7.4)

Cleveland Fed inflation nowcasts (download from clevelandfed.org and
normalize). Read by `load_cleveland_nowcasts()`.

| Column | Description |
|---|---|
| `series` | `core_cpi` or `core_pce` |
| `target_month` | Month being nowcast (YYYY-MM-01) |
| `nowcast_date` | Date the nowcast was published — the as-of key |
| `mom_percent` | Nowcast month-over-month percent change |

### `data/raw/nowcasts/gdpnow.csv` — GATED (plan §7.4)

Atlanta Fed GDPNow estimate history. Read by `load_gdpnow()`.

| Column | Description |
|---|---|
| `forecast_date` | Date the estimate was published — the as-of key |
| `target_quarter` | Quarter being nowcast (YYYY-MM-01 of its first month) |
| `growth_annualized` | Annualized real GDP growth estimate, % |

### `data/raw/nowcasts/spf_median.csv` — GATED (plan §7.4)

Philadelphia Fed Survey of Professional Forecasters medians. Read by
`load_spf()`.

| Column | Description |
|---|---|
| `variable` | e.g. `unemployment_rate` |
| `release_date` | SPF publication date — the as-of key |
| `target_quarter` | Quarter forecast (YYYY-MM-01) |
| `median` | Median forecast value |

### `data/raw/sep/sep_projections.csv` — GATED (plan §7.5, §10.3)

Summary of Economic Projections medians for the federal funds rate, one row
per (release, target year). Read by `load_sep_projections()`.

| Column | Description |
|---|---|
| `release_date` | SEP release date (the meeting's announcement date) |
| `target_year` | `current`, `next`, or `longer_run` (or a literal year) |
| `median_rate` | Median dot, % |
| `p25_rate`, `p75_rate` | Interquartile bounds of the dots, % |
| `release_timestamp_et` | Optional exact timestamp; honored when present (post-2011 SEPs are released with the 14:00 ET statement) |

### Nowcast / SEP inputs — PRESENT (real) except Cleveland

- **GDPNow** `gdpnow.csv` (2,076 forecasts, 2011–2026) and **SPF** unemployment
  `spf_median.csv` (1,381 rows, 1968–2026) are normalized from the manually
  downloaded workbooks by `fetch_gdpnow()` / `fetch_spf()` — they power the
  real `gdpnow_residual` and `spf_unemployment_residual` features.
- **SEP** `sep_projections.csv` comes from FRED's vintaged FEDTARMD /
  FEDTARMDLR medians (`python -m src.data.fetch_alfred --sep`); medians from
  2015, dot-level quartiles unavailable (`sep_dispersion_iqr` empty, reported).
- **Cleveland** `cleveland_inflation_nowcasts.csv` is reconstructed from the
  Wayback Machine (`src/data/fetch_cleveland_nowcasts.py`) but recovers only
  ~1 CPI / ~5 PCE trustworthy months — too sparse and late to model; excluded
  by the fold-aware coverage guard, kept in the artifact. See limitations.

### `data/interim/fed_documents.parquet` — PRESENT, statement layer (plan §7.5)

The communication corpus. The **statement layer is built** (151 statements
from the cached press-release pages, exact announcement timestamps:
`python -m src.data.fetch_fomc_docs --corpus-only`, fully offline); the
speech/minutes layers are still-manual additions appended to the same file.
Read by `load_fed_documents()`.

| Column | Description |
|---|---|
| `doc_type` | `statement` / `minutes` / `speech` / `testimony` |
| `release_date` | Publication date — date-only rows get the conservative next-business-day rule |
| `text` | Full document text |
| `is_chair` | Speaker is the Chair |
| `is_voter` | Speaker is a current FOMC voter |
| `release_timestamp_et` | Optional exact timestamp; honored when present |

---

## Model frame and evaluation artifacts — PRESENT (REAL)

The labeled walk-forward frame is assembled per horizon by
`src/features/model_frame.assemble_model_frame` (market + macro + regime
blocks joined on the event-table labels; absent data drops reported).
`python -m src.features.model_frame` writes all four horizons stacked to
`data/processed/feature_matrix.parquet`; the notebooks assemble in memory.

`reports/tables/{core_results,ablation,bucket_metrics}.{csv,md}`,
`reports/figures/{reliability,ablation_delta}.png`, and
`reports/case_studies/*.md` are **real T−1d results** (notebooks 05–06,
pooled out-of-sample test years 2018–2025). When real market data is absent
the notebooks fall back to the labeled synthetic machinery demo and suffix
every artifact `_SYNTHETIC`.
