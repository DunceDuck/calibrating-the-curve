# Calibrating the Curve

> **A point-in-time, market-aware probabilistic model for scheduled FOMC
> target-rate outcomes, benchmarked against CME FedWatch-style Fed funds
> futures probabilities, using ALFRED macro vintages, calibrated
> market-implied probabilities, SEP-vs-market residuals, and pre-meeting Fed
> communication signals under walk-forward evaluation.**

**Where this stands:** the framework is built and tested (196 offline tests,
six executed notebooks, every leakage surface behind a chokepoint with a
proof test), and the market benchmark is now **real**: contract-level ZQ
settlements are on disk (2010–2026) and the FedWatch-style replication is
**validated** against CME FedWatch — a live same-day read of the July 2026
meeting matches within 1.9 pp (89.8% hold vs 87.9%; the residual is a one-day
settlement lag in the expected direction), backed by dated April/June
references within 3.2 pp; all §20 criteria pass (notebook 03). And the real model-vs-market results are in (T−1d horizon, 63
pooled out-of-sample meetings 2018–2025, notebook 05): **the raw market is
beatable — by calibration** (−0.078 nats, paired and block CIs both excluding
zero), and **no feature family beats the calibrated market** — the honest §22
null, now COMPREHENSIVE. Every §16 family has been tested on real data —
macro vintages, macro residuals (GDPNow + SPF), SEP dots-vs-market gap,
communication (statement lexicon) — and each lands within noise of the
calibrated market (full model +0.006 nats, CI straddling zero). The null
holds across all four horizons (the calibration edge itself is T−1d-specific)
and through the §17 event study on real prices (4 trades, +1.1 bps/trade at
conservative costs, negative under stress). The one genuinely gated input is
the Cleveland CPI/PCE nowcast history — not recoverable at useful density
(see limitations).

---

## 1. Problem

FOMC decisions are discrete, scheduled, high-impact events, and the market
already prices them: Fed funds futures imply a probability distribution over
each meeting's outcome. The honest task is not "predict the Fed" but
**produce a better-calibrated distribution over post-meeting target-range
midpoints than the market's own** — and measure that claim properly.

## 2. Challenge: the benchmark is hard to beat *and* hard to build

30-Day Fed Fund futures (ZQ) settle to the **monthly average EFFR**, not to
the decision. Recovering per-meeting probabilities takes calendar-weighted
inversion, an EFFR-target wedge (estimated here from real data: ≈ −2 bp in
the ample-reserves era), a mean-preserving 25 bp bracket, and a convolution
tree across meetings — all replicated in `src/market/fedwatch_replication.py`
and documented in
[docs/fedwatch_replication_methodology.md](docs/fedwatch_replication_methodology.md).
On real settlements the replication matches CME FedWatch: a **live same-day
read** of the July 2026 meeting lands within 1.9 pp (notebook 03; residual
attributable to a one-day settlement lag), corroborated by dated April/June
references within 3.2 pp — the §20 gate is **passed**. Independently, expired
contracts' final settles agree with realized monthly-average EFFR to a median
0.13 bp across 193 contracts.

## 3. Data discipline

Every feature must have been knowable at the forecast timestamp (16:00 ET at
T−30d/T−14d/T−7d/T−1d before each announcement):

- **Announcement-day ZQ settlements are post-event** (settled 14:59–15:00 ET
  vs the 14:00 ET statement) and are excluded by a single settlement-access
  chokepoint.
- **Macro is read from ALFRED vintages as-of the forecast**, never from
  today's revised series; the join refuses to fall back and writes audit
  columns. The real vintage panel on disk: 560,876 rows, 17 series.
- **Date-only releases wait until the next business day** (midnight ET).

The primary sample is real and complete: **143 scheduled meetings,
2008–2025** (147 decisions incl. 4 emergencies, which are excluded and
case-studied in an appendix).

## 4. Benchmark: three layers, not one

Raw replicated market probabilities → **calibrated** market-only
(temperature scaling fit within folds — is the market miscalibrated rather
than wrong?) → **risk-premium-adjusted** market (futures embed term premium;
a small ridge adjustment carried as robustness). A model matters only where
it beats all three.

## 5. Models: start at the market, learn small adjustments

The main model is `logit(p_model) = α + β·logit(p_market) + γ·X`, penalized
toward (α=0, β=1, γ=0) — the market itself — so every departure is
attributable to features. Ordinal logit, Bayesian shrinkage, and a
hard-capped GBM challenger (depth ≤ 3, ≤ 15 features; enforced by code)
complete the stack. Features stay small and honestly named
(`*_nowcast_residual`, never "consensus surprise"); no transformer
fine-tuning anywhere.

## 6. Evaluation

Expanding walk-forward folds (8 folds, test years 2018–2025, frozen in
config and pinned by tests); **paired per-meeting Δlog-loss vs the market**
in nats and bits with paired and block-by-year bootstrap CIs; Brier, RPS,
ECE; **uncertainty buckets** (easy holds flatter everyone — the report leads
with market-uncertain meetings); one-question-per-step **ablations**; §18
**case studies** including the mandatory market-was-right honesty case and
a real March 2020 emergency appendix.

> Standing rule (project spec §17): any P&L shown here is a **fixed
> unit-notional event study** — a translation of probability disagreement
> into trades, not proof of scalable alpha. Three claims are kept separate
> and never conflated: (1) probabilistic forecast quality (§14 tables),
> (2) tradable event P&L under explicit 0 / conservative / stressed cost
> assumptions, (3) risk-premium interpretation (edge must survive the §9
> risk-premium-adjusted benchmark). No Kelly sizing anywhere.

## 7. Conclusion (current, honest)

At T−1d the answer is in, and it is the pre-registered null with one real
finding inside it: **temperature calibration significantly improves on the
raw market** (the market is systematically under-sharp the day before a
decision), and **nothing tested adds information beyond the calibrated
market** — macro vintages, macro residuals (GDPNow + SPF surprises), SEP
dots-vs-market gap, communication language, regime flags, the risk-premium
adjustment, and the capped GBM all score zero-or-worse with honest CIs, at
every horizon (T−30d/14d/7d sweep: no feature step beats calibration
anywhere, and the calibration edge itself exists only at T−1d). The §17
event study translates the disagreement into 4 real trades over eight test
years: +1.1 bps/trade at conservative costs — economically nothing,
consistent with the forecast-quality null. Full narrative:
[reports/final_report.md](reports/final_report.md).

---

## Rigor artifacts (start here if you review one thing)

| Artifact | What it proves |
|---|---|
| [docs/no_announcement_day_settlement_leakage.md](docs/no_announcement_day_settlement_leakage.md) + `tests/test_no_announcement_day_settlement.py` | The one-hour window that silently poisons FOMC backtests, and the chokepoint that closes it |
| `tests/test_asof_joins.py` + `tests/test_no_revised_macro_leakage.py` | As-of vintage joins: revised ≠ point-in-time, demonstrated on real payrolls vintages (notebook 04) |
| [docs/fedwatch_replication_methodology.md](docs/fedwatch_replication_methodology.md) + notebook 03 | The full ZQ → probability mathematics, its edge cases, and the §26 CME validation gate scored mechanically against dated references |
| [docs/feature_contract.md](docs/feature_contract.md) | Every feature's availability timestamp and leakage guard, one table per family |
| `tests/test_calibration_within_fold.py`, `tests/test_pca_fit_within_fold.py`, `tests/test_walk_forward_splits.py` | Nothing — calibrators, PCA, hyper-parameters — is fit outside its fold |
| `tests/test_pnl_event_study.py` | Threshold chosen on validation only; refuses to trade when nothing profits; no Kelly (source-scanned) |

## Repository map

```
configs/            data_sources, feature_sets, model_grid, evaluation (folds frozen here)
data/               raw/ interim/ processed/ (gitignored beyond small artifacts; schemas in docs/)
docs/               data_dictionary, feature_contract, limitations, replication methodology, leakage note
notebooks/          01 event table · 02 ZQ mapping · 03 replication+gate · 04 vintages · 05 walk-forward · 06 case studies
reports/            final_report.md · tables/ · figures/ · case_studies/
scripts/            data_feasibility_check.py
src/
  data/             fetchers + event-table builder (fail loudly, never fabricate)
  market/           ZQ contract mapping · FedWatch replication · EFFR wedge · risk-premium benchmark
  features/         as-of join + the six feature families (market, macro, residuals, SEP, communication, regime)
  models/           baselines · calibrators · market-logit adjustment · ordinal · shrinkage · capped GBM · ensemble
  evaluation/       walk-forward · scoring · buckets · bootstrap · ablation · P&L event study
tests/              196 offline tests (synthetic fixtures; no network, no keys)
```

## Reproduction

**Environment** (Python ≥ 3.11):

```bash
make install          # pip install -e ".[dev]"
make test             # 196 tests, fully offline
make lint
```

**Credentials** — create `.env` in the repo root (gitignored; never commit
keys):

```
FRED_API_KEY=...        # free: fred.stlouisfed.org/docs/api/api_key.html
DATABENTO_API_KEY=...   # optional, for ZQ settlements (paid)
```

**Data builds** (run manually — never in tests or CI; every fetcher fails
loudly rather than fabricating):

```bash
python -m src.data.build_fomc_event_table   # real: 147 decisions (needs FRED key)
python -m src.data.fetch_alfred             # real: ALFRED vintage panel (needs FRED key)
python -m src.data.fetch_zq_settlements     # done here via Databento (resumable slices); 2008–2010 still needs CME DataMine
python -m src.data.fetch_fedwatch           # stub: official FedWatch history is a paid CME subscription
```

Manual drops (schemas in [docs/data_dictionary.md](docs/data_dictionary.md)):
Cleveland/GDPNow/SPF nowcasts → `data/raw/nowcasts/`, SEP medians →
`data/raw/sep/sep_projections.csv`, communication corpus →
`data/interim/fed_documents.parquet`. Licensed market data (CME/Databento)
may not be redistributed and is never committed.

**Post-gate order:** fetch settlements → notebook 03 (validate replication
against CME references; stop on discrepancies) → build
`market_probabilities` / `market_features` → re-run notebooks 05–06 on the
real frame.

## Success criteria (project spec §24)

- [x] **Clean scheduled-FOMC event table with target-range labels** — 143
  scheduled meetings, invariants tested.
- [x] **FedWatch-style probabilities replicated and validated** — 511 real
  meeting-horizon vectors (2010–2026); validated against a live same-day CME
  FedWatch read (July 2026, within 1.9 pp; notebook 03) plus three dated
  April/June references (max gap 3.2 pp).
- [x] **Point-in-time macro vintages with documented no-leakage tests** —
  real ALFRED panel; as-of ≠ revised proven on real vintages.
- [x] **Raw vs calibrated vs risk-premium-adjusted benchmarks compared** —
  real T−1d core table: calibrated beats raw (−0.078 nats, CIs exclude
  zero); the risk-premium adjustment underperforms calibration.
- [x] **Macro / SEP / communication incremental value tested out-of-sample**
  — all four families tested on real data (macro vintages, GDPNow+SPF
  residuals, SEP dots-vs-market gap, statement-lexicon communication); none
  beats the calibrated market at any horizon. Not yet tested: Cleveland
  CPI/PCE residuals (history not recoverable) and speech/minutes layers.
- [x] **Paired log-loss, Brier, calibration, buckets, walk-forward** — real
  T−1d run complete: tables in `reports/tables/`, bucket metrics and
  reliability plots included.
- [x] **Event-study P&L without overclaiming** — run on real prices:
  θ = 5 bp from validation years, 4 trades / 63 test meetings, +1.1 bps/trade
  at conservative costs, negative under stress — reported with the §17
  three-claim caveat, no Kelly.
- [x] **Case studies documented, including failures** — six real §18 cases
  (e.g. the 2019-09-18 honesty case: model +3.96 nats worse than the market)
  plus the real March 2020 emergency appendix.

Remaining are enrichments, not gaps in the core result: the Cleveland
CPI/PCE nowcast history (not recoverable at useful density — the Wayback
reconstructor is built and documents the finding), the optional
speech/minutes corpus layers, the 2008–2010 settlement backfill (CME
DataMine), and a same-day live-FedWatch spot check.

## Documentation

[Data dictionary](docs/data_dictionary.md) ·
[Feature contract](docs/feature_contract.md) ·
[Limitations](docs/limitations.md) ·
[Replication methodology](docs/fedwatch_replication_methodology.md) ·
[Leakage note](docs/no_announcement_day_settlement_leakage.md) ·
[Final report](reports/final_report.md)
