# Calibrating the Curve — Final report

*A point-in-time, market-aware probabilistic model for scheduled FOMC
target-rate outcomes, benchmarked against replicated Fed funds futures
probabilities under walk-forward evaluation.*

**Status of the evidence, up front.** The framework — data discipline,
benchmark replication, model stack, evaluation harness, P&L event study, and
case-study machinery — is complete and tested (196 offline tests). The
market benchmark is now **real**: contract-level ZQ settlements are on disk
(2010–2026, 511 priced meeting-horizon vectors) and the replication gate
(PROJECT_PLAN.md §26) is **passed** — a live same-day CME FedWatch read of
the July 2026 meeting matches within 1.9 pp (notebook 03; residual is a
one-day settlement lag), corroborated by three dated April/June references
within 3.2 pp, and, independently, expired contracts' final settles match
realized monthly-average EFFR to a median 0.13 bp across 193 contracts. And the first real model-vs-market results
exist (section 7): at the T−1d horizon **calibration significantly improves
on the raw market, and no feature family beats the calibrated market** — the
pre-registered honest null, now COMPREHENSIVE. Every §16 family is tested on
real data — macro vintages, macro residuals (real GDPNow + SPF surprises),
the SEP dots-vs-market gap, and statement-lexicon communication — and each
lands within noise of calibration (full model +0.006 nats). The null is
horizon-robust (T−30d/14d/7d sweep) and survives the §17 event study on real
prices (4 trades, +1.1 bps/trade at conservative costs). The one family that
could not be tested is the Cleveland CPI/PCE nowcast residual (history not
recoverable — §-limitations). Every number here is real unless marked.

---

## 1. The problem

FOMC target-rate decisions are discrete, scheduled, high-impact events —
eight per year, each resolving to a small set of possible target ranges. The
right output for a forecaster is not a point estimate but a **probability
distribution over post-meeting target midpoints**, evaluated where
probabilities are evaluated: log loss, calibration, and proper scoring rules.
The label is the target-range midpoint (§3), so the label space is the grid
of realized moves (−100 … +100 bp in 25 bp steps) — never a fixed five-class
scheme that cannot represent 2022's +75s or December 2008's −87.5 bp midpoint
change.

## 2. The benchmark is the market, and it is hard to beat — and hard to build

Fed funds futures already price these meetings. Any honest model must be
measured *against* that price, which creates the project's first real task:
the benchmark itself has to be reconstructed correctly.

30-Day Fed Fund (ZQ) futures settle to the **monthly average** EFFR, not to
the decision. Extracting a per-meeting probability distribution requires the
calendar-weighting identity (§8.2): with the meeting on day *n* of an
*N*-day month, the contract rate is `R_m = (n·r_pre + (N−n)·E[r_post])/N`,
inverted for `E[r_post]`, an EFFR-target wedge ω to move between EFFR space
and target space, a mean-preserving two-point bracket on the 25 bp grid, and
a convolution tree to chain meetings. Edge cases are handled explicitly:
late-month meetings fall back to the next-month contract, the ZLB floors the
grid, and the prior-month contract must be meeting-free to identify the
starting rate. The wedge is estimated from real EFFR data: mean ≈ −2.2 bp in
the ample-reserves era, ≈ −0.7 bp at the ZLB (three versions — constant,
regime-aware, zero — are carried so downstream results can be shown
wedge-insensitive). The replication (`src/market/fedwatch_replication.py`,
methodology in `docs/fedwatch_replication_methodology.md`) passes its
synthetic acceptance checks and, on real settlements, the §26 gate:
notebook 03 scores it against a live same-day FedWatch read of the July 2026
meeting (within 1.9 pp; residual explained by a one-day settlement lag) plus
three dated April/June references (within 3.2 pp), every main outcome and
direction matching — the §26 gate is passed.

## 3. Data discipline

Every feature answers one question: *was this knowable at the forecast
timestamp?* Forecasts stand at 16:00 ET on T−30d/T−14d/T−7d/T−1d before each
scheduled announcement (§5–6). Three rules carry the weight:

1. **Announcement-day settlements are post-event.** ZQ settles 14:59–15:00
   ET; statements drop at 14:00 ET. Settlement access flows through a single
   chokepoint that excludes them
   (`docs/no_announcement_day_settlement_leakage.md`;
   `tests/test_no_announcement_day_settlement.py`).
2. **Macro is read as-of, from ALFRED vintages.** The real vintage panel on
   disk holds 560,876 rows across 17 series; the as-of join refuses to fall
   back to revised data and writes audit columns
   (`tests/test_no_revised_macro_leakage.py` shows as-of ≠ revised on real
   payrolls vintages).
3. **Date-only releases wait until the next business day** (midnight ET) —
   the conservative default when a source gives no intraday timestamp.

The event table is real and complete: 147 FOMC decisions 2008–2025, of which
143 scheduled meetings form the primary sample; the 4 intermeeting decisions
(2008 ×2, March 2020 ×2) are excluded and treated only in a case-study
appendix (§4). Full schemas: `docs/data_dictionary.md`; per-feature timing
and guards: `docs/feature_contract.md`.

## 4. Three benchmark layers, not one

Because "beat the market" is ambiguous, the comparison ladder is explicit
(§9): **(i) raw** replicated market probabilities; **(ii) calibrated
market-only** — a temperature scaling (with ridge-on-logits, isotonic, and
Dirichlet alternatives) fit strictly within training folds, testing whether
the market is systematically over/under-confident rather than wrong;
**(iii) risk-premium-adjusted market** — futures embed term premium
(the Piazzesi–Swanson critique), so a small ridge adjustment on ≤5 slow
predictors is carried as robustness. A model only matters where it beats all
three; beating raw but not calibrated means the "edge" was a calibration
artifact.

## 5. Models: start at the market, learn small adjustments

The main model (§11.2) is deliberately anchored:
`logit(p_model) = α + β·logit(p_market) + γ·X` — at β=1, α=γ=0 it *is* the
market (recovered exactly in tests), penalties shrink toward that point, and
optimization starts there, so the model cannot be worse than the benchmark
in-sample and any departure is attributable to features. Around it: ordinal
logistic and multinomial baselines, Bayesian shrinkage of move-bucket
frequencies, and a hard-capped LightGBM (depth ≤ 3, ≥ 20 obs/leaf, ≤ 100
trees, ≤ 15 features — caps enforced by code, not convention) kept
explicitly as a challenger, not the star. Features stay small (~50 across
six families; §10) with honest names — expectation-error proxies are
`*_nowcast_residual`, never "consensus surprise". No transformer
fine-tuning; the optional text layer is frozen embeddings + PCA fit inside
training folds.

## 6. Evaluation design

**Walk-forward** (§13): 8 expanding folds, train from 2008, validate one
year, test the next (2018 → 2025), frozen in `configs/evaluation.yaml` and
pinned by tests; models, hyper-parameters, and calibrators are fit strictly
inside each fold. **Metrics** (§14): per-meeting log loss; the headline is
**paired ΔLL vs the market** in nats and bits with paired and block-by-year
bootstrap CIs; Brier, ranked probability score, and ECE alongside.
**Uncertainty buckets** (§15): most meetings are foregone conclusions, so
metrics are reported within market-uncertain subsets (max prob < 0.90 /
< 0.75), cycle and regime buckets — the only place a rate model can honestly
earn its keep. **Ablations** (§16): one question per step — raw → calibrated
→ +macro vintages → +residuals → +SEP → +communication → full — never a
25-model leaderboard. **Case studies** (§18): six rendered templates
including the mandatory market-was-right honesty case and the March 2020
emergency appendix (real data).

## 7. Results — real data, T−1d horizon

Before any real market data was seen, the harness was validated end-to-end
on a synthetic sample with planted signal: it recovered the planted families
and punished noise families out-of-sample — the behavior that makes the
following real numbers credible either way.

The real run (notebook 05; 63 pooled out-of-sample meetings, test years
2018–2025; tables in `reports/tables/`):

| model (T−1d) | ΔLL vs calibrated market (nats) | paired 95% CI |
|---|---|---|
| raw market (LL 0.0821/meeting) | +0.0784 | [+0.0522, +0.1080] |
| **calibrated market** | 0 | — |
| + macro vintages | +0.0130 | [+0.0000, +0.0383] |
| + macro residuals (GDPNow + SPF) | +0.0008 | [−0.0011, +0.0032] |
| + SEP dots-vs-market gap | +0.0006 | [−0.0031, +0.0055] |
| + communication (statement lexicon) | +0.0025 | [−0.0034, +0.0113] |
| full model (+ regime) | +0.0055 | [−0.0039, +0.0212] |
| risk-premium-adjusted market | +0.0845 | [+0.0576, +0.1160] |
| constrained GBM (challenger) | +3.8186 | [+2.2554, +5.6936] |

Two findings, stated §22-plainly:

1. **The raw market is beatable — by calibration.** Temperature scaling
   improves on raw futures-implied probabilities by −0.078 nats/meeting with
   paired and block-by-year CIs both excluding zero: at T−1d the market's
   favorite outcome has been systematically *under*-priced (every pooled
   test-year favorite resolved), so sharpening wins. This is a real,
   significant calibration result — with the honest caveat that a sharpened
   distribution pays dearly at the first genuine T−1d surprise, which this
   OOS window (2018–2025) does not contain.
2. **Nothing tested beats the calibrated market — the pre-registered null,
   now comprehensive.** Every §16 family has been tested on real data and
   each lands within noise of the calibrated market: macro vintages
   (+0.013), macro residuals from real GDPNow + SPF surprises (+0.0008), the
   SEP dots-vs-market gap (+0.0006), statement-lexicon communication
   (+0.0025), and the full model (+0.0055) — every CI straddling or above
   zero. The risk-premium adjustment underperforms; the capped GBM fails
   exactly as §11.3 predicted (reported, as a challenger should be). The one
   family that could not be tested is the Cleveland CPI/PCE nowcast residual
   — its history is not recoverable at useful density (a documented data
   finding, not a modeling gap; see the limitations).

**The horizon sweep extends the null — and localizes the calibration
finding.** Re-running the ladder at T−30d, T−14d, and T−7d (same folds, same
discipline, `reports/tables/core_results_T-*.csv`): no feature step beats
the calibrated market at any horizon, and calibration's own edge over raw
**disappears** away from T−1d (CIs straddle zero; the point estimates at
T−14d/7d even favor raw — sharpening backfires at horizons where favorites
still lose). The market's T−1d overcaution is a real, narrow phenomenon;
everything else is efficient against this feature set.

The §18 case studies (notebook 06, `reports/case_studies/`) are re-selected
from these real results — including the honesty case the plan calls crucial:
on 2019-09-18 the model pulled probability hard against a −25 bp cut the
market correctly priced, costing +3.96 nats on that single meeting.

## 8. The P&L event study (secondary by construction) — real prices

Model-vs-market disagreement in expected move (bp) maps to fixed
unit-notional ZQ trades: short when the model is more hawkish, entry at the
forecast-timestamp settlement through the leakage chokepoint, exit at the
first post-announcement settlement. The threshold θ was selected on trades
built from each fold's *validation-year* predictions (2017–2024, disjoint
from every reported trade; validation optimism is disclosed and can only
loosen θ, never flatter the reported P&L). Result (θ = 5 bp; 63 test
meetings, 2018–2025; `reports/tables/pnl_event_study.csv`):

| cost scenario | trades | bps/trade | total bps | hit rate | max DD (bps) |
|---|---|---|---|---|---|
| zero | 4 | +2.06 | +8.25 | 1.00 | 0.0 |
| conservative (1.0 bp) | 4 | +1.06 | +4.25 | 1.00 | 0.0 |
| stressed (2.5 bp) | 4 | −0.44 | −1.75 | 0.25 | 3.5 |

Four trades in eight years, +4 bps total at conservative costs, sign
flipping under stress: **economically nothing**, fully consistent with the
forecast-quality null — exactly what §17 exists to check. No Kelly sizing —
enforced by test. Every output carries the §17 caveat: forecast quality,
tradable event P&L, and risk-premium interpretation are three separate
claims, and this simulation is not proof of scalable alpha.

## 9. Honest conclusion

What can be said today, and no more:

- **Built and real:** the labeled event table (143 scheduled meetings), the
  point-in-time macro stack on true ALFRED vintages, the wedge estimates,
  the replication mathematics, and an evaluation harness whose leakage
  surfaces each carry a chokepoint and a proof test.
- **Found (real, T−1d):** the market is miscalibrated in a direction a
  simple temperature scaling exploits (−0.078 nats, CIs exclude zero), and
  nothing tested adds information beyond that calibration — macro vintages,
  regime flags, risk-premium adjustment, and the capped GBM all score
  zero-or-worse. Real case studies, including the mandatory
  market-was-right failure case, document what that looks like per meeting.
- **Also found:** the null is comprehensive — every §16 family (macro
  vintages, real GDPNow+SPF residuals, SEP dots-vs-market gap, statement
  communication) lands within noise of calibration, at every horizon — while
  the calibration edge itself is T−1d-specific; and the §17 event study
  monetizes the disagreement into four trades worth +1.06 bps/trade at
  conservative costs, noise honestly labeled as such.
- **Not yet known:** whether the Cleveland CPI/PCE inflation-surprise family
  (history not recoverable at useful density) or richer communication layers
  (speeches, minutes) would change the verdict. Neither is a modeling gap —
  both are data-availability limits, documented as such.

The §22 posture was adopted before any real market data was seen: **a
modest improvement concentrated in uncertain meetings would be a good
outcome, and rigorous evidence that the market-only benchmark is hard to
beat would be an equally publishable one.** The T−1d result is the latter,
and this report says so in exactly those words: on the information tested,
the market-only benchmark — once calibrated — is hard to beat.

---

*Companion documents: `docs/data_dictionary.md`, `docs/feature_contract.md`,
`docs/limitations.md`, `docs/fedwatch_replication_methodology.md`,
`docs/no_announcement_day_settlement_leakage.md`. Tables and figures:
`reports/tables/`, `reports/figures/`, `reports/case_studies/` (all
currently `_SYNTHETIC`-suffixed except the March 2020 appendix).*
