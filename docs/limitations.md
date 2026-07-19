# Limitations

An honest list. Some limitations are the current state of the data, some are
permanent properties of the problem. None are hidden in footnotes elsewhere —
this file is the collection point (PROJECT_PLAN.md §4, §8, §9, §17, §23).

## 1. The real result so far is a null, and its scope is limited

Across all four horizons (63 pooled out-of-sample meetings each,
2018–2025): no feature family beats the calibrated market anywhere, and the
one positive finding — calibration significantly improving on the raw
market — exists **only at T−1d** (at T−30d/14d/7d the calibration CIs
straddle zero; sharpening backfires where favorites can still lose). Every
§16 family is now tested on real data — macro vintages, macro residuals
(GDPNow + SPF surprises), the SEP dots-vs-market gap, and statement-lexicon
communication — and each lands within noise of the calibrated market; the
§17 event study concurs (4 trades, +1.1 bps/trade at conservative costs,
negative under stress). Scope limits that remain: **a T−1d sample with no
surprises** (every pooled test-year favorite resolved — the calibration
edge is a bet that this continues); **Cleveland CPI/PCE nowcast residuals
untested** (the historical archive is not recoverable at useful density —
see below); **communication is statement-layer only** (no speeches or
minutes); and a market sample that begins 2010-06. (The replication gate is
passed — a live same-day FedWatch read within 1.9 pp, §5.)

## 2. Small sample, by nature

143 scheduled meetings (2008–2025), 8 per year; the walk-forward design
yields roughly 60–70 pooled out-of-sample meetings across 8 expanding folds.
Outcomes cluster by regime — seven straight years of ZLB holds, one violent
hiking year — so effective sample size is smaller still. Mitigations, not
cures: paired per-meeting deltas, block-by-year bootstrap CIs (which are
honest about clustering and therefore wide), uncertainty buckets that
concede the easy holds. Nothing rescues 143 observations from being 143
observations.

## 3. Futures prices embed a risk premium, not just a forecast

Market-implied probabilities are risk-neutral quantities. A model that
"beats" them may be harvesting term/risk premium rather than possessing
information — the documented failure mode of fed funds futures as forecasts
(the Piazzesi–Swanson critique motivates the design). That is why there are
**three** benchmarks (§9): raw market, calibrated market, and
risk-premium-adjusted market. The adjustment itself is a ridge regression on
few observations with ≤5 predictors — a robustness check, not a second
thesis, and it will be estimated imprecisely.

## 4. The EFFR-target wedge is an approximation

The replication needs the spread ω between EFFR and the target midpoint
(§8.3). Realized ω on the actual data: mean ≈ −2.2 bp (ample-reserves era),
≈ −0.7 bp (ZLB), with month-end spikes the constant and regime versions
smooth over. Three wedge versions (constant 60-day, regime-aware, zero) are
carried so results can be shown wedge-insensitive — but all are stylized;
none capture day-count or month-end effects inside a contract month.

## 5. The replication is a reconstruction, not the official product

FedWatch-style probabilities are rebuilt from daily settlements with the
standard assumptions: monthly-average EFFR arithmetic, a **binary two-point
bracket** around the expected move per meeting (mean-preserving, 25 bp
grid), a convolution tree across meetings, a minimum-post-days fallback to
the next-month contract, and a ZLB floor. Official FedWatch history (2015+)
is a paid product; validation is therefore against dated point-in-time
references — currently three third-party-quoted FedWatch readings for the
April and June 2026 meetings (max gap 3.2 pp; sources in notebook 03) —
which bounds how finely the replication can be audited. A live same-day
read of the July 2026 meeting matched within 1.9 pp (the residual traced to a
one-day settlement lag), which is the strongest check available short of
licensed intraday history — daily settlements can never reproduce intraday
FedWatch moves.

## 6. Data coverage is asymmetric across the sample

- ZQ history: the primary vendor dataset begins 2010-06; 2008–2010 needs a
  second source (CME DataMine) — the fetcher warns explicitly.
- ALFRED vintages: `ICSA` begins 2009-05, `NFCI` 2011-05 — early meetings
  carry NaNs, reported rather than filled.
- Announcement timestamps pre-2013 follow three historical regimes and are
  sourced per meeting; ~14:15 ET pre-2011 times are approximate.
- GDPNow (2011+) and SPF (2003+) nowcasts are on disk and power the macro
  residuals; the SEP dots come from FRED's vintaged FEDTARMD series (medians
  from 2015; dot-level quartiles unavailable, so `sep_dispersion_iqr` is
  empty and reported).
- **Cleveland CPI/PCE nowcast history is not recoverable.** The Fed page
  publishes only the current quarter; the Internet Archive (the free source)
  preserved mostly stale CDN artifacts, yielding just ~1 CPI and ~5 PCE
  trustworthy months — too late and too sparse to survive the walk-forward
  training windows, so those two residual columns are excluded from modeling
  (fold-aware coverage guard) though kept in the artifact. The Wayback
  reconstructor (`src/data/fetch_cleveland_nowcasts.py`) is built, documents
  the finding, and would accumulate real coverage if run forward over time.

## 7. "Nowcast residuals" are proxies, not consensus surprises

The §7.4 residual features subtract the *last pre-release nowcast*
(Cleveland Fed, GDPNow, SPF median) from the first print. A trading desk
would use licensed survey consensus (Bloomberg/Refinitiv). The honest names
(`*_nowcast_residual`, enforced by test) exist because these are correlated
with, but not equal to, the surprise the market actually traded on.

## 8. Communication features are deliberately crude

v1 is metadata; v2 is a small hand-inspectable hawkish/dovish lexicon —
transparent, and certainly lossy. The v3 embedding layer is optional, frozen,
and PCA-compressed inside training folds. Fine-tuning a language model on
~140 meetings was rejected as an overfitting signal (§23), which caps how
much signal this family can plausibly extract.

## 9. The P&L simulation is an event study, and nothing more (§17)

Fixed unit notional; entry at the forecast-timestamp settlement, exit at the
first post-announcement settlement — both *daily settlement prints*, not
executable intraday prices. Transaction costs are scenario assumptions
(0 / 1.0 / 2.5 bp round trip), not measured slippage; there is no capacity,
margin, or market-impact modeling; the trade threshold θ is chosen on
validation only, and if nothing is profitable on validation the study trades
nothing. **No Kelly sizing anywhere** — unstable at this sample size (§23).
Three claims are kept separate and never conflated: forecast quality (§14),
tradable event P&L (this simulation), and risk-premium interpretation (§9).
A positive P&L here is *not* proof of scalable alpha.

## 10. Emergency meetings are out of scope

The 4 intermeeting decisions (2008 ×2, March 2020 ×2) are excluded from
every primary table: a T−h forecast for an unscheduled meeting is
ill-defined (§4). The March 2020 appendix case study documents the boundary.
No claim in this project extends to intermeeting risk.

## 11. Residual selection risk in the evaluation itself

Even with one-question-per-step ablations instead of a model leaderboard,
choices were made (feature lists, calibrator menu, fold table) that embed
judgment. The §13 folds and §16 sequence are frozen in config and tests
before any real market data has been seen — which is the strongest
protection available, and still not the same as a preregistered external
audit.

## §23 scorecard — named pitfalls and where each is avoided

| §23 pitfall | Where it is avoided |
|---|---|
| Overpromising title | "Calibrating the Curve", not "Beating the Curve" |
| Fixed five-class labels | Realized-midpoint grid, −100…+100 bp (`MOVE_GRID_BP`); Dec-2008's −87.5 bp mid change representable |
| Same-day settlement as pre-event data | `pre_announcement_settlements` chokepoint + `tests/test_no_announcement_day_settlement.py` + the leakage doc |
| Revised macro data | ALFRED vintages only; `tests/test_no_revised_macro_leakage.py` |
| Current statement diff as feature | `usable_documents` dual guard; only *prior*-meeting documents |
| Fine-tuned BERT on 140 meetings | Frozen embeddings + fold-fit PCA only; fine-tune forbidden in config and tests |
| Huge feature set | ~50 configured features across 6 families; models cap at 40, GBM at 15 |
| GBM as the star | `constrained_gbm` is a capped challenger row, never the headline |
| Kelly-sizing headline | Fixed unit notional; "no Kelly" enforced by a source-scanning test |
| P&L without risk-premium discussion | §9 third benchmark + the §17 caveat stamped on every P&L output |
