# FedWatch replication methodology

How `src/market/fedwatch_replication.py` turns contract-level ZQ settlements
into market-implied probability vectors `P_market(Y_i = r)` over post-meeting
target-range midpoints (PROJECT_PLAN.md §8), and how the result is accepted
or rejected (§20, §26).

## Inputs and the no-leakage chokepoint

All settlements enter through
`zq_contract_mapping.pre_announcement_settlements` (§6): a settlement dated
`D` is usable at forecast timestamp `t` only if it existed by `t`
(settlement window closes 14:00 CT = 15:00 ET) **and** `D` is strictly
before the announcement date. The latest usable settlement per contract
month becomes that contract's price. Announcement-day settlements can never
enter — `tests/test_market_probability_sums.py` proves a poisoned
announcement-day price changes nothing.

## Step 1 — start rate `EFFR_pre`

The ZQ contract for a **meeting-free month** settles to the realized/expected
average EFFR of that month, so its price is a clean read of the prevailing
rate level (§8.2: "start from non-meeting months"):

- if the month before the meeting month is meeting-free and its contract has
  a usable settlement: `EFFR_pre = 100 − price(m−1)` (`prior_month_contract`);
- otherwise: `EFFR_pre = current_mid + ω` (`wedge_from_current_mid`), where
  `current_mid` is the target midpoint in force at the forecast date and ω is
  the §8.3 wedge.

The estimator used is recorded on every result.

## Step 2 — expected post-meeting EFFR (§8.2, exact)

With `n_pre` = calendar days of the meeting month up to and including the
announcement day (a change announced at 2 p.m. takes effect the next business
day, so the announcement day accrues the old rate), `n_post = N − n_pre`:

    R_m = (n_pre · EFFR_pre + n_post · E[EFFR_post]) / N
    E[EFFR_post] = (N · R_m − n_pre · EFFR_pre) / n_post

where `R_m = 100 − price(m)` from the meeting-month contract.

**Stability rule**: the inversion multiplies settlement noise by `N/n_post`.
When `n_post < 7` (late-month meetings such as late-October announcements),
the meeting-month inversion is refused and `E[EFFR_post]` is read directly
from the **next** month's contract — valid only when that month is
meeting-free (`next_month_contract`). If neither estimator is available the
code raises instead of guessing.

## Step 3 — wedge back to policy space (§8.3)

`E[post mid] = E[EFFR_post] − ω`, with ω from `effr_target_wedge`:

| version | definition |
|---|---|
| `constant` | mean realized ω = EFFR − mid over the trailing 60 calendar days |
| `regime` | mean ω over recent observations of the current regime only (`zlb` = mid ≤ 0.25; `normal` = pre-2008-10-09 corridor; `ample_reserves` = floor system since IOER). Falls back to `constant` — with a logged warning — right after regime changes when same-regime history is too short |
| `zero` | ω = 0 (robustness) |

Point-in-time: EFFR for day *d* publishes the next business morning, so
estimates as-of forecast date *f* use observations dated ≤ the prior business
day of *f*.

## Step 4 — binary tree in 25 bp increments (§8.1)

The expected move `E[post mid] − current_mid` is distributed over the two
adjacent 25 bp multiples that bracket it, preserving the mean exactly — an
expected −60 bp becomes P(−50) = 0.6, P(−75) = 0.4, which is how 50/75/100 bp
decisions are represented as multiple 25 bp increments. On-grid expectations
collapse to a certain outcome. `tree_distributions` composes these binary
steps across successive scheduled meetings by convolution (moves independent
across meetings — the CME-style simplification), which the market-features
layer uses for next-meeting path quantities.

## Step 5 — outcome grid, ZLB floor, invariants

The vector is embedded in the 25 bp grid spanning the current midpoint
±100 bp (configurable), with explicit zero-probability outcomes, widened to
include any positive-probability level — the label space always permits all
historical outcomes. The grid is floored at 0.125 (the 0–0.25 range
midpoint); mass implied below the floor is assigned to it. Every vector must
sum to 1 within 1e−9 and be non-negative; violations raise.

## Known simplifications (deliberate, documented)

- Whole-day calendar weighting: weekend/holiday carry-over of EFFR within the
  averaging (Friday's rate counts 3×) is not modeled; CME's own methodology
  works at the same monthly-average granularity.
- Independence across meetings in the tree (as in CME's binary tree).
- The single-step distribution assumes the target meeting is the next
  decision after the forecast timestamp — enforced, not assumed silently;
  intervening emergency meetings between forecast and announcement are
  unknowable at forecast time for the market too.

## Acceptance criteria (§20) — status

| Check | Target | Status |
|---|---|---|
| Vector sums to 1 | exact / 1e−9 | enforced in code + tests (PASS) |
| Main-outcome probability vs CME, recent meetings | within a few pp | **NOT YET VALIDATED — no settlement data on disk** |
| Expected target midpoint vs CME | close enough to explain residuals | **NOT YET VALIDATED** |
| Directional implied move | matches CME | **NOT YET VALIDATED** |
| Announcement-day settlement rule | enforced | enforced (chokepoint + tests) |

Per §26, **nothing downstream may proceed** until
`notebooks/03_fedwatch_replication.ipynb` shows the replication matching
official CME FedWatch numbers on recent meetings. The notebook surfaces
every discrepancy; it never hides one.
