# Appendix — March 2020 emergency decisions (excluded from the primary sample)

> **REAL DATA.** Both rows below come from `data/processed/fomc_event_table.parquet`
> (`emergency_flag = True`, `scheduled_flag = False`). Per §4 these meetings are
> excluded from every primary table in `reports/tables/`; this appendix is the only
> place they are analyzed.

| §18 field | 2020-03-03 | 2020-03-15 |
|---|---|---|
| Announcement (ET) | 2020-03-03 10:00:00-05:00 | 2020-03-15 17:00:00-04:00 |
| Actual decision | −50 bp (1.625% → 1.125% mid) | −100 bp (1.125% → 0.125% mid) |
| Forecast timestamp | UNDEFINED — no ex-ante scheduled date to anchor the §5 T−h grid | UNDEFINED |
| Market / model probabilities | not produced: excluded from the primary sample (§4) | not produced |
| Log-loss difference | n/a | n/a |
| Trade signal (§17) | n/a — the event study trades scheduled meetings only | n/a |

## Why exclusion is the right call, in this table's own terms

1. **The forecast timestamp does not exist.** Every primary forecast is anchored at
   T−30d/T−14d/T−7d/T−1d before a *scheduled* announcement (§5, §6). On 2020-03-02
   nobody could have stood at "T−1d before the March 3 decision", because no such
   meeting was on the calendar.
2. **The label space breaks.** The Sunday 2020-03-15 17:00 ET action *replaced* the
   scheduled March 17–18 meeting — the event table has no row for it. A T−1d forecast
   made Friday 2020-03-13 for "the next scheduled meeting" would have targeted a
   meeting that never produced a decision.
3. **The settlement clock breaks.** The −100 bp move was announced Sunday evening,
   between Friday's ZQ settlement and the Sunday 18:00 ET Globex open. "Last
   pre-announcement settlement" (§6) is still well-defined (Friday's), but it is two
   panic days stale — any appendix pricing of these meetings must say so.
4. **One regime, two meetings, 150 bp.** Pooling these rows with scheduled meetings
   would let a single week of ZLB-return dominate the 2020 fold's scores.

## What an appendix treatment can honestly do (post-§26-gate)

Price both decisions against the last pre-announcement settlement, report how much
probability the ZQ strip assigned to a return to the ZLB, and keep the result out of
every headline table — an exhibit about tail regimes, not model skill.

## Narrative

Cutting 50 bp on March 3 and 100 bp on March 15, the FOMC moved 150 bp in twelve
days without a scheduled meeting on either date, returning to the zero lower bound
it had left in December 2015. No point-in-time forecasting claim in this project
extends to weeks like that one; documenting that boundary is part of the claim.
