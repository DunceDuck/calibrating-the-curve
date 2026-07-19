# No announcement-day settlement leakage

**Rule (PROJECT_PLAN.md §6):** for pre-announcement forecasts, FOMC
announcement-day daily ZQ settlements are post-event data and must be
excluded — unconditionally.

## The timing collision

| Event | Time |
|---|---|
| CBOT 30-Day Fed Fund (ZQ) daily settlement window | **13:59:00–14:00:00 Central Time** (= 14:59–15:00 ET), per CME's daily settlement procedure |
| FOMC statement release (since March 2013) | **14:00 ET** |
| FOMC statement release (pre-April 2011, and non-presser meetings through 2012) | ~14:15 ET |
| FOMC statement release (press-conference meetings Apr 2011 – Dec 2012) | 12:30 ET |
| Emergency statements (2008-01-22, 2008-10-08, 2020-03-03, 2020-03-15) | morning / Sunday evening |

The daily settlement price is derived from Globex trading in the minute
ending 14:00 CT — that is **15:00 ET, about an hour AFTER a modern statement
hits the wire**. An announcement-day ZQ settlement therefore reflects up to
an hour of post-announcement repricing. Feeding it into a "pre-announcement"
forecast is textbook look-ahead leakage: the market's *reaction to the
decision* would be smuggled into the features that are supposed to predict
the decision.

The same conclusion holds in every historical timing regime:

- 14:15 ET statements (pre-2013): settlement at 15:00 ET is still ~45 minutes
  post-event;
- 12:30 ET statements (2011–2012 presser meetings): settlement is 2.5 hours
  post-event;
- emergency morning/Sunday announcements: the next settlement print is
  trivially post-event.

There is **no** regime in the 2008–2025 sample where the announcement-day
settlement precedes the announcement.

## The rule as implemented

`src/market/zq_contract_mapping.py::pre_announcement_settlements` is the
single chokepoint through which settlement data may enter pre-announcement
feature construction. A settlement dated `D` for a meeting announced on `A`
is usable at forecast timestamp `t` iff **both**:

1. **Availability** — `et_timestamp(D, 15:00 ET) <= t`. Settlements do not
   exist before the window closes; a T-1d forecast taken at 4:00 p.m. ET may
   use that same day's settlement (15:00 ≤ 16:00), but a hypothetical 14:30
   timestamp may not.
2. **Hard exclusion** — `D < A`. The announcement-day settlement is refused
   even for timestamps late enough that it mechanically exists (e.g. a
   same-day 16:00 ET query), because it is post-event by construction.

Because every core forecast horizon (T-30d/T-14d/T-7d/T-1d, plan §5) has a
forecast date strictly before the announcement date, rule 2 is belt-and-
braces for them — it exists so that appendix-style same-day (T-1h) inputs and
future code paths can never regress into leakage.

## Enforcement

- Function: `pre_announcement_settlements` (the only sanctioned filter).
- Tests: `tests/test_no_announcement_day_settlement.py` — synthetic offline
  fixtures prove the announcement-day settlement is excluded for every core
  horizon, for same-day 16:00 ET timestamps, and for same-day morning
  timestamps; that pre-window (14:30 ET) queries exclude the same day's
  not-yet-printed settlement; and that post-announcement forecast timestamps
  and naive (timezone-less) timestamps are rejected outright.
- The FedWatch replication (`src/market/fedwatch_replication.py`) must
  source all pre-announcement inputs through this function; the replication
  acceptance criteria (plan §20) list the announcement-day settlement rule
  explicitly.

## Related subtlety worth remembering

The *pre*-announcement day-count split (`pre_post_day_counts`) counts the
announcement day itself as accruing the OLD target rate: a change announced
at 2:00 p.m. takes effect the next business day. Excluding the
announcement-day settlement as an input is a separate matter from how the
announcement day accrues in the contract-month average — both are handled
explicitly and independently.
