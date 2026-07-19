# Case 04 — Easing-cycle turning point (2019)

> **REAL DATA (T-1d horizon).** Market probabilities are replicated from
> contract-level ZQ settlements (§26 gate provisionally passed, notebook 03);
> the model is the §16 full ablation step, scored on pooled out-of-sample
> walk-forward folds. Data drops still absent (macro residuals, SEP medians,
> communication corpus) reduce the feature set - stated per case. Headline
> context: at T-1d NO model beats the calibrated market (notebook 05).

| §18 field | value |
|---|---|
| Meeting | `2019-10-30` |
| Forecast timestamp | 2019-10-29 16:00 EDT (T-1d convention, §6) |
| Actual decision | -25 bp |
| Market top bucket | -25 bp (p = 0.923) |
| Model top bucket | -25 bp (p = 1.000) |
| Log-loss difference (full − raw) | -0.0797 nats (model better) |
| Trade signal (§17) | s = +1.9 bp → short ZQ (model more hawkish); θ selection and execution land in the §17 real event study (next run) |

## Market vs model probabilities

| move (bp) | market | model |
|---|---|---|
| -50 | 0.077 | 0.000 |
| -25 | 0.923 | 1.000 |

## Top contributing feature families (per-meeting ablation deltas)

- `calibration`: -0.0797 nats (helped)
- `macro_vintage`: -0.0000 nats (helped)
- `macro_residuals+sep`: -0.0000 nats (helped)
- `communication`: +0.0000 nats (hurt)
- `regime`: +0.0000 nats (hurt)

## What the model got right / wrong

- The model's top bucket matched the outcome; the market's top bucket matched it.
- Biggest per-meeting help: `calibration` (-0.0797 nats); biggest harm: `regime` (+0.0000 nats).
- Net: the full model beat the raw market by 0.0797 nats here.

## Interpretation

The largest absolute disagreement among 2019 easing-cycle meetings. Turning points are a designed-in stress case: the §10.5 cycle flags are built from the LAST non-zero move, so at the first cut of a new cycle the flags still say tightening and the model must overrule a stale regime feature.

## Real-data context

The 2019-07-31 meeting (-25 bp) was the first cut since December 2008; its predecessor move was the December 2018 HIKE, so the flags were stale here in exactly the way described above.
