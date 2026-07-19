# Case 03 — High-volatility hiking-cycle meeting (2022)

> **REAL DATA (T-1d horizon).** Market probabilities are replicated from
> contract-level ZQ settlements (§26 gate provisionally passed, notebook 03);
> the model is the §16 full ablation step, scored on pooled out-of-sample
> walk-forward folds. Data drops still absent (macro residuals, SEP medians,
> communication corpus) reduce the feature set - stated per case. Headline
> context: at T-1d NO model beats the calibrated market (notebook 05).

| §18 field | value |
|---|---|
| Meeting | `2022-09-21` |
| Forecast timestamp | 2022-09-20 16:00 EDT (T-1d convention, §6) |
| Actual decision | +75 bp |
| Market top bucket | +75 bp (p = 0.832) |
| Model top bucket | +75 bp (p = 1.000) |
| Log-loss difference (full − raw) | -0.1835 nats (model better) |
| Trade signal (§17) | s = -4.2 bp → long ZQ (model more dovish); θ selection and execution land in the §17 real event study (next run) |

## Market vs model probabilities

| move (bp) | market | model |
|---|---|---|
| +75 | 0.832 | 1.000 |
| +100 | 0.168 | 0.000 |

## Top contributing feature families (per-meeting ablation deltas)

- `calibration`: -0.1835 nats (helped)
- `macro_vintage`: -0.0000 nats (helped)
- `communication`: +0.0000 nats (hurt)
- `macro_residuals+sep`: +0.0000 nats (hurt)
- `regime`: +0.0000 nats (hurt)

## What the model got right / wrong

- The model's top bucket matched the outcome; the market's top bucket matched it.
- Biggest per-meeting help: `calibration` (-0.1835 nats); biggest harm: `regime` (+0.0000 nats).
- Net: the full model beat the raw market by 0.1835 nats here.

## Interpretation

The largest absolute model-market disagreement among 2022 tightening-cycle meetings. Hiking-cycle meetings are where the wide label space earns its keep: probability mass sits on +25/+50/+75 rather than hold, so log loss discriminates between following the cycle and sizing the move.

## Real-data context

June 2022 (+75 bp, the first since 1994) is the era's signature meeting: ZQ pricing moved from +50 toward +75 only after the May CPI release on 2022-06-10 - exactly the late-arriving-data pattern the (still absent) macro-residual family is designed to capture.
