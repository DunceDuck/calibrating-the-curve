# Case 01 — Large model-vs-market disagreement where the model helped

> **REAL DATA (T-1d horizon).** Market probabilities are replicated from
> contract-level ZQ settlements (§26 gate provisionally passed, notebook 03);
> the model is the §16 full ablation step, scored on pooled out-of-sample
> walk-forward folds. Data drops still absent (macro residuals, SEP medians,
> communication corpus) reduce the feature set - stated per case. Headline
> context: at T-1d NO model beats the calibrated market (notebook 05).

| §18 field | value |
|---|---|
| Meeting | `2019-06-19` |
| Forecast timestamp | 2019-06-18 16:00 EDT (T-1d convention, §6) |
| Actual decision | +0 bp |
| Market top bucket | +0 bp (p = 0.560) |
| Model top bucket | +0 bp (p = 1.000) |
| Log-loss difference (full − raw) | -0.5798 nats (model better) |
| Trade signal (§17) | s = +11.0 bp → short ZQ (model more hawkish); θ selection and execution land in the §17 real event study (next run) |

## Market vs model probabilities

| move (bp) | market | model |
|---|---|---|
| -25 | 0.440 | 0.000 |
| +0 | 0.560 | 1.000 |

## Top contributing feature families (per-meeting ablation deltas)

- `calibration`: -0.4935 nats (helped)
- `regime`: -0.1056 nats (helped)
- `macro_residuals+sep`: -0.0430 nats (helped)
- `communication`: +0.0186 nats (hurt)
- `macro_vintage`: +0.0438 nats (hurt)

## What the model got right / wrong

- The model's top bucket matched the outcome; the market's top bucket matched it.
- Biggest per-meeting help: `calibration` (-0.4935 nats); biggest harm: `macro_vintage` (+0.0438 nats).
- Net: the full model beat the raw market by 0.5798 nats here.

## Interpretation

The best per-meeting outcome the full model achieves against the raw market in the pooled out-of-sample years. One good meeting is an anecdote, not evidence - the notebook-05 tables show the full model does NOT beat the calibrated market on average at T-1d. This case shows what the upside looks like when the adjustment happens to point the right way.

## Real-data context

Selected mechanically from real pooled out-of-sample results at T-1d (rules in section 2) - never hand-picked.
