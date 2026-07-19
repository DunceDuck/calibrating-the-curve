# Case 02 — Large disagreement where the market was right (the honesty case)

> **REAL DATA (T-1d horizon).** Market probabilities are replicated from
> contract-level ZQ settlements (§26 gate provisionally passed, notebook 03);
> the model is the §16 full ablation step, scored on pooled out-of-sample
> walk-forward folds. Data drops still absent (macro residuals, SEP medians,
> communication corpus) reduce the feature set - stated per case. Headline
> context: at T-1d NO model beats the calibrated market (notebook 05).

| §18 field | value |
|---|---|
| Meeting | `2019-09-18` |
| Forecast timestamp | 2019-09-17 16:00 EDT (T-1d convention, §6) |
| Actual decision | -25 bp |
| Market top bucket | -25 bp (p = 0.556) |
| Model top bucket | +0 bp (p = 0.990) |
| Log-loss difference (full − raw) | +4.0685 nats (market better) |
| Trade signal (§17) | s = +13.7 bp → short ZQ (model more hawkish); θ selection and execution land in the §17 real event study (next run) |

## Market vs model probabilities

| move (bp) | market | model |
|---|---|---|
| -25 | 0.556 | 0.010 |
| +0 | 0.444 | 0.990 |

## Top contributing feature families (per-meeting ablation deltas)

- `calibration`: -0.4866 nats (helped)
- `communication`: -0.1349 nats (helped)
- `macro_residuals+sep`: +0.0911 nats (hurt)
- `macro_vintage`: +0.3834 nats (hurt)
- `regime`: +4.2155 nats (hurt)

## What the model got right / wrong

- The model's top bucket missed the outcome; the market's top bucket matched it.
- Biggest per-meeting help: `calibration` (-0.4866 nats); biggest harm: `regime` (+4.2155 nats).
- Net: the raw market beat the full model by 4.0685 nats here.

## Interpretation

The market put its largest probability on the realized bucket; the model pulled probability away and paid in log loss. The per-family deltas above name which families moved the forecast off an efficient price. This is the expected shape of the T-1d headline null: departures from the market are usually noise the day before a decision.

## Real-data context

Selected mechanically from real pooled out-of-sample results at T-1d (rules in section 2) - never hand-picked. The honesty case is mandatory: a model that never loses to the market should make you suspect leakage before skill.
