# Case 05 — SEP-meeting divergence case

> **REAL DATA (T-1d horizon).** Market probabilities are replicated from
> contract-level ZQ settlements (§26 gate provisionally passed, notebook 03);
> the model is the §16 full ablation step, scored on pooled out-of-sample
> walk-forward folds. Data drops still absent (macro residuals, SEP medians,
> communication corpus) reduce the feature set - stated per case. Headline
> context: at T-1d NO model beats the calibrated market (notebook 05).

| §18 field | value |
|---|---|
| Meeting | `2024-09-18` |
| Forecast timestamp | 2024-09-17 16:00 EDT (T-1d convention, §6) |
| Actual decision | -50 bp |
| Market top bucket | -50 bp (p = 0.575) |
| Model top bucket | -50 bp (p = 0.995) |
| Log-loss difference (full − raw) | -0.5484 nats (model better) |
| Trade signal (§17) | s = -10.5 bp → long ZQ (model more dovish); θ selection and execution land in the §17 real event study (next run) |

## Market vs model probabilities

| move (bp) | market | model |
|---|---|---|
| -50 | 0.575 | 0.995 |
| -25 | 0.425 | 0.005 |

## Top contributing feature families (per-meeting ablation deltas)

- `calibration`: -0.5059 nats (helped)
- `communication`: -0.0400 nats (helped)
- `macro_residuals+sep`: -0.0334 nats (helped)
- `regime`: -0.0077 nats (helped)
- `macro_vintage`: +0.0386 nats (hurt)

## What the model got right / wrong

- The model's top bucket matched the outcome; the market's top bucket matched it.
- Biggest per-meeting help: `calibration` (-0.5059 nats); biggest harm: `macro_vintage` (+0.0386 nats).
- Net: the full model beat the raw market by 0.5484 nats here.

## Interpretation

Selected among SEP meetings (largest |signal| among SEP meetings - the gap feature awaits the manual SEP data drop). A large dots-vs-market gap is evidence of DISAGREEMENT, not of who wins it; with the SEP medians not yet dropped, this case documents the meeting the selection rule surfaces and will re-render on the gap feature once data/raw/sep/sep_projections.csv exists.

## Real-data context

Classic real-data shape to look for once the SEP drop exists: December 2018, when the dots showed two 2019 hikes while futures priced roughly none - and 2019 in fact brought cuts.
