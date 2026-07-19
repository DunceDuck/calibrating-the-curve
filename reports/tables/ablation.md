| model | question | n | log_loss | delta_ll_vs_raw_nats | delta_ll_vs_calibrated_nats | delta_ll_vs_calibrated_bits | delta_ll_vs_calibrated_paired_ci | delta_ll_vs_calibrated_block_ci |
|---|---|---|---|---|---|---|---|---|
| market_raw | What does the futures market imply? | 63 | 0.0821 | 0.0000 | 0.0784 | 0.1131 | [+0.0522, +0.1080] | [+0.0527, +0.1095] |
| market_calibrated | Is the futures-implied distribution miscalibrated? | 63 | 0.0037 | -0.0784 | 0.0000 | 0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] |
| market_plus_macro_vintages | Does public macro data add anything beyond prices? | 63 | 0.0168 | -0.0654 | 0.0130 | 0.0188 | [+0.0000, +0.0383] | [+0.0000, +0.0379] |
| market_plus_macro_residuals | Do expectation errors matter? | 63 | 0.0045 | -0.0776 | 0.0008 | 0.0012 | [-0.0011, +0.0032] | [+0.0000, +0.0019] |
| market_plus_sep_residuals | Does the Fed's projected path help? | 63 | 0.0044 | -0.0778 | 0.0006 | 0.0009 | [-0.0031, +0.0055] | [-0.0017, +0.0036] |
| market_plus_communication | Does Fed language help? | 63 | 0.0062 | -0.0759 | 0.0025 | 0.0036 | [-0.0034, +0.0113] | [-0.0015, +0.0088] |
| full_model | Does the combination help? | 63 | 0.0093 | -0.0729 | 0.0055 | 0.0080 | [-0.0039, +0.0212] | [-0.0019, +0.0184] |
