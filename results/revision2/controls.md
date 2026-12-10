# Task 4: hierarchy-specific control prompts (design frozen in REVISION2_PLAN.md §4, commit 48304f1)

Missing (precision, condition, seed) cells: 0 []

## Confirmatory family (Holm over 6 tests)

| hypothesis | checkpoint | estimate (raw) [95% CI] | p (boot) | p (Holm) | retention-scale | n items |
|---|---|---|---|---|---|---|
| H1: drop(B) - drop(C) | rtn_w2 | +0.183 [+0.105, +0.268] | 0.0005 | 0.0030 | +0.314 [+0.238, +0.392] | 150 |
| H1: drop(B) - drop(C) | gptq_w2 | +0.147 [+0.065, +0.230] | 0.0005 | 0.0030 | +0.245 [+0.152, +0.338] | 150 |
| H1: drop(B) - drop(C) | gptq_w2_cal_c4nl | +0.080 [+0.005, +0.158] | 0.0380 | 0.0900 | +0.131 [+0.037, +0.223] | 150 |
| H2: drop(Bn) - drop(B') | rtn_w2 | +0.110 [+0.027, +0.193] | 0.0090 | 0.0360 | +0.189 [+0.097, +0.279] | 150 |
| H2: drop(Bn) - drop(B') | gptq_w2 | +0.013 [-0.077, +0.103] | 0.7800 | 0.7800 | +0.048 [-0.052, +0.150] | 150 |
| H2: drop(Bn) - drop(B') | gptq_w2_cal_c4nl | +0.097 [+0.013, +0.180] | 0.0300 | 0.0900 | +0.147 [+0.043, +0.250] | 150 |

Secondary analyses are exploratory and unadjusted: `controls_secondary.csv`. BF16 baselines and failure categories
per condition: `controls_baselines_failures.csv`.
