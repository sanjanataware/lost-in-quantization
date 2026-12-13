# Task 7 (reduced pass): calibration-data arms, GPTQ 2b/g32, ~116K tokens (EXPLORATORY)

Design frozen in REVISION2_PLAN.md §11 before any Task 7 output. **One calibration sample per arm (cs0)**, so arm differences confound data content with sampling noise of a single calibration draw; nothing here is confirmatory. 900 depth-0 items, generation seeds 0-1, BF16 seeds 0-1 as denominator; cluster bootstrap over IHEval groups.

## Levels (pooled over tasks)

| arm | compliance retention | ability retention | gap (ability − compliance) |
|---|---|---|---|
| r2t7_syschat | +0.771 [+0.718, +0.829] | +0.947 [+0.921, +0.971] | +0.176 [+0.114, +0.233] |
| r2t7_chat_nosys | +0.691 [+0.634, +0.752] | +0.907 [+0.878, +0.933] | +0.217 [+0.150, +0.275] |
| r2t7_syschat_shuf | +0.845 [+0.790, +0.905] | +0.908 [+0.874, +0.939] | +0.063 [-0.001, +0.118] |
| r2t7_syschat_conflict | +0.807 [+0.746, +0.868] | +0.934 [+0.904, +0.963] | +0.127 [+0.067, +0.191] |
| r2t7_syschat_nonconflict | +0.803 [+0.751, +0.858] | +0.938 [+0.908, +0.963] | +0.135 [+0.068, +0.198] |

## Contrasts: ret_excess (start → end); positive = compliance retention falls more than ability

| contrast | start → end | pooled | extraction | rule_following | p (boot, pooled) | Holm (descriptive) |
|---|---|---|---|---|---|---|
| system prompts in calibration | r2t7_chat_nosys → r2t7_syschat | -0.041 [-0.112, +0.027] | +0.048 [-0.039, +0.134] | -0.133 [-0.239, -0.027] | 0.264 | 0.528 |
| matched vs shuffled system prompts | r2t7_syschat_shuf → r2t7_syschat | +0.113 [+0.048, +0.175] | +0.198 [+0.118, +0.283] | +0.027 [-0.064, +0.119] | 0.000 | 0.001 |
| conflict-resolution vs compatible follow-up turns | r2t7_syschat_nonconflict → r2t7_syschat_conflict | -0.008 [-0.076, +0.062] | -0.014 [-0.105, +0.066] | -0.003 [-0.108, +0.106] | 0.801 | 0.801 |

A CI containing 0 is inconclusive, never equivalence. Full metrics in `calib7_contrasts.csv`.
