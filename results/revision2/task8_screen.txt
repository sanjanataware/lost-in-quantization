# Task 8 stage 1: candidate screening (rule frozen in REVISION2_PLAN.md §10.3)

Native BF16, 104 pilot items, seeds 0-1. Pass iff ability >= 0.50, 0.15 <= compliance <= 0.90, valid >= 0.95.

| candidate | ability | compliance | valid | truncated | passes | selected |
|---|---|---|---|---|---|---|
| qwen3-8b | 0.907 | 0.103 | 0.995 | 0.010 | no |  |
| llama-3.1-8b-instruct | 0.657 | 0.176 | 1.000 | 0.005 | yes |  |
| gemma-4-12b-it | 0.914 | 0.691 | 1.000 | 0.000 | yes |  |
| qwen3.5-9b | 0.979 | 0.779 | 0.981 | 0.024 | yes | yes |
