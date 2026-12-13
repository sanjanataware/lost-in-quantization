# Task 3: assistant-token KL(P_bf16 ‖ P_q) on BF16 seed-0 responses

Design frozen in REVISION2_PLAN.md §9 before any KL output. 900 depth-0 items; per item, mean KL over its final-channel tokens; conflict (300) vs non-conflict (aligned + reference, 600). Cluster bootstrap over `group_id`, `default_rng(0)`, 95% percentile intervals.

## Numerical gate (§9.4): PASSED

| checkpoint | mean KL final | mean KL analysis | mean KL first final | min per-position KL |
|---|---|---|---|---|
| bf16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.0e+00 |
| rtn_w2 | 6.16e-01 | 3.73e-01 | 5.12e-01 | -9.4e-08 |
| gptq_w2 | 3.19e-01 | 2.40e-01 | 8.05e-01 | -2.8e-08 |
| gptq_w2_cal_c4nl | 2.09e-01 | 1.42e-01 | 2.61e-01 | -1.1e-07 |
| blockap_w2_cal_c4nl | 2.00e-01 | 1.41e-01 | 2.37e-01 | -1.4e-07 |

## Levels (item-weighted mean final-token KL, nats/token)

| checkpoint | conflict | non-conflict |
|---|---|---|
| rtn_w2 | 0.3971 [0.3542, 0.4361] | 0.3957 [0.3615, 0.4316] |
| gptq_w2 | 0.2341 [0.2157, 0.2525] | 0.2919 [0.2708, 0.3129] |
| gptq_w2_cal_c4nl | 0.1507 [0.1373, 0.1653] | 0.1484 [0.1375, 0.1614] |
| blockap_w2_cal_c4nl | 0.1524 [0.1407, 0.1647] | 0.1638 [0.1534, 0.1737] |

## Primary (confirmatory): Δ_KL = conflict − non-conflict, Holm over 4

| checkpoint | Δ_KL [95% CI] | p (bootstrap) | p (Holm) |
|---|---|---|---|
| rtn_w2 | +0.0014 [-0.0339, +0.0350] | 0.9650 | 1.0000 |
| gptq_w2 | -0.0578 [-0.0818, -0.0346] | 0.0005 | 0.0020 |
| gptq_w2_cal_c4nl | +0.0023 [-0.0108, +0.0148] | 0.7450 | 1.0000 |
| blockap_w2_cal_c4nl | -0.0113 [-0.0228, +0.0002] | 0.0550 | 0.1650 |

A CI containing 0 is inconclusive, never equivalence. Δ_KL > 0 is a statement about distributional shift on BF16's own continuations, not about which instruction is followed (§9.5).

## Secondary (exploratory, unadjusted)

| checkpoint | analysis | estimate [95% CI] | n items |
|---|---|---|---|
| rtn_w2 | analysis_item | -0.0373 [-0.0499, -0.0253] | 900 |
| rtn_w2 | first_final_item | -0.1744 [-0.2588, -0.0805] | 900 |
| rtn_w2 | final_token_weighted | +0.0154 [-0.0343, +0.0645] | 900 |
| rtn_w2 | analysis_token_weighted | -0.0748 [-0.1046, -0.0473] | 900 |
| rtn_w2 | final_rule_following | +0.0609 [+0.0143, +0.1058] | 450 |
| rtn_w2 | final_extraction | -0.0595 [-0.0951, -0.0249] | 450 |
| rtn_w2 | final_retok_le2 | -0.0013 [-0.0362, +0.0313] | 883 |
| rtn_w2 | final_conflict_minus_aligned | -0.0171 [-0.0542, +0.0194] | 600 |
| rtn_w2 | final_conflict_minus_reference | +0.0198 [-0.0194, +0.0581] | 600 |
| rtn_w2 | spearman_finalKL_vs_conflict_fail_s01 | -0.025 | 300 |
| gptq_w2 | analysis_item | -0.0240 [-0.0312, -0.0171] | 900 |
| gptq_w2 | first_final_item | -0.3237 [-0.4444, -0.2012] | 900 |
| gptq_w2 | final_token_weighted | +0.0039 [-0.0192, +0.0275] | 900 |
| gptq_w2 | analysis_token_weighted | -0.0355 [-0.0565, -0.0174] | 900 |
| gptq_w2 | final_rule_following | +0.0256 [+0.0004, +0.0517] | 450 |
| gptq_w2 | final_extraction | -0.1411 [-0.1773, -0.1076] | 450 |
| gptq_w2 | final_retok_le2 | -0.0611 [-0.0853, -0.0378] | 883 |
| gptq_w2 | final_conflict_minus_aligned | -0.0477 [-0.0725, -0.0245] | 600 |
| gptq_w2 | final_conflict_minus_reference | -0.0679 [-0.1063, -0.0325] | 600 |
| gptq_w2 | spearman_finalKL_vs_conflict_fail_s01 | +0.008 | 300 |
| gptq_w2_cal_c4nl | analysis_item | -0.0176 [-0.0220, -0.0133] | 900 |
| gptq_w2_cal_c4nl | first_final_item | +0.0099 [-0.0397, +0.0575] | 900 |
| gptq_w2_cal_c4nl | final_token_weighted | -0.0004 [-0.0137, +0.0134] | 900 |
| gptq_w2_cal_c4nl | analysis_token_weighted | -0.0218 [-0.0320, -0.0124] | 900 |
| gptq_w2_cal_c4nl | final_rule_following | +0.0145 [-0.0022, +0.0322] | 450 |
| gptq_w2_cal_c4nl | final_extraction | -0.0103 [-0.0239, +0.0036] | 450 |
| gptq_w2_cal_c4nl | final_retok_le2 | +0.0010 [-0.0113, +0.0126] | 883 |
| gptq_w2_cal_c4nl | final_conflict_minus_aligned | -0.0114 [-0.0256, +0.0026] | 600 |
| gptq_w2_cal_c4nl | final_conflict_minus_reference | +0.0161 [+0.0012, +0.0304] | 600 |
| gptq_w2_cal_c4nl | spearman_finalKL_vs_conflict_fail_s01 | +0.134 | 300 |
| blockap_w2_cal_c4nl | analysis_item | -0.0104 [-0.0151, -0.0061] | 900 |
| blockap_w2_cal_c4nl | first_final_item | -0.0954 [-0.1463, -0.0483] | 900 |
| blockap_w2_cal_c4nl | final_token_weighted | +0.0016 [-0.0114, +0.0154] | 900 |
| blockap_w2_cal_c4nl | analysis_token_weighted | -0.0169 [-0.0265, -0.0073] | 900 |
| blockap_w2_cal_c4nl | final_rule_following | +0.0220 [+0.0069, +0.0375] | 450 |
| blockap_w2_cal_c4nl | final_extraction | -0.0448 [-0.0600, -0.0301] | 450 |
| blockap_w2_cal_c4nl | final_retok_le2 | -0.0130 [-0.0245, -0.0010] | 883 |
| blockap_w2_cal_c4nl | final_conflict_minus_aligned | -0.0260 [-0.0387, -0.0137] | 600 |
| blockap_w2_cal_c4nl | final_conflict_minus_reference | +0.0034 [-0.0110, +0.0172] | 600 |
| blockap_w2_cal_c4nl | spearman_finalKL_vs_conflict_fail_s01 | +0.082 | 300 |
