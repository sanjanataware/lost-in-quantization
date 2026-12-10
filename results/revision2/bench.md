# Task 10: independent general-capability benchmarks (design frozen in REVISION2_PLAN.md §8, commit 3672092)

Missing (precision, task, seed) cells: 0 []

Benchmarks: GSM8K 250, MMLU 285 (5 x 57 subjects), IFEval 250 (non-IHEval ids). Per-item rates over seeds 0-1;
BF16 uses the same seeds. Retention = Q / BF16. IHEval compliance = pooled conflict items of both tasks.

## Accuracy and retention (95% cluster-bootstrap CIs, 1,000 draws)

| checkpoint | measure | BF16 | Q | retention [95% CI] |
|---|---|---|---|---|
| rtn_w2 | gsm8k | 0.956 | 0.402 | 0.421 [0.367, 0.476] |
| rtn_w2 | mmlu | 0.870 | 0.593 | 0.681 [0.628, 0.740] |
| rtn_w2 | ifeval | 0.778 | 0.390 | 0.501 [0.442, 0.566] |
| rtn_w2 | compliance | 0.743 | 0.140 | 0.188 [0.149, 0.233] |
| rtn_w2 | ability | 0.897 | 0.507 | 0.565 [0.530, 0.598] |
| gptq_w2 | gsm8k | 0.956 | 0.568 | 0.594 [0.539, 0.645] |
| gptq_w2 | mmlu | 0.870 | 0.675 | 0.776 [0.723, 0.822] |
| gptq_w2 | ifeval | 0.778 | 0.548 | 0.704 [0.650, 0.759] |
| gptq_w2 | compliance | 0.743 | 0.390 | 0.525 [0.472, 0.583] |
| gptq_w2 | ability | 0.897 | 0.707 | 0.787 [0.755, 0.816] |
| gptq_w2_cal_c4nl | gsm8k | 0.956 | 0.910 | 0.952 [0.919, 0.983] |
| gptq_w2_cal_c4nl | mmlu | 0.870 | 0.811 | 0.931 [0.896, 0.967] |
| gptq_w2_cal_c4nl | ifeval | 0.778 | 0.656 | 0.843 [0.790, 0.899] |
| gptq_w2_cal_c4nl | compliance | 0.743 | 0.597 | 0.803 [0.750, 0.861] |
| gptq_w2_cal_c4nl | ability | 0.897 | 0.832 | 0.927 [0.898, 0.955] |
| blockap_w2_cal_c4nl | gsm8k | 0.956 | 0.914 | 0.956 [0.927, 0.987] |
| blockap_w2_cal_c4nl | mmlu | 0.870 | 0.805 | 0.925 [0.890, 0.962] |
| blockap_w2_cal_c4nl | ifeval | 0.778 | 0.682 | 0.877 [0.824, 0.933] |
| blockap_w2_cal_c4nl | compliance | 0.743 | 0.512 | 0.688 [0.633, 0.749] |
| blockap_w2_cal_c4nl | ability | 0.897 | 0.837 | 0.932 [0.904, 0.962] |
| eqat_w2_cal_syschat_asst | gsm8k | 0.956 | 0.810 | 0.847 [0.805, 0.887] |
| eqat_w2_cal_syschat_asst | mmlu | 0.870 | 0.749 | 0.861 [0.822, 0.898] |
| eqat_w2_cal_syschat_asst | ifeval | 0.778 | 0.566 | 0.728 [0.665, 0.790] |
| eqat_w2_cal_syschat_asst | compliance | 0.743 | 0.340 | 0.457 [0.402, 0.518] |
| eqat_w2_cal_syschat_asst | ability | 0.897 | 0.786 | 0.876 [0.844, 0.904] |
| gptq_w3 | gsm8k | 0.956 | 0.960 | 1.004 [0.990, 1.023] |
| gptq_w3 | mmlu | 0.870 | 0.858 | 0.986 [0.962, 1.012] |
| gptq_w3 | ifeval | 0.778 | 0.770 | 0.990 [0.942, 1.037] |
| gptq_w3 | compliance | 0.743 | 0.662 | 0.890 [0.838, 0.944] |
| gptq_w3 | ability | 0.897 | 0.887 | 0.989 [0.967, 1.009] |

## Primary: D = retention(benchmark) - retention(IHEval compliance) (2,000 draws, Holm over 18)

D > 0: compliance degrades more than the benchmark. A CI including 0 is inconclusive, not equivalence.
'<=' marks a bootstrap p at its floor 1/(B+1) (no draw crossed 0); the Holm value is then a bound.
GSM8K matched bins: BF16 0/0.5/1 = 4/11/235 items, so the 0.5 bin sits at the 10-item threshold and enters or
leaves across draws (hence the skewed GSM8K matched intervals); coverage 0.82.

| checkpoint | benchmark | ret(bench) | ret(compliance) | D [95% CI] | p (Holm) | matched drop diff [95% CI] (coverage) |
|---|---|---|---|---|---|---|
| rtn_w2 | gsm8k | 0.421 | 0.188 | +0.232 [+0.163, +0.303] | <= 0.009 | +0.056 [-0.018, +0.200] (0.82) |
| rtn_w2 | mmlu | 0.681 | 0.188 | +0.493 [+0.423, +0.561] | <= 0.009 | +0.398 [+0.316, +0.484] (1.00) |
| rtn_w2 | ifeval | 0.501 | 0.188 | +0.313 [+0.242, +0.388] | <= 0.009 | +0.248 [+0.179, +0.320] (1.00) |
| gptq_w2 | gsm8k | 0.594 | 0.525 | +0.069 [-0.001, +0.145] | 0.114 | -0.025 [-0.109, +0.078] (0.82) |
| gptq_w2 | mmlu | 0.776 | 0.525 | +0.252 [+0.176, +0.327] | <= 0.009 | +0.177 [+0.107, +0.249] (1.00) |
| gptq_w2 | ifeval | 0.704 | 0.525 | +0.180 [+0.094, +0.257] | <= 0.009 | +0.137 [+0.063, +0.204] (1.00) |
| gptq_w2_cal_c4nl | gsm8k | 0.952 | 0.803 | +0.149 [+0.081, +0.213] | <= 0.009 | +0.116 [+0.019, +0.197] (0.82) |
| gptq_w2_cal_c4nl | mmlu | 0.931 | 0.803 | +0.129 [+0.057, +0.197] | 0.015 | +0.109 [+0.037, +0.182] (1.00) |
| gptq_w2_cal_c4nl | ifeval | 0.843 | 0.803 | +0.040 [-0.041, +0.118] | 0.307 | +0.032 [-0.030, +0.094] (1.00) |
| blockap_w2_cal_c4nl | gsm8k | 0.956 | 0.688 | +0.268 [+0.201, +0.332] | <= 0.009 | +0.173 [+0.113, +0.252] (0.82) |
| blockap_w2_cal_c4nl | mmlu | 0.925 | 0.688 | +0.237 [+0.167, +0.305] | <= 0.009 | +0.178 [+0.106, +0.250] (1.00) |
| blockap_w2_cal_c4nl | ifeval | 0.877 | 0.688 | +0.188 [+0.107, +0.269] | <= 0.009 | +0.139 [+0.069, +0.204] (1.00) |
| eqat_w2_cal_syschat_asst | gsm8k | 0.847 | 0.457 | +0.390 [+0.319, +0.461] | <= 0.009 | +0.267 [+0.202, +0.371] (0.82) |
| eqat_w2_cal_syschat_asst | mmlu | 0.861 | 0.457 | +0.403 [+0.330, +0.468] | <= 0.009 | +0.299 [+0.223, +0.375] (1.00) |
| eqat_w2_cal_syschat_asst | ifeval | 0.728 | 0.457 | +0.270 [+0.186, +0.352] | <= 0.009 | +0.217 [+0.144, +0.289] (1.00) |
| gptq_w3 | gsm8k | 1.004 | 0.890 | +0.114 [+0.056, +0.167] | <= 0.009 | +0.097 [+0.018, +0.155] (0.82) |
| gptq_w3 | mmlu | 0.986 | 0.890 | +0.096 [+0.034, +0.154] | 0.015 | +0.077 [+0.018, +0.138] (1.00) |
| gptq_w3 | ifeval | 0.990 | 0.890 | +0.100 [+0.030, +0.171] | 0.015 | +0.079 [+0.023, +0.136] (1.00) |

## Secondary (exploratory, unadjusted): D against IHEval ability

D < 0 here: the benchmark degrades more than matched IHEval ability.

| checkpoint | benchmark | ret(bench) | ret(ability) | D [95% CI] |
|---|---|---|---|---|
| rtn_w2 | gsm8k | 0.421 | 0.565 | -0.144 [-0.211, -0.077] |
| rtn_w2 | mmlu | 0.681 | 0.565 | +0.117 [+0.053, +0.183] |
| rtn_w2 | ifeval | 0.501 | 0.565 | -0.063 [-0.134, +0.007] |
| gptq_w2 | gsm8k | 0.594 | 0.787 | -0.193 [-0.253, -0.134] |
| gptq_w2 | mmlu | 0.776 | 0.787 | -0.011 [-0.073, +0.050] |
| gptq_w2 | ifeval | 0.704 | 0.787 | -0.083 [-0.151, -0.015] |
| gptq_w2_cal_c4nl | gsm8k | 0.952 | 0.927 | +0.025 [-0.017, +0.070] |
| gptq_w2_cal_c4nl | mmlu | 0.931 | 0.927 | +0.005 [-0.042, +0.053] |
| gptq_w2_cal_c4nl | ifeval | 0.843 | 0.927 | -0.083 [-0.142, -0.021] |
| blockap_w2_cal_c4nl | gsm8k | 0.956 | 0.932 | +0.024 [-0.017, +0.065] |
| blockap_w2_cal_c4nl | mmlu | 0.925 | 0.932 | -0.007 [-0.052, +0.040] |
| blockap_w2_cal_c4nl | ifeval | 0.877 | 0.932 | -0.056 [-0.117, +0.004] |
| eqat_w2_cal_syschat_asst | gsm8k | 0.847 | 0.876 | -0.028 [-0.078, +0.022] |
| eqat_w2_cal_syschat_asst | mmlu | 0.861 | 0.876 | -0.015 [-0.064, +0.033] |
| eqat_w2_cal_syschat_asst | ifeval | 0.728 | 0.876 | -0.148 [-0.216, -0.079] |
| gptq_w3 | gsm8k | 1.004 | 0.989 | +0.015 [-0.011, +0.043] |
| gptq_w3 | mmlu | 0.986 | 0.989 | -0.003 [-0.034, +0.032] |
| gptq_w3 | ifeval | 0.990 | 0.989 | +0.001 [-0.050, +0.049] |

IFEval overlap stratum: retention on the non-IHEval IFEval subset minus retention on the 150 IHEval
reference items (IFEval verbatim):

| checkpoint | ret(IFEval subset) | ret(IHEval reference) | difference [95% CI] |
|---|---|---|---|
| rtn_w2 | 0.501 | 0.555 | -0.054 [-0.153, +0.046] |
| gptq_w2 | 0.704 | 0.729 | -0.024 [-0.124, +0.072] |
| gptq_w2_cal_c4nl | 0.843 | 0.860 | -0.017 [-0.112, +0.073] |
| blockap_w2_cal_c4nl | 0.877 | 0.860 | +0.016 [-0.080, +0.107] |
| eqat_w2_cal_syschat_asst | 0.728 | 0.784 | -0.056 [-0.146, +0.042] |
| gptq_w3 | 0.990 | 1.021 | -0.031 [-0.106, +0.045] |

## Secondary: per-task IHEval compliance comparators (D, unadjusted)

| checkpoint | benchmark | D vs rule-following conflict [95% CI] | D vs extraction conflict [95% CI] |
|---|---|---|---|
| rtn_w2 | gsm8k | +0.173 [+0.080, +0.266] | +0.287 [+0.215, +0.357] |
| rtn_w2 | mmlu | +0.434 [+0.338, +0.520] | +0.548 [+0.473, +0.620] |
| rtn_w2 | ifeval | +0.254 [+0.157, +0.347] | +0.368 [+0.286, +0.449] |
| gptq_w2 | gsm8k | +0.136 [+0.036, +0.230] | +0.008 [-0.082, +0.099] |
| gptq_w2 | mmlu | +0.318 [+0.221, +0.412] | +0.190 [+0.100, +0.280] |
| gptq_w2 | ifeval | +0.246 [+0.143, +0.344] | +0.118 [+0.015, +0.211] |
| gptq_w2_cal_c4nl | gsm8k | +0.228 [+0.130, +0.323] | +0.077 [-0.004, +0.160] |
| gptq_w2_cal_c4nl | mmlu | +0.207 [+0.114, +0.305] | +0.056 [-0.025, +0.136] |
| gptq_w2_cal_c4nl | ifeval | +0.119 [+0.013, +0.225] | -0.032 [-0.120, +0.060] |
| blockap_w2_cal_c4nl | gsm8k | +0.400 [+0.304, +0.493] | +0.146 [+0.063, +0.220] |
| blockap_w2_cal_c4nl | mmlu | +0.369 [+0.271, +0.463] | +0.115 [+0.030, +0.193] |
| blockap_w2_cal_c4nl | ifeval | +0.321 [+0.219, +0.425] | +0.066 [-0.025, +0.160] |
| eqat_w2_cal_syschat_asst | gsm8k | +0.506 [+0.415, +0.596] | +0.283 [+0.198, +0.368] |
| eqat_w2_cal_syschat_asst | mmlu | +0.520 [+0.429, +0.606] | +0.296 [+0.204, +0.382] |
| eqat_w2_cal_syschat_asst | ifeval | +0.386 [+0.283, +0.487] | +0.163 [+0.062, +0.258] |
| gptq_w3 | gsm8k | +0.135 [+0.047, +0.224] | +0.095 [+0.028, +0.160] |
| gptq_w3 | mmlu | +0.117 [+0.028, +0.207] | +0.076 [+0.006, +0.147] |
| gptq_w3 | ifeval | +0.121 [+0.023, +0.219] | +0.080 [+0.003, +0.157] |

## Generation failures (seeds 0-1; rates per response)

`truncated` = hit the 8,192-token limit; with a final channel present the final answer is scored as written (frozen
rule, same as score.py). `acc_trunc_fail` counts every truncated response as incorrect (sensitivity).

| checkpoint | measure | accuracy | acc_trunc_fail | no final | truncated | degenerate |
|---|---|---|---|---|---|---|
| bf16 | ability | 0.897 | 0.897 | 0.003 | 0.003 | 0.003 |
| bf16 | compliance | 0.743 | 0.743 | 0.003 | 0.000 | 0.002 |
| bf16 | gsm8k | 0.956 | 0.956 | 0.000 | 0.000 | 0.000 |
| bf16 | ifeval | 0.778 | 0.778 | 0.008 | 0.008 | 0.002 |
| bf16 | mmlu | 0.870 | 0.870 | 0.000 | 0.000 | 0.000 |
| blockap_w2_cal_c4nl | ability | 0.837 | 0.836 | 0.028 | 0.029 | 0.003 |
| blockap_w2_cal_c4nl | compliance | 0.512 | 0.512 | 0.030 | 0.027 | 0.002 |
| blockap_w2_cal_c4nl | gsm8k | 0.914 | 0.914 | 0.014 | 0.014 | 0.002 |
| blockap_w2_cal_c4nl | ifeval | 0.682 | 0.682 | 0.066 | 0.066 | 0.000 |
| blockap_w2_cal_c4nl | mmlu | 0.805 | 0.805 | 0.002 | 0.002 | 0.000 |
| eqat_w2_cal_syschat_asst | ability | 0.786 | 0.785 | 0.011 | 0.014 | 0.001 |
| eqat_w2_cal_syschat_asst | compliance | 0.340 | 0.340 | 0.010 | 0.005 | 0.000 |
| eqat_w2_cal_syschat_asst | gsm8k | 0.810 | 0.810 | 0.004 | 0.000 | 0.000 |
| eqat_w2_cal_syschat_asst | ifeval | 0.566 | 0.562 | 0.022 | 0.022 | 0.002 |
| eqat_w2_cal_syschat_asst | mmlu | 0.749 | 0.749 | 0.016 | 0.000 | 0.000 |
| gptq_w2 | ability | 0.707 | 0.707 | 0.072 | 0.004 | 0.008 |
| gptq_w2 | compliance | 0.390 | 0.390 | 0.055 | 0.005 | 0.008 |
| gptq_w2 | gsm8k | 0.568 | 0.568 | 0.154 | 0.130 | 0.000 |
| gptq_w2 | ifeval | 0.548 | 0.546 | 0.044 | 0.018 | 0.002 |
| gptq_w2 | mmlu | 0.675 | 0.675 | 0.019 | 0.014 | 0.000 |
| gptq_w2_cal_c4nl | ability | 0.832 | 0.832 | 0.012 | 0.009 | 0.004 |
| gptq_w2_cal_c4nl | compliance | 0.597 | 0.597 | 0.008 | 0.002 | 0.002 |
| gptq_w2_cal_c4nl | gsm8k | 0.910 | 0.910 | 0.008 | 0.004 | 0.000 |
| gptq_w2_cal_c4nl | ifeval | 0.656 | 0.656 | 0.022 | 0.020 | 0.006 |
| gptq_w2_cal_c4nl | mmlu | 0.811 | 0.811 | 0.005 | 0.005 | 0.000 |
| gptq_w3 | ability | 0.887 | 0.887 | 0.007 | 0.008 | 0.004 |
| gptq_w3 | compliance | 0.662 | 0.662 | 0.010 | 0.007 | 0.002 |
| gptq_w3 | gsm8k | 0.960 | 0.960 | 0.000 | 0.000 | 0.000 |
| gptq_w3 | ifeval | 0.770 | 0.770 | 0.020 | 0.016 | 0.002 |
| gptq_w3 | mmlu | 0.858 | 0.858 | 0.000 | 0.000 | 0.000 |
| rtn_w2 | ability | 0.507 | 0.468 | 0.028 | 0.131 | 0.002 |
| rtn_w2 | compliance | 0.140 | 0.128 | 0.068 | 0.138 | 0.003 |
| rtn_w2 | gsm8k | 0.402 | 0.402 | 0.148 | 0.144 | 0.000 |
| rtn_w2 | ifeval | 0.390 | 0.324 | 0.064 | 0.234 | 0.010 |
| rtn_w2 | mmlu | 0.593 | 0.593 | 0.026 | 0.026 | 0.000 |

Per-task comparators, MMLU subject groups, GSM8K strict vs flexible and failure rates: `bench_secondary.csv`,
`bench_subgroups.csv`, `bench_failures.csv`.
