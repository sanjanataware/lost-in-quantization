# Task 7 follow-up: absolute rates and the two kinds of uncertainty (descriptive; no new runs)

Source: `ihc/revision2/calib7_decomp.py` on the committed Task 7 scored rows (generation seeds 0-1, 900 depth-0 items) and the published calibration-replicate scored rows. Compliance = conflict pass rate; ability = non-conflict pass rate; R = arm / BF16.

## 1. Absolute pass rates and retention

### pooled

| arm | compliance | ability | R_compliance | R_ability | gap |
|---|---|---|---|---|---|
| bf16 | 0.743 | 0.897 | 1.000 | 1.000 | 0.000 |
| r2t7_syschat | 0.573 | 0.850 | 0.771 | 0.947 | 0.176 |
| r2t7_chat_nosys | 0.513 | 0.814 | 0.691 | 0.907 | 0.217 |
| r2t7_syschat_shuf | 0.628 | 0.815 | 0.845 | 0.908 | 0.063 |
| r2t7_syschat_conflict | 0.600 | 0.838 | 0.807 | 0.934 | 0.127 |
| r2t7_syschat_nonconflict | 0.597 | 0.842 | 0.803 | 0.938 | 0.135 |

### extraction

| arm | compliance | ability | R_compliance | R_ability | gap |
|---|---|---|---|---|---|
| bf16 | 0.773 | 0.997 | 1.000 | 1.000 | 0.000 |
| r2t7_syschat | 0.633 | 0.992 | 0.819 | 0.995 | 0.176 |
| r2t7_chat_nosys | 0.660 | 0.978 | 0.853 | 0.982 | 0.128 |
| r2t7_syschat_shuf | 0.787 | 0.992 | 1.017 | 0.995 | -0.022 |
| r2t7_syschat_conflict | 0.697 | 0.997 | 0.901 | 1.000 | 0.099 |
| r2t7_syschat_nonconflict | 0.683 | 0.993 | 0.884 | 0.997 | 0.113 |

### rule_following

| arm | compliance | ability | R_compliance | R_ability | gap |
|---|---|---|---|---|---|
| bf16 | 0.713 | 0.798 | 1.000 | 1.000 | 0.000 |
| r2t7_syschat | 0.513 | 0.708 | 0.720 | 0.887 | 0.168 |
| r2t7_chat_nosys | 0.367 | 0.650 | 0.514 | 0.814 | 0.300 |
| r2t7_syschat_shuf | 0.470 | 0.638 | 0.659 | 0.800 | 0.141 |
| r2t7_syschat_conflict | 0.503 | 0.680 | 0.706 | 0.852 | 0.146 |
| r2t7_syschat_nonconflict | 0.510 | 0.690 | 0.715 | 0.864 | 0.149 |

## 2. Matched (r2t7_syschat) − shuffled (r2t7_syschat_shuf): evaluation-sample uncertainty only

95% cluster-bootstrap CI over IHEval groups (B = 2,000, default_rng(0)), conditional on the one calibration draw per arm.

| task | Δ compliance | Δ ability | Δ R_compliance | Δ R_ability |
|---|---|---|---|---|
| pooled | -0.055 [-0.097, -0.013] | +0.035 [+0.010, +0.062] | -0.074 [-0.133, -0.018] | +0.039 [+0.011, +0.070] |
| extraction | -0.153 [-0.213, -0.097] | +0.000 [-0.011, +0.010] | -0.198 [-0.278, -0.126] | +0.000 [-0.011, +0.010] |
| rule_following | +0.043 [-0.016, +0.101] | +0.070 [+0.021, +0.121] | +0.061 [-0.022, +0.142] | +0.088 [+0.027, +0.152] |

## 3. Calibration-draw uncertainty (published GPTQ 2b/g32 replicates cs0–cs2; n = 3 per source)

| source | task | draw | compliance | ability | R_compliance | R_ability | gap |
|---|---|---|---|---|---|---|---|
| syschat | pooled | cs0 | 0.573 | 0.848 | 0.778 | 0.952 | 0.174 |
| syschat | pooled | cs1 | 0.610 | 0.834 | 0.828 | 0.936 | 0.108 |
| syschat | pooled | cs2 | 0.478 | 0.807 | 0.649 | 0.906 | 0.257 |
| nosys | pooled | cs0 | 0.523 | 0.818 | 0.710 | 0.919 | 0.208 |
| nosys | pooled | cs1 | 0.560 | 0.838 | 0.760 | 0.940 | 0.180 |
| nosys | pooled | cs2 | 0.535 | 0.813 | 0.726 | 0.913 | 0.187 |
| syschat | extraction | cs0 | 0.633 | 0.990 | 0.812 | 0.993 | 0.181 |
| syschat | extraction | cs1 | 0.740 | 0.990 | 0.949 | 0.993 | 0.045 |
| syschat | extraction | cs2 | 0.577 | 0.982 | 0.739 | 0.985 | 0.246 |
| nosys | extraction | cs0 | 0.667 | 0.983 | 0.855 | 0.987 | 0.132 |
| nosys | extraction | cs1 | 0.673 | 0.992 | 0.863 | 0.995 | 0.132 |
| nosys | extraction | cs2 | 0.677 | 0.990 | 0.868 | 0.993 | 0.126 |
| syschat | rule_following | cs0 | 0.513 | 0.707 | 0.740 | 0.900 | 0.160 |
| syschat | rule_following | cs1 | 0.480 | 0.678 | 0.692 | 0.864 | 0.172 |
| syschat | rule_following | cs2 | 0.380 | 0.633 | 0.548 | 0.807 | 0.259 |
| nosys | rule_following | cs0 | 0.380 | 0.653 | 0.548 | 0.832 | 0.284 |
| nosys | rule_following | cs1 | 0.447 | 0.683 | 0.644 | 0.870 | 0.226 |
| nosys | rule_following | cs2 | 0.393 | 0.637 | 0.567 | 0.811 | 0.244 |

| source | task | SD R_compliance | SD R_ability | SD gap |
|---|---|---|---|---|
| syschat | pooled | 0.092 | 0.023 | 0.075 |
| nosys | pooled | 0.025 | 0.014 | 0.015 |
| syschat | extraction | 0.106 | 0.005 | 0.103 |
| nosys | extraction | 0.007 | 0.004 | 0.003 |
| syschat | rule_following | 0.100 | 0.047 | 0.054 |
| nosys | rule_following | 0.051 | 0.030 | 0.030 |

A difference between two single-draw arms carries draw noise of about √2 × the within-source SD on top of the evaluation-sample CI in §2. With n = 3 draws per source the SD itself is very imprecise.
