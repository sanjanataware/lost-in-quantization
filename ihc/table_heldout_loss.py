"""Table "held-out loss does not predict IHEval" and the loss-vs-compliance rank correlations (§3.6).

  python ihc/table_heldout_loss.py      # -> results/heldout_loss_table.csv, results/heldout_loss_correlations.csv

Loss values come from results/heldout_ce.json (recorded output of
`modal run ihc/quantize_oss_modal.py --ce <checkpoint paths>`, which needs the checkpoints and a GPU;
the curves run of the assistant-only arm is the one exception, see the note in that file).
Retention (unrounded point estimates) comes from results/oss_curve.csv, falling back to the revision CSVs
for checkpoints added later; the point estimate is the same formula in every file (pass rate / bf16 pass rate).
C4 loss = blank-line-separated C4 ("c4nl"). The <|endoftext|>-joined value ("c4") is printed for
reference only: gpt-oss degenerates after a mid-sequence <|endoftext|>, so it is not a valid measurement.

Correlations: Spearman rho (average ranks for ties) of chat loss and C4 loss against extraction- and
rule-following-compliance retention, over the intact 2-bit checkpoints (bf16 and the format-broken
all-token EfficientQAT chat run excluded). Subsets: all 10; the 8 without EfficientQAT; and those 8 without
GPTQ C4 2.1M (sensitivity). Two-sided permutation p: 20,000 permutations of the retention vector,
p = (1 + #{|rho*| >= |rho|}) / (1 + 20,000); one rng, default_rng(0), consumed in the loop order below.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import RESULTS

ROWS = [  # label, checkpoint, precision tag in the retention CSVs
    ("bf16", "gpt-oss-20b-bf16", "bf16"),
    ("RTN", "gpt-oss-20b-rtn-w2-g32", "rtn_w2"),
    ("GPTQ, C4", "gpt-oss-20b-gptq-w2-g32", "gptq_w2"),
    ("GPTQ, chats + system prompt", "gpt-oss-20b-gptq-w2-g32-cal-syschat", "gptq_w2_cal_syschat"),
    ("GPTQ, chats, no system prompt", "gpt-oss-20b-gptq-w2-g32-cal-chat_nosys", "gptq_w2_cal_nosys"),
    ("Block-AP only, C4", "gpt-oss-20b-blockap-w2-g32-cal-c4", "blockap_w2"),
    ("Block-AP only, chats + system prompt", "gpt-oss-20b-blockap-w2-g32-cal-syschat", "blockap_w2_cal_syschat"),
    ("GPTQ, C4 blank-line packed, 2.1M tokens", "gpt-oss-20b-gptq-w2-g32-cal-c4nl", "gptq_w2_cal_c4nl"),
    ("Block-AP only, C4 blank-line packed", "gpt-oss-20b-blockap-w2-g32-cal-c4nl", "blockap_w2_cal_c4nl"),
    ("EfficientQAT, C4", "gpt-oss-20b-eqat-w2-g32-cal-c4", "eqat_w2"),
    ("EfficientQAT, chats + system prompt", "gpt-oss-20b-eqat-w2-g32-cal-syschat", "eqat_w2_cal_syschat"),
    ("EfficientQAT, chats, assistant-token loss", "gpt-oss-20b-eqat-w2-g32-cal-syschat-asst", "eqat_w2_cal_syschat_asst"),
]
EXCLUDE = {"bf16", "eqat_w2_cal_syschat"}            # baseline; broken chat format
EQAT = {"eqat_w2", "eqat_w2_cal_syschat_asst"}
SUBSETS = [("all 10", set()), ("8, no EfficientQAT", EQAT), ("7, no EfficientQAT, no GPTQ C4 2.1M", EQAT | {"gptq_w2_cal_c4nl"})]
N_PERM = 20000


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)                 # average ranks for ties
    return float(np.corrcoef(rx, ry)[0, 1])


def perm_p(x, y, rho, rng):
    ry = rankdata(y)
    rx = rankdata(x)
    hits = sum(abs(np.corrcoef(rx, rng.permutation(ry))[0, 1]) >= abs(rho) - 1e-12 for _ in range(N_PERM))
    return (1 + hits) / (1 + N_PERM)


def retention_table():
    cur = pd.concat([pd.read_csv(RESULTS / f) for f in ("oss_curve.csv", "revision_algo_vs_data_retention.csv",
                                                       "revision_qat_retention.csv") if (RESULTS / f).exists()])
    comp = cur[cur.kind.str.startswith("compliance")].drop_duplicates(["task", "precision"])
    return comp.pivot(index="precision", columns="task", values="retention")


def main():
    ce = json.load(open(RESULTS / "heldout_ce.json"))["results"]
    ret = retention_table()
    out = []
    for label, ck, prec in ROWS:
        c = ce[f"/ckpt/{ck}"]
        r = (1.0, 1.0) if prec == "bf16" else (ret.extraction.get(prec, np.nan), ret.rule_following.get(prec, np.nan))
        out.append(dict(checkpoint=label, precision=prec, chats_loss=c["syschat"], c4_loss=c["c4nl"],
                        c4_eot_joined_loss_invalid=c["c4"], ext_compliance_retention=r[0],
                        rf_compliance_retention=r[1]))
    o = pd.DataFrame(out)
    o.to_csv(RESULTS / "heldout_loss_table.csv", index=False)
    print(o.drop(columns="precision").round(3).to_string(index=False))
    print("wrote", RESULTS / "heldout_loss_table.csv")

    rng = np.random.default_rng(0)
    base = o[~o.precision.isin(EXCLUDE)]
    assert len(base) == 10, len(base)
    corr = []
    for name, drop in SUBSETS:
        s = base[~base.precision.isin(drop)]
        for loss in ("chats_loss", "c4_loss"):
            for meas in ("ext_compliance_retention", "rf_compliance_retention"):
                rho = spearman(s[loss], s[meas])
                corr.append(dict(subset=name, n=len(s), loss=loss, measure=meas, spearman_rho=rho,
                                 perm_p_two_sided=perm_p(s[loss].values, s[meas].values, rho, rng)))
    c = pd.DataFrame(corr)
    c.to_csv(RESULTS / "heldout_loss_correlations.csv", index=False)
    print(c.round(3).to_string(index=False))
    print("wrote", RESULTS / "heldout_loss_correlations.csv")


if __name__ == "__main__":
    main()
