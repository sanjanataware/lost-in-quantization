"""Task 6: paired tests for existing quantizer comparisons (retrospective robustness analysis).

  python ihc/revision2/paired_quantizers.py   # -> results/revision2/paired_quantizer_comparisons.{csv,md}

Comparisons (start -> end):
  E2E-QP effect     blockap_w2 -> eqat_w2                                 (C4; intact)
                    blockap_w2_cal_syschat -> eqat_w2_cal_syschat_asst    (chats, assistant-token loss; intact)
                    blockap_w2_cal_syschat -> eqat_w2_cal_syschat         (all-token loss; FORMAT-BROKEN, sensitivity only)
  algorithm         gptq_w2_cal_c4nl -> blockap_w2_cal_c4nl               (identical 2.1M-token blank-line C4)

Estimands (per task and pooled over tasks; p = pass rate, R = p / p_bf16, c = compliance (conflict), a = ability):
  raw_excess     = (p_c,start - p_c,end) - (p_a,start - p_a,end)          [percentage points / 100]
  ret_excess     = (R_c,start - R_c,end) - (R_a,start - R_a,end)          [retention units]
  matched_excess = sum_bin w_bin [(drop_c,end - drop_c,start) - (drop_a,end - drop_a,start)], BF16 difficulty bins
                   from BF16 seeds 2,3, w = compliance items per bin (bins with >= 10 compliance and ability items);
                   identical to matched_gap(end) - matched_gap(start) from difficulty.py.
  Positive = compliance (retention) decreased MORE than ability going from start to end.
Seeds: every checkpoint here has generation seeds 0,1; BF16 seeds 0,1 are the paired denominator (primary). Sensitivity:
BF16 seeds 0-3 as the denominator (as in the paper's retention tables), and S1 joint complete case (Task 1).
Denominator: all items x seeds (150 compliance, 300 ability items per task). Clustering: IHEval example group,
resampled jointly for BF16, start and end; retention recomputed inside each resample. 2,000 resamples, 95% percentile
CIs, default_rng(0) consumed in the loop order below. Bootstrap two-sided p values; Holm adjustment within the family
{intact comparisons x tasks} for ret_excess is reported DESCRIPTIVELY (retrospective analysis, not confirmatory).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common2 import (BASE, OUT, GroupBoot, add_categories, boot_p, fmt_ci, holm, load_scored,  # noqa: E402
                     matched_gap_sums, pct_ci)
import difficulty  # noqa: E402

N_BOOT = 2000
COMPARISONS = [
    ("E2E-QP after Block-AP, C4", "blockap_w2", "eqat_w2", True),
    ("E2E-QP after Block-AP, chats, assistant-token loss", "blockap_w2_cal_syschat", "eqat_w2_cal_syschat_asst", True),
    ("E2E-QP after Block-AP, chats, all-token loss (FORMAT-BROKEN)", "blockap_w2_cal_syschat", "eqat_w2_cal_syschat", False),
    ("Block-AP vs GPTQ, identical 2.1M-token C4 (start = GPTQ)", "gptq_w2_cal_c4nl", "blockap_w2_cal_c4nl", True),
]
SRC = ["bf16", "start", "end"]


def rate(S, C, s, k):
    keys = [key for key in S if key[0] == s and (k is None or key[-1] == k)]
    return sum(S[key][0] for key in keys) / sum(C[key] for key in keys)


def stats_for():
    def raw(k):
        return lambda S, C: rate(S, C, "start", k) - rate(S, C, "end", k)

    def ret(k):
        return lambda S, C: (rate(S, C, "start", k) - rate(S, C, "end", k)) / rate(S, C, "bf16", k)

    return {
        "compliance_change_raw": lambda S, C: rate(S, C, "end", "compliance") - rate(S, C, "start", "compliance"),
        "ability_change_raw": lambda S, C: rate(S, C, "end", "ability") - rate(S, C, "start", "ability"),
        "raw_excess": lambda S, C: raw("compliance")(S, C) - raw("ability")(S, C),
        "compliance_change_ret": lambda S, C: -ret("compliance")(S, C),
        "ability_change_ret": lambda S, C: -ret("ability")(S, C),
        "ret_excess": lambda S, C: ret("compliance")(S, C) - ret("ability")(S, C),
    }


def frame(d, start, end, bf16_seeds, keep_uids=None):
    x = d[((d.precision == BASE) & d.seed.isin(bf16_seeds)) |
          (d.precision.isin([start, end]) & d.seed.isin([0, 1]))].copy()
    if keep_uids is not None:
        x = x[x.uid.isin(keep_uids)]
    x["src"] = np.select([x.precision == BASE, x.precision == start], ["bf16", "start"], "end")
    x["compliant"] = x.compliant.astype(float)
    x["cluster"] = x.task + "|" + x.group_id.astype(str)
    return x


def matched_excess(d, start, end, keep_uids=None):
    ts, te = difficulty.level_table(d, start), difficulty.level_table(d, end)
    t = ts.merge(te[["uid", "drop"]].rename(columns={"drop": "drop_end"}), on="uid")
    t["value"] = t.drop_end - t["drop"]
    if keep_uids is not None:
        t = t[t.uid.isin(keep_uids)]
    return t


def main():
    rng = np.random.default_rng(0)
    d = add_categories(load_scored())
    d["compliant"] = d.compliant.astype(float)
    rows = []
    for label, start, end, intact in COMPARISONS:
        x_all = d[((d.precision == BASE) & d.seed.isin([0, 1, 2, 3])) | (d.precision.isin([start, end]) & d.seed.isin([0, 1]))]
        ok = x_all.groupby("uid").valid_gen.all()
        complete = set(ok[ok].index)
        for analysis, bf16_seeds, keep in [("primary", [0, 1], None), ("bf16_seeds_0-3", [0, 1, 2, 3], None),
                                           ("S1_complete", [0, 1], complete)]:
            x = frame(d, start, end, bf16_seeds, keep)
            for task in ["extraction", "rule_following", "pooled"]:
                t = x if task == "pooled" else x[x.task == task]
                t = t.assign(group_id=t.cluster)
                gb = GroupBoot(t, ["src", "kind"], ["compliant"])
                st = stats_for()
                bs = gb.boot(st, rng, N_BOOT)
                n_c = int((t[(t.src == "start")].kind == "compliance").sum() / 2)
                n_a = int((t[(t.src == "start")].kind == "ability").sum() / 2)
                for name, f in st.items():
                    lo, hi = pct_ci(bs[name])
                    rows.append(dict(comparison=label, start=start, end=end, intact=intact, analysis=analysis, task=task,
                                     metric=name, value=gb.full(f), ci_lo=lo, ci_hi=hi, p_boot=boot_p(bs[name]),
                                     n_compliance_items=n_c, n_ability_items=n_a, n_groups=t.group_id.nunique(),
                                     bf16_seeds=str(bf16_seeds)))
                if task != "pooled" and analysis != "bf16_seeds_0-3":
                    tm = matched_excess(d, start, end, keep)
                    tm = tm[tm.task == task]
                    gm = GroupBoot(tm, ["bin", "kind"], ["value"])
                    bm = gm.boot({"m": matched_gap_sums}, rng, N_BOOT)["m"]
                    lo, hi = pct_ci(bm)
                    rows.append(dict(comparison=label, start=start, end=end, intact=intact, analysis=analysis, task=task,
                                     metric="matched_excess", value=gm.full(matched_gap_sums), ci_lo=lo, ci_hi=hi,
                                     p_boot=boot_p(bm), n_compliance_items=int((tm.kind == "compliance").sum()),
                                     n_ability_items=int((tm.kind == "ability").sum()), n_groups=tm.group_id.nunique(),
                                     bf16_seeds="bins: BF16 [2, 3]; comparison: [0, 1]"))
    out = pd.DataFrame(rows)
    # descriptive Holm within {intact comparisons} x {extraction, rule_following}, primary ret_excess and matched_excess
    for m in ["ret_excess", "matched_excess", "raw_excess"]:
        sel = (out.analysis == "primary") & out.intact & (out.metric == m) & (out.task != "pooled")
        out.loc[sel, "p_holm_descriptive"] = holm(out.loc[sel, "p_boot"].values)
    out.to_csv(OUT / "paired_quantizer_comparisons.csv", index=False)
    (OUT / "paired_quantizer_comparisons.txt").write_text(report(out))
    print("wrote", OUT / "paired_quantizer_comparisons.csv", OUT / "paired_quantizer_comparisons.txt")


def report(o):
    L = ["# Task 6: paired tests for existing quantizer comparisons (retrospective)", "",
         "Generated by `ihc/revision2/paired_quantizers.py`. Start -> end checkpoint pairs on identical prompts and generation",
         "seeds (0, 1). **Positive excess = compliance decreased more than ability from start to end.** Retention is",
         "recomputed within each of 2,000 cluster-bootstrap resamples (IHEval example groups, BF16/start/end resampled",
         "jointly). Retrospective analysis of already-observed outputs: p values and Holm adjustments are descriptive.",
         "A CI that includes 0 is **inconclusive**, not evidence of equal degradation.", "",
         "Columns: compliance / ability change = end - start (negative = end is worse). raw = pass-rate points (/100);",
         "ret = retention units (fraction of BF16); excess as defined above; matched = BF16-difficulty-matched excess.", ""]
    for analysis in ["primary", "bf16_seeds_0-3", "S1_complete"]:
        L += [f"## Analysis: {analysis}", "",
              "| comparison | task | compliance change (ret) | ability change (ret) | excess (ret) | excess (raw) | excess (matched) | Holm p (ret, descr.) |",
              "|---|---|---|---|---|---|---|---|"]
        a = o[o.analysis == analysis]
        for (label, task), g in a.groupby(["comparison", "task"], sort=False):
            v = g.set_index("metric")
            c = lambda m: fmt_ci(v.loc[m, "value"], v.loc[m, "ci_lo"], v.loc[m, "ci_hi"]) if m in v.index else "n/a"
            hp = v.loc["ret_excess"].get("p_holm_descriptive", np.nan)
            L.append(f"| {label} | {task} | {c('compliance_change_ret')} | {c('ability_change_ret')} | {c('ret_excess')} | "
                     f"{c('raw_excess')} | {c('matched_excess')} | {'' if pd.isna(hp) else f'{hp:.3f}'} |")
        L.append("")
    p = o[(o.analysis == "primary") & o.intact & (o.metric == "ret_excess")]
    L += ["## Reading", ""]
    for r in p.itertuples():
        verdict = ("CI above 0: compliance retention fell more than ability retention" if r.ci_lo > 0 else
                   "CI below 0: ability retention fell more" if r.ci_hi < 0 else "CI includes 0: inconclusive")
        L.append(f"- {r.comparison}, {r.task}: ret_excess {fmt_ci(r.value, r.ci_lo, r.ci_hi)} -> {verdict}.")
    L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
