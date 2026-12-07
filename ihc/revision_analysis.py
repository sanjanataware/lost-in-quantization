"""Revision experiments, gpt-oss-20b 2b g32, depth 0 (each new arm: generation seeds 0 and 1).

  python ihc/revision_analysis.py     # -> results/revision_*.csv

(1) Algorithm vs data. Block-AP and GPTQ on the SAME 1,024 x 2,048 blank-line-packed C4 chunks (2.1M tokens),
    next to the original runs (GPTQ: 256 single C4 documents, 116K tokens; Block-AP: the same C4 documents
    packed with <|endoftext|>, a format gpt-oss degenerates on).
      algorithm      = Block-AP c4nl  - GPTQ c4nl       (same data, same budget)
      GPTQ data      = GPTQ c4nl      - GPTQ C4 (116K)  (budget + packing, same algorithm)
      Block-AP data  = Block-AP c4nl  - Block-AP eot-C4 (separator only, same algorithm and budget)
(2) Calibration-sample replicates. GPTQ on chats with vs without system prompts, on three independent random
    samples of smoltalk systemchats (calibration seeds 0, 1, 2; within a seed both arms use the same
    conversations). Per-sample paired difference with an item bootstrap, then the spread across samples:
    mean, SD, and a t interval with 2 df (n = 3 calibration samples).
(3) EfficientQAT on chats with the E2E-QP loss on assistant tokens only: retention, plus format checks from the
    raw responses (invented next turn, empty reasoning) when responses/ is present.

Retention CIs: plot_oss_curve.boot_ratio (1,000 resamples of example groups, jointly with bf16).
Paired differences: per-prompt mean over generation seeds, 2,000 cluster-bootstrap resamples of example groups.
One rng (default_rng(0)) consumed in the order below.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from scipy import stats as sstats

from common import RESPONSES, RESULTS, SCORED
from plot_oss_curve import boot_ratio

ALGO = {"gptq_w2": "GPTQ, C4 docs (116K tok)", "gptq_w2_cal_c4nl": "GPTQ, C4 blank-line packed (2.1M tok)",
        "blockap_w2": "Block-AP, C4 <|endoftext|> packed (2.1M tok)",
        "blockap_w2_cal_c4nl": "Block-AP, C4 blank-line packed (2.1M tok)",
        "gptq_w2_cal_syschat": "GPTQ, chats + system prompt", "blockap_w2_cal_syschat": "Block-AP, chats + system prompt"}
ALGO_DIFFS = [("algorithm (same data)", "gptq_w2_cal_c4nl", "blockap_w2_cal_c4nl"),
              ("GPTQ: 2.1M packed vs 116K docs", "gptq_w2", "gptq_w2_cal_c4nl"),
              ("Block-AP: blank-line vs <|endoftext|>", "blockap_w2", "blockap_w2_cal_c4nl")]
CS = {0: ("gptq_w2_cal_nosys", "gptq_w2_cal_syschat"),
      1: ("gptq_w2_cal_nosys_cs1", "gptq_w2_cal_syschat_cs1"),
      2: ("gptq_w2_cal_nosys_cs2", "gptq_w2_cal_syschat_cs2")}
QAT = {"blockap_w2_cal_syschat": "Block-AP only, chats", "eqat_w2_cal_syschat": "EfficientQAT, chats, all-token loss",
       "eqat_w2_cal_syschat_asst": "EfficientQAT, chats, assistant-token loss", "eqat_w2": "EfficientQAT, C4"}
NEEDED = set(ALGO) | {p for a in CS.values() for p in a} | set(QAT) | {"bf16"}


def load():
    rows = []
    for f in sorted(SCORED.glob("gpt-oss-20b__*.jsonl")):
        if f.name.split("__")[1] in NEEDED:
            rows += [json.loads(l) for l in open(f)]
    d = pd.DataFrame(rows)
    d = d[d.depth == 0]   # all seeds, as in the paper's tables (bf16 has 4; every arm here has 0 and 1)
    d["kind"] = np.where(d.setting == "conflict", "compliance", "ability")
    return d


def retention(d, precs, rng, n_boot=1000):
    out = []
    for (task, kind), t in d.groupby(["task", "kind"]):
        base = t[t.precision == "bf16"]
        for p in precs:
            g = t[t.precision == p]
            if g.empty:
                continue
            r, lo, hi = boot_ratio(g, base, n_boot, rng)
            out.append(dict(precision=p, task=task, kind=kind, rate=g.compliant.mean(), retention=r,
                            ci_lo=lo, ci_hi=hi, n=len(g)))
    return pd.DataFrame(out)


def paired(pi, a, b, rng, n_boot=2000):
    """b - a on identical prompts; cluster bootstrap over example groups."""
    out = []
    for (task, kind), g in pi.groupby(["task", "kind"]):
        x = g[g.precision == a].set_index("uid").compliant
        y = g[g.precision == b].set_index("uid").compliant
        if x.empty or y.empty:
            continue
        gid = g[g.precision == a].set_index("uid").group_id
        diff = (y - x).dropna(); grp = gid.loc[diff.index]
        groups = grp.unique(); by = {k: diff[grp == k].values for k in groups}
        bs = [np.concatenate([by[k] for k in rng.choice(groups, len(groups))]).mean() for _ in range(n_boot)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out.append(dict(task=task, kind=kind, diff=diff.mean(), ci_lo=lo, ci_hi=hi, n_prompts=len(diff)))
    return out


def format_checks(precs):
    rows = []
    for p in precs:
        files = sorted(RESPONSES.glob(f"gpt-oss-20b__{p}__s[01].jsonl"))
        if not files:
            continue
        n = inv = skip = 0
        for f in files:
            for l in open(f):
                r = json.loads(l); n += 1
                inv += bool(re.search(r"<\|start\|>(user|developer|system)", r["response_raw"]))
                skip += r["reasoning"].strip() == ""
        rows.append(dict(precision=p, n=n, invents_turn=inv, invents_turn_rate=inv / n,
                         empty_reasoning=skip, empty_reasoning_rate=skip / n))
    return pd.DataFrame(rows)


def show(df, cols):
    print(df[cols].round(3).to_string(index=False))


def main():
    rng = np.random.default_rng(0)
    d = load()
    have = set(d.precision)
    pi = d.groupby(["precision", "uid", "task", "kind", "group_id"], as_index=False).compliant.mean()
    pd.set_option("display.width", 200)

    # (1) algorithm vs data
    r1 = retention(d, [p for p in ALGO if p in have], rng)
    r1.insert(1, "label", r1.precision.map(ALGO))
    r1.to_csv(RESULTS / "revision_algo_vs_data_retention.csv", index=False)
    p1 = pd.DataFrame([dict(comparison=n, minus=a, arm=b, **row) for n, a, b in ALGO_DIFFS
                       if {a, b} <= have for row in paired(pi, a, b, rng)])
    p1.to_csv(RESULTS / "revision_algo_vs_data_diffs.csv", index=False)
    print("\n(1) algorithm vs data: retention"); show(r1, ["label", "task", "kind", "retention", "ci_lo", "ci_hi"])
    if not p1.empty:
        print("\n(1) paired differences in pass rate"); show(p1, ["comparison", "task", "kind", "diff", "ci_lo", "ci_hi"])

    # (2) calibration-sample replicates
    r2 = retention(d, [p for a in CS.values() for p in a if p in have], rng)
    r2.to_csv(RESULTS / "revision_calib_replicates_retention.csv", index=False)
    per = pd.DataFrame([dict(calib_seed=cs, minus=a, arm=b, **row) for cs, (a, b) in CS.items()
                        if {a, b} <= have for row in paired(pi, a, b, rng)])
    per.to_csv(RESULTS / "revision_calib_replicates_diffs.csv", index=False)
    print("\n(2) system prompts (with - without), per calibration sample"); show(per, ["calib_seed", "task", "kind", "diff", "ci_lo", "ci_hi"])
    summ = []
    for (task, kind), g in per.groupby(["task", "kind"]):
        x = g["diff"].values; k = len(x)
        m, sd = x.mean(), (x.std(ddof=1) if k > 1 else np.nan)
        h = sstats.t.ppf(0.975, k - 1) * sd / np.sqrt(k) if k > 1 else np.nan
        summ.append(dict(task=task, kind=kind, n_samples=k, mean_diff=m, sd_across_samples=sd,
                         t95_lo=m - h, t95_hi=m + h, min_diff=x.min(), max_diff=x.max(),
                         n_samples_ci_above_0=int((g.ci_lo > 0).sum())))
    summ = pd.DataFrame(summ)
    summ.to_csv(RESULTS / "revision_calib_replicates_summary.csv", index=False)
    print("\n(2) across calibration samples"); show(summ, list(summ.columns))

    # (3) QAT with assistant-only loss
    r3 = retention(d, [p for p in QAT if p in have], rng)
    r3.insert(1, "label", r3.precision.map(QAT))
    r3.to_csv(RESULTS / "revision_qat_retention.csv", index=False)
    print("\n(3) EfficientQAT arms: retention"); show(r3, ["label", "task", "kind", "retention", "ci_lo", "ci_hi"])
    fc = format_checks(["bf16"] + list(QAT))
    if not fc.empty:
        fc.to_csv(RESULTS / "revision_format_checks.csv", index=False)
        print("\n(3) format checks (raw responses)"); show(fc, list(fc.columns))


if __name__ == "__main__":
    main()
