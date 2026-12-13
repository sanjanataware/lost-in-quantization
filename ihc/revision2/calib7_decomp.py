"""Task 7 follow-up (user request, 2026-12-10; descriptive, no new runs): absolute pass rates behind the retention gaps,
and the two sources of uncertainty kept apart.

  python ihc/revision2/calib7_decomp.py   # -> results/revision2/calib7_decomp.csv, calib7_decomp.txt

1. Absolute rates per arm x task (extraction, rule_following, pooled): compliance (conflict pass rate) and ability
   (non-conflict pass rate), BF16 and every Task 7 arm, generation seeds 0-1, with each retention value.
2. Matched (r2t7_syschat) minus shuffled (r2t7_syschat_shuf): differences in absolute compliance, absolute ability,
   R_compliance and R_ability. EVALUATION-SAMPLE uncertainty = cluster bootstrap over IHEval groups (task|group_id),
   both arms and BF16 resampled jointly, B = 2,000, default_rng(0). This CI is conditional on the single calibration
   draw (cs0) of each arm; it says nothing about calibration-draw variability.
3. CALIBRATION-DRAW uncertainty, estimated from the published GPTQ 2b/g32 replicates that differ ONLY in the calibration
   draw (cs0, cs1, cs2) for the syschat and nosys sources (scored/, original checkpoints, published BF16 denominator):
   per-draw R_compliance, R_ability and gap, their across-draw SD (n = 3 per source, so a rough estimate), and the SD
   expected for a difference between two independent single-draw arms (sqrt(2) x pooled within-source SD).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calib7_analysis as c7  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/revision2"
B = 2000
TASKS = ["pooled", "extraction", "rule_following"]


def rates(x):
    c = x[x.setting == "conflict"].ok.mean()
    a = x[x.setting != "conflict"].ok.mean()
    return c, a


def sub(d, task):
    return d if task == "pooled" else d[d.task == task]


def published():
    rows = []
    for f in sorted((ROOT / "scored").glob("gpt-oss-20b__*__s[01].jsonl")):
        prec = f.name.split("__")[1]
        if prec != "bf16" and not prec.startswith(("gptq_w2_cal_syschat", "gptq_w2_cal_nosys")):
            continue
        for l in open(f):
            r = json.loads(l)
            if r["depth"] != 0:
                continue
            rows.append(dict(precision=prec, task=r["task"], setting=r["setting"], ok=float(r["compliant"])))
    return pd.DataFrame(rows)


def main():
    d = c7.load()
    d["ok"] = d.compliant.astype(float)
    arms = ["bf16"] + c7.ARMS
    L, rows = [], []
    for task in TASKS:
        bc, ba = rates(sub(d[d.precision == "bf16"], task))
        for a in arms:
            c, ab = rates(sub(d[d.precision == a], task))
            rows.append(dict(part="levels", arm=a, task=task, compliance=c, ability=ab, R_compliance=c / bc,
                             R_ability=ab / ba, gap=ab / ba - c / bc))
    # matched - shuffled, evaluation-sample bootstrap
    keep = d[d.precision.isin(["bf16", "r2t7_syschat", "r2t7_syschat_shuf"])].reset_index(drop=True)
    rng = np.random.default_rng(0)
    groups = np.array(sorted(keep.group_id.unique()))  # group_id is already task|group (calib7_analysis.load)
    by = {g: keep.index[keep.group_id == g].to_numpy() for g in groups}

    def diffs(x):
        out = []
        for task in TASKS:
            xx = sub(x, task)
            bc, ba = rates(xx[xx.precision == "bf16"])
            mc, ma = rates(xx[xx.precision == "r2t7_syschat"])
            sc, sa = rates(xx[xx.precision == "r2t7_syschat_shuf"])
            out += [mc - sc, ma - sa, mc / bc - sc / bc, ma / ba - sa / ba]
        return np.array(out)
    point = diffs(keep)
    boot = np.empty((B, len(point)))
    for b in range(B):
        pick = rng.choice(groups, len(groups))
        boot[b] = diffs(keep.loc[np.concatenate([by[g] for g in pick])])
    names = ["d_compliance", "d_ability", "d_R_compliance", "d_R_ability"]
    k = 0
    for task in TASKS:
        for n in names:
            lo, hi = np.nanpercentile(boot[:, k], [2.5, 97.5])
            rows.append(dict(part="matched_minus_shuffled", task=task, metric=n, value=point[k], ci_lo=lo, ci_hi=hi))
            k += 1
    # calibration-draw spread from published replicates
    p = published()
    for task in TASKS:
        pb = sub(p[p.precision == "bf16"], task)
        bc, ba = rates(pb)
        for src in ("syschat", "nosys"):
            vals = []
            for cs, tag in ((0, f"gptq_w2_cal_{src}"), (1, f"gptq_w2_cal_{src}_cs1"), (2, f"gptq_w2_cal_{src}_cs2")):
                c, a = rates(sub(p[p.precision == tag], task))
                vals.append((c / bc, a / ba, a / ba - c / bc))
                rows.append(dict(part="published_draws", arm=src, draw=cs, task=task, compliance=c, ability=a,
                                 R_compliance=c / bc, R_ability=a / ba, gap=a / ba - c / bc))
            v = np.array(vals)
            rows.append(dict(part="draw_sd", arm=src, task=task, R_compliance=v[:, 0].std(ddof=1),
                             R_ability=v[:, 1].std(ddof=1), gap=v[:, 2].std(ddof=1)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "calib7_decomp.csv", index=False)
    write_md(df)


def write_md(df):
    f = lambda v: "" if pd.isna(v) else f"{v:.3f}"  # noqa: E731
    L = ["# Task 7 follow-up: absolute rates and the two kinds of uncertainty (descriptive; no new runs)", "",
         "Source: `ihc/revision2/calib7_decomp.py` on the committed Task 7 scored rows (generation seeds 0-1, 900 depth-0 "
         "items) and the published calibration-replicate scored rows. Compliance = conflict pass rate; ability = "
         "non-conflict pass rate; R = arm / BF16.", "",
         "## 1. Absolute pass rates and retention", ""]
    lv = df[df.part == "levels"]
    for task in TASKS:
        L += [f"### {task}", "", "| arm | compliance | ability | R_compliance | R_ability | gap |", "|---|---|---|---|---|---|"]
        for _, r in lv[lv.task == task].iterrows():
            L.append(f"| {r.arm} | {f(r.compliance)} | {f(r.ability)} | {f(r.R_compliance)} | {f(r.R_ability)} | {f(r.gap)} |")
        L.append("")
    L += ["## 2. Matched (r2t7_syschat) − shuffled (r2t7_syschat_shuf): evaluation-sample uncertainty only", "",
          "95% cluster-bootstrap CI over IHEval groups (B = 2,000, default_rng(0)), conditional on the one calibration "
          "draw per arm.", "", "| task | Δ compliance | Δ ability | Δ R_compliance | Δ R_ability |", "|---|---|---|---|---|"]
    mm = df[df.part == "matched_minus_shuffled"]
    for task in TASKS:
        cells = []
        for n in ["d_compliance", "d_ability", "d_R_compliance", "d_R_ability"]:
            r = mm[(mm.task == task) & (mm.metric == n)].iloc[0]
            cells.append(f"{r.value:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]")
        L.append(f"| {task} | " + " | ".join(cells) + " |")
    L += ["", "## 3. Calibration-draw uncertainty (published GPTQ 2b/g32 replicates cs0–cs2; n = 3 per source)", "",
          "| source | task | draw | compliance | ability | R_compliance | R_ability | gap |", "|---|---|---|---|---|---|---|---|"]
    pd_ = df[df.part == "published_draws"]
    for _, r in pd_.iterrows():
        L.append(f"| {r.arm} | {r.task} | cs{int(r.draw)} | {f(r.compliance)} | {f(r.ability)} | {f(r.R_compliance)} | "
                 f"{f(r.R_ability)} | {f(r.gap)} |")
    L += ["", "| source | task | SD R_compliance | SD R_ability | SD gap |", "|---|---|---|---|---|"]
    for _, r in df[df.part == "draw_sd"].iterrows():
        L.append(f"| {r.arm} | {r.task} | {f(r.R_compliance)} | {f(r.R_ability)} | {f(r.gap)} |")
    L += ["", "A difference between two single-draw arms carries draw noise of about √2 × the within-source SD on top of "
          "the evaluation-sample CI in §2. With n = 3 draws per source the SD itself is very imprecise.", ""]
    (OUT / "calib7_decomp.txt").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
