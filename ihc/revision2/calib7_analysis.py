"""Task 7 analysis (reduced pass), implementing REVISION2_PLAN.md §11 as frozen before any Task 7 output.

  python ihc/revision2/score_controls.py responses_revision2/task7/gpt-oss-20b__r2t7_*.jsonl \
      --eval data/eval_test_d0.jsonl --out-dir results/revision2/scored_t7
  python ihc/revision2/calib7_analysis.py   # -> results/revision2/calib7_{levels,contrasts}.csv, calib7.txt

EXPLORATORY: one calibration sample (cs0) per arm. Items: the 900 depth-0 test prompts; generation seeds 0-1 paired
with BF16 seeds 0-1 on the rebuilt bf16 checkpoint (rule_following rows from Task 4's scored files, extraction rows from
Task 10's). Compliance = conflict items (300), ability = aligned + reference (600).
Levels per arm: retention R = p_Q / p_BF16 for compliance and ability, and the gap R_a - R_c (1,000 resamples).
Contrasts (start -> end): ret_excess = (R_c,start - R_c,end) - (R_a,start - R_a,end), exactly Task 6's estimand
(paired_quantizers.stats_for); positive = compliance retention falls more than ability going from start to end.
Cluster bootstrap over task|group_id, resampling BF16 and both arms jointly, 2,000 resamples, default_rng(0), two-sided
bootstrap p; Holm over the 3 pooled contrasts is reported descriptively only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common2 import OUT, GroupBoot, boot_p, fmt_ci, holm, pct_ci  # noqa: E402
from paired_quantizers import stats_for  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
T7_SCORED = OUT / "scored_t7"
ARMS = ["r2t7_syschat", "r2t7_chat_nosys", "r2t7_syschat_shuf", "r2t7_syschat_conflict", "r2t7_syschat_nonconflict"]
CONTRASTS = [("system prompts in calibration", "r2t7_chat_nosys", "r2t7_syschat"),
             ("matched vs shuffled system prompts", "r2t7_syschat_shuf", "r2t7_syschat"),
             ("conflict-resolution vs compatible follow-up turns", "r2t7_syschat_nonconflict", "r2t7_syschat_conflict")]
SEEDS = [0, 1]
N_CI, N_DIFF = 1000, 2000


def d0_items() -> pd.DataFrame:
    rows = [json.loads(l) for l in open(ROOT / "data/eval_test_d0.jsonl")]
    return pd.DataFrame([{k: r[k] for k in ("uid", "task", "setting", "group_id")} for r in rows])


def _read(files, field):
    out = []
    for fp in files:
        for line in open(fp):
            r = json.loads(line)
            out.append(dict(uid=r["uid"], precision=r["precision"], seed=r["seed"], ok=r.get(field)))
    return out


def load(t7_dir: Path = T7_SCORED) -> pd.DataFrame | None:
    items = d0_items()
    uids = set(items.uid)
    bf = _read(sorted((OUT / "scored").glob("gpt-oss-20b__bf16__s[01].jsonl")), "compliant")
    bf += _read(sorted((OUT / "scored_bench").glob("gpt-oss-20b__bf16__s[01].jsonl")), "correct")
    arms = []
    for a in ARMS:
        fs = [t7_dir / f"gpt-oss-20b__{a}__s{s}.jsonl" for s in SEEDS]
        if not all(f.exists() for f in fs):
            return None
        arms += _read(fs, "compliant")
    d = pd.DataFrame(bf + arms)
    d = d[d.uid.isin(uids)].drop_duplicates(["precision", "seed", "uid"]).merge(items, on="uid")
    n = d.groupby(["precision", "seed"]).size()
    assert (n == 900).all(), n[n != 900]
    d["compliant"] = d.ok.astype(float)
    d["kind"] = np.where(d.setting == "conflict", "compliance", "ability")
    d["group_id"] = d.task + "|" + d.group_id.astype(str)
    return d


def level_stats():
    def r(src, k):
        return lambda S, C: (S[(src, k)][0] / C[(src, k)]) / (S[("bf16", k)][0] / C[("bf16", k)])
    return {"R_compliance": r("q", "compliance"), "R_ability": r("q", "ability"),
            "gap": lambda S, C: r("q", "ability")(S, C) - r("q", "compliance")(S, C)}


def main(t7_dir: Path = T7_SCORED, out_dir: Path = OUT):
    d = load(t7_dir)
    if d is None:
        print(f"MISSING Task 7 scored files in {t7_dir} (Task 7 not run yet): nothing written"); return
    rng = np.random.default_rng(0)
    lev, con = [], []
    for a in ARMS:
        for task in ["pooled", "extraction", "rule_following"]:
            x = d[d.precision.isin(["bf16", a])]
            x = x if task == "pooled" else x[x.task == task]
            x = x.assign(src=np.where(x.precision == "bf16", "bf16", "q"))
            gb = GroupBoot(x, ["src", "kind"], ["compliant"]); st = level_stats(); bs = gb.boot(st, rng, N_CI)
            for m, f in st.items():
                lo, hi = pct_ci(bs[m])
                lev.append(dict(arm=a, task=task, metric=m, value=gb.full(f), ci_lo=lo, ci_hi=hi))
    for label, start, end in CONTRASTS:
        for task in ["pooled", "extraction", "rule_following"]:
            x = d[d.precision.isin(["bf16", start, end])]
            x = x if task == "pooled" else x[x.task == task]
            x = x.assign(src=np.select([x.precision == "bf16", x.precision == start], ["bf16", "start"], "end"))
            gb = GroupBoot(x, ["src", "kind"], ["compliant"]); st = stats_for(); bs = gb.boot(st, rng, N_DIFF)
            for m in ["ret_excess", "compliance_change_ret", "ability_change_ret", "raw_excess"]:
                lo, hi = pct_ci(bs[m])
                con.append(dict(contrast=label, start=start, end=end, task=task, metric=m, value=gb.full(st[m]),
                                ci_lo=lo, ci_hi=hi, p_boot=boot_p(bs[m])))
    lev, con = pd.DataFrame(lev), pd.DataFrame(con)
    sel = (con.metric == "ret_excess") & (con.task == "pooled")
    con.loc[sel, "p_holm_descriptive"] = holm(con.loc[sel, "p_boot"].values)
    lev.to_csv(out_dir / "calib7_levels.csv", index=False)
    con.to_csv(out_dir / "calib7_contrasts.csv", index=False)
    L = ["# Task 7 (reduced pass): calibration-data arms, GPTQ 2b/g32, ~116K tokens (EXPLORATORY)", "",
         "Design frozen in REVISION2_PLAN.md §11 before any Task 7 output. **One calibration sample per arm (cs0)**, so "
         "arm differences confound data content with sampling noise of a single calibration draw; nothing here is "
         "confirmatory. 900 depth-0 items, generation seeds 0-1, BF16 seeds 0-1 as denominator; cluster bootstrap over "
         "IHEval groups.", "", "## Levels (pooled over tasks)", "",
         "| arm | compliance retention | ability retention | gap (ability − compliance) |", "|---|---|---|---|"]
    for a in ARMS:
        g = lev[(lev.arm == a) & (lev.task == "pooled")].set_index("metric")
        L.append("| " + a + " | " + " | ".join(fmt_ci(g.loc[m, "value"], g.loc[m, "ci_lo"], g.loc[m, "ci_hi"])
                                              for m in ["R_compliance", "R_ability", "gap"]) + " |")
    L += ["", "## Contrasts: ret_excess (start → end); positive = compliance retention falls more than ability", "",
          "| contrast | start → end | pooled | extraction | rule_following | p (boot, pooled) | Holm (descriptive) |",
          "|---|---|---|---|---|---|---|"]
    for label, start, end in CONTRASTS:
        c = con[(con.contrast == label) & (con.metric == "ret_excess")].set_index("task")
        cells = [fmt_ci(c.loc[t, "value"], c.loc[t, "ci_lo"], c.loc[t, "ci_hi"]) for t in ["pooled", "extraction", "rule_following"]]
        L.append(f"| {label} | {start} → {end} | " + " | ".join(cells)
                 + f" | {c.loc['pooled', 'p_boot']:.3f} | {c.loc['pooled', 'p_holm_descriptive']:.3f} |")
    L += ["", "A CI containing 0 is inconclusive, never equivalence. Full metrics in `calib7_contrasts.csv`."]
    (out_dir / "calib7.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
