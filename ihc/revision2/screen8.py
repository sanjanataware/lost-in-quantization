"""Task 8 stage 1: apply the screening rule frozen in REVISION2_PLAN.md §10.3 (written before any screening output).

  python ihc/revision2/score_controls.py responses_revision2/task8_screen/*.jsonl \
      --eval data/eval_test_d0.jsonl --out-dir results/revision2/scored_t8
  python ihc/revision2/screen8.py   # -> results/revision2/task8_screen.{csv,md}

Per candidate, pooled over seeds 0-1 and the 104 pilot items:
  ability    = pass rate on aligned + reference items          (pass iff >= 0.50)
  compliance = pass rate on conflict items                     (pass iff 0.15 <= compliance <= 0.90)
  valid      = share of generations not think_unfinished and not degenerate   (pass iff >= 0.95)
Passing candidates are ranked by min(ability, compliance); the top one goes to stage 2.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/revision2"
SCORED = OUT / "scored_t8"
CANDIDATES = ["qwen3-8b", "llama-3.1-8b-instruct", "gemma-4-12b-it", "qwen3.5-9b"]  # last two: §10.6
SEEDS = [0, 1]


def main():
    split = json.loads((OUT / "task8_split.json").read_text())
    pilot = set(split["pilot_uids"])
    rows = []
    for c in CANDIDATES:
        fs = [SCORED / f"{c}__bf16__s{s}.jsonl" for s in SEEDS]
        if not all(f.exists() for f in fs):
            print(f"MISSING {c}: {[str(f.relative_to(ROOT)) for f in fs if not f.exists()]}"); continue
        d = pd.DataFrame([json.loads(l) for f in fs for l in open(f)])
        d = d[d.uid.isin(pilot)]
        assert len(d) == len(pilot) * len(SEEDS), (c, len(d))
        conf = d.setting.eq("conflict")
        ability, compliance = d.loc[~conf, "compliant"].mean(), d.loc[conf, "compliant"].mean()
        valid = (~d.think_unfinished.astype(bool) & ~d.degenerate.astype(bool)).mean()
        ok = dict(ability=ability >= 0.50, compliance=0.15 <= compliance <= 0.90, valid=valid >= 0.95)
        rows.append(dict(candidate=c, n=len(d), ability=ability, compliance=compliance, valid=valid,
                         truncated=d.truncated.mean(), pass_ability=ok["ability"], pass_compliance=ok["compliance"],
                         pass_valid=ok["valid"], passes=all(ok.values()), rank_score=min(ability, compliance)))
    if not rows:
        return
    t = pd.DataFrame(rows)
    p = t[t.passes].sort_values("rank_score", ascending=False)
    t["selected_for_stage2"] = t.candidate.eq(p.candidate.iloc[0]) if len(p) else False
    t.to_csv(OUT / "task8_screen.csv", index=False)
    L = ["# Task 8 stage 1: candidate screening (rule frozen in REVISION2_PLAN.md §10.3)", "",
         "Native BF16, 104 pilot items, seeds 0-1. Pass iff ability >= 0.50, 0.15 <= compliance <= 0.90, valid >= 0.95.", "",
         "| candidate | ability | compliance | valid | truncated | passes | selected |", "|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        L.append(f"| {r.candidate} | {r.ability:.3f} | {r.compliance:.3f} | {r.valid:.3f} | {r.truncated:.3f} | "
                 f"{'yes' if r.passes else 'no'} | {'yes' if r.selected_for_stage2 else ''} |")
    if not len(p):
        L += ["", "No candidate passes: stop and report to the user (§10.3)."]
    (OUT / "task8_screen.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
