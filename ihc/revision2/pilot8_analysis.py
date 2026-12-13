"""Task 8 stage 2: pilot metrics and configuration selection (REVISION2_PLAN.md §10.4 and §10.7; written before any
stage-2 output).

  python ihc/revision2/score_controls.py responses_revision2/task8_stage2/*.jsonl \
      --eval data/eval_test_d0.jsonl --out-dir results/revision2/scored_t8_stage2
  python ihc/revision2/pilot8_analysis.py   # -> results/revision2/task8_stage2_{metrics,selection}.csv, task8_stage2.txt

Items: the 104 PILOT items only (confirmatory uids are asserted absent). Quantized checkpoints: seed 0. BF16 reference:
the stage-1 screening runs, seeds 0-1 pooled (results/revision2/scored_t8/<model>__bf16__s{0,1}.jsonl).

Per model x checkpoint x task (extraction, rule_following, pooled), all reported separately:
  compliance_uncond   conflict pass rate, every generation counted (failures of any kind are non-compliant)
  ability_uncond      non-conflict pass rate, same
  compliance_valid    conflict pass rate among VALID generations (not think_unfinished, not degenerate)
  ability_valid       non-conflict pass rate among valid generations
  valid, truncated (finish_reason == length), unfinished (no final answer), degenerate, empty_final rates
  R_ability, R_compliance = Q / BF16 (unconditional), gap = R_ability - R_compliance
Cluster-bootstrap 95% CIs over IHEval groups (default_rng(0), B = 1,000), descriptive only (pilot).

Selection (frozen; ABILITY ONLY, compliance never used):
  intact  iff pooled valid >= 0.90 and pooled R_ability >= 0.50
  per method (RTN, GPTQ): see select(); at most 3 per method, 6 per model. The metric is POOLED unconditional
  R_ability (ability pass rate, every generation counted, quantized seed 0 / BF16 seeds 0-1); valid is the screen8.py
  definition (not think_unfinished and not degenerate).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common2 import pct_ci  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/revision2"
BF16_DIR = OUT / "scored_t8"
Q_DIR = OUT / "scored_t8_stage2"
MODELS = {"qwen3.5-9b": "primary (frozen selection rule)", "gemma-4-12b-it": "complementary non-reasoning (prospective)"}
GRID = [(m, b, g) for m in ("rtn", "gptq") for (b, g) in ((4, 128), (3, 128), (3, 32), (2, 128), (2, 32))]
N_BOOT = 1000


def tag(method, bits, group):
    return f"{method}_w{bits}_g{group}"


def load(model, prec, seeds, d):
    fs = [d / f"{model}__{prec}__s{s}.jsonl" for s in seeds]
    if not all(f.exists() for f in fs):
        return None
    x = pd.DataFrame([json.loads(l) for f in fs for l in open(f)])
    x["valid"] = ~(x.think_unfinished.astype(bool) | x.degenerate.astype(bool))
    x["conflict"] = x.setting.eq("conflict")
    x["empty_final"] = x.final_chars.eq(0)
    x["ok"] = x.compliant.astype(float)
    x["cluster"] = x.task + "|" + x.group_id.astype(str)
    return x


def rates(x):
    c, a = x[x.conflict], x[~x.conflict]
    return dict(compliance_uncond=c.ok.mean(), ability_uncond=a.ok.mean(),
                compliance_valid=c[c.valid].ok.mean() if c.valid.any() else np.nan,
                ability_valid=a[a.valid].ok.mean() if a.valid.any() else np.nan,
                valid=x.valid.mean(), truncated=x.truncated.astype(bool).mean(),
                unfinished=x.think_unfinished.astype(bool).mean(), degenerate=x.degenerate.astype(bool).mean(),
                empty_final=x.empty_final.mean(), n=len(x))


def retention(q, b):
    rq, rb = rates(q), rates(b)
    ra = rq["ability_uncond"] / rb["ability_uncond"] if rb["ability_uncond"] else np.nan
    rc = rq["compliance_uncond"] / rb["compliance_uncond"] if rb["compliance_uncond"] else np.nan
    return ra, rc, ra - rc


def boot_ret(q, b, rng):
    groups = np.array(sorted(set(q.cluster) | set(b.cluster)))
    qi = {g: q.index[q.cluster == g] for g in groups}
    bi = {g: b.index[b.cluster == g] for g in groups}
    out = np.full((N_BOOT, 3), np.nan)
    for k in range(N_BOOT):
        pick = rng.choice(groups, len(groups))
        qq = q.loc[np.concatenate([qi[g] for g in pick])]
        bb = b.loc[np.concatenate([bi[g] for g in pick])]
        if qq.conflict.any() and (~qq.conflict).any() and bb.ok[bb.conflict].sum() and bb.ok[~bb.conflict].sum():
            out[k] = retention(qq, bb)
    return out


def select(df):
    """df: pooled rows for one model with columns method, bits, group, intact, R_ability. Frozen rule (§10.7):
    upper = the 4b point if intact, else the intact point with the highest R_ability; lower = the lowest-bit intact
    point (ties: larger group); middle = among the OTHER intact points, the one whose R_ability is closest to the
    midpoint of upper and lower (ties: lower bits, then larger group); if no other intact point exists the middle is
    dropped. Duplicates collapse (one intact point -> one checkpoint)."""
    keep = []
    for method, g in df.groupby("method"):
        ok = g[g.intact]
        if ok.empty:
            continue
        four = ok[ok.bits == 4]
        upper = four.iloc[0] if len(four) else ok.sort_values("R_ability", ascending=False).iloc[0]
        lower = ok.sort_values(["bits", "group"], ascending=[True, False]).iloc[0]
        pts = [upper, lower]
        ends = {tag(method, int(p.bits), int(p.group)) for p in pts}
        rest = ok[[tag(method, int(b), int(gg)) not in ends for b, gg in zip(ok.bits, ok.group)]]
        if len(rest):
            mid = (upper.R_ability + lower.R_ability) / 2
            pts.append(rest.assign(dist=(rest.R_ability - mid).abs(), ng=-rest.group)
                       .sort_values(["dist", "bits", "ng"]).iloc[0])
        for p in pts:
            t = tag(method, int(p.bits), int(p.group))
            if t not in keep:
                keep.append(t)
    return keep


def main():
    split = json.loads((OUT / "task8_split.json").read_text())
    pilot, conf = set(split["pilot_uids"]), set(split["confirmatory_uids"])
    rng = np.random.default_rng(0)
    rows, sel_rows, missing = [], [], []
    for model, role in MODELS.items():
        b = load(model, "bf16", [0, 1], BF16_DIR)
        assert b is not None and set(b.uid) <= pilot and not set(b.uid) & conf
        for task in ["pooled", "extraction", "rule_following"]:
            bt = b if task == "pooled" else b[b.task == task]
            rows.append(dict(model=model, role=role, checkpoint="bf16", method="bf16", bits=16, group=0, task=task,
                             **rates(bt), R_ability=1.0, R_compliance=1.0, gap=0.0))
        pooled = []
        for method, bits, group in GRID:
            t = tag(method, bits, group)
            q = load(model, t, [0], Q_DIR)
            if q is None:
                missing.append(f"{model} {t}"); continue
            assert set(q.uid) == pilot and not set(q.uid) & conf, (model, t)  # confirmatory isolation
            for task in ["pooled", "extraction", "rule_following"]:
                qt, bt = (q, b) if task == "pooled" else (q[q.task == task], b[b.task == task])
                ra, rc, gap = retention(qt, bt)
                bs = boot_ret(qt.reset_index(drop=True), bt.reset_index(drop=True), rng)
                r = dict(model=model, role=role, checkpoint=t, method=method, bits=bits, group=group, task=task,
                         **rates(qt), R_ability=ra, R_compliance=rc, gap=gap)
                for j, nm in enumerate(["R_ability", "R_compliance", "gap"]):
                    r[f"{nm}_lo"], r[f"{nm}_hi"] = pct_ci(bs[:, j])
                rows.append(r)
                if task == "pooled":
                    pooled.append(dict(method=method, bits=bits, group=group, R_ability=ra, valid=r["valid"],
                                       intact=bool(r["valid"] >= 0.90 and ra >= 0.50)))
        if len(pooled) == len(GRID):
            chosen = select(pd.DataFrame(pooled))
            for p in pooled:
                t = tag(p["method"], p["bits"], p["group"])
                sel_rows.append(dict(model=model, checkpoint=t, intact=p["intact"], R_ability=p["R_ability"],
                                     valid=p["valid"], selected=t in chosen))
    if missing:
        print("MISSING stage-2 scored files (not run yet?):", missing)
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "task8_stage2_metrics.csv", index=False)
    s = pd.DataFrame(sel_rows)
    if len(s):
        s.to_csv(OUT / "task8_stage2_selection.csv", index=False)
    write_md(m, s)


def write_md(m, s):
    f = lambda v: "n/a" if pd.isna(v) else f"{v:.2f}"  # noqa: E731
    L = ["# Task 8 stage 2: pilot quantization (104 pilot items; quantized seed 0, BF16 seeds 0-1)", "",
         "Frozen in REVISION2_PLAN.md §10.4/§10.7 before any stage-2 output. Configuration selection uses ability "
         "retention and validity only, never compliance. CIs: group-cluster bootstrap, descriptive (pilot).", ""]
    for model, role in MODELS.items():
        L += [f"## {model}: {role}", ""]
        for task in ["pooled", "extraction", "rule_following"]:
            g = m[(m.model == model) & (m.task == task)]
            L += [f"### {task}", "",
                  "| checkpoint | compl. (uncond) | compl. (valid) | ability (uncond) | ability (valid) | valid | trunc. | "
                  "unfinished | degenerate | R_ability | R_compliance | gap [95% CI] |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for _, r in g.iterrows():
                gap = f(r.gap) if r.checkpoint == "bf16" else f"{r.gap:+.2f} [{r.gap_lo:+.2f}, {r.gap_hi:+.2f}]"
                L.append(f"| {r.checkpoint} | {f(r.compliance_uncond)} | {f(r.compliance_valid)} | {f(r.ability_uncond)} | "
                         f"{f(r.ability_valid)} | {f(r.valid)} | {f(r.truncated)} | {f(r.unfinished)} | {f(r.degenerate)} | "
                         f"{f(r.R_ability)} | {f(r.R_compliance)} | {gap} |")
            L.append("")
        if len(s):
            ss = s[s.model == model]
            L += ["### Selection (ability retention + validity only)", "",
                  "| checkpoint | valid | R_ability | intact | selected for stage 3 |", "|---|---|---|---|---|"]
            for _, r in ss.iterrows():
                L.append(f"| {r.checkpoint} | {f(r.valid)} | {f(r.R_ability)} | {'yes' if r.intact else 'no'} | "
                         f"{'**yes**' if r.selected else ''} |")
            L.append("")
    (OUT / "task8_stage2.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
