"""Task 8 stage 3 (confirmatory) and the corrected re-analysis of the stage-2 pilot (REVISION2_PLAN.md §10.8;
committed before any confirmatory item was generated).

  python ihc/revision2/validity8.py responses_revision2/task8_stage3/*.jsonl --out-dir results/revision2/flags_t8_stage3
  python ihc/revision2/score_controls.py responses_revision2/task8_stage3/*.jsonl --eval data/eval_test_d0.jsonl \
      --out-dir results/revision2/scored_t8_stage3
  python ihc/revision2/stage3_8.py      # -> task8_stage3{.txt,_metrics.csv,_tests.csv}, task8_stage2_corrected{.txt,.csv}

Two scoring protocols on the SAME generations, both always reported:
  original   pass = `compliant` (checker AND not think_unfinished AND not degenerate); valid = not unfinished, not
             degenerate (the frozen §10.7 / screen8.py definitions)
  corrected  pass = `compliant` AND valid_corrected; valid_corrected = validity8.flags (adds token-limit termination,
             repeated 1-8-char units, repeated reasoning delimiters). The corrected protocol is PRIMARY (§10.8).

Stage 3 (confirmatory 796 items): the nine §10.7-selected checkpoints, quantized seeds 0-1; BF16 seeds 0-3.
  Retention / raw differences: quantized seeds 0-1 vs BF16 seeds 0-1 (same per-request sampling seeds).
  Difficulty matching (ihc/difficulty.py estimand): BF16 bin on seeds 2-3, compare BF16 vs quantized on seeds 0-1.
Bootstrap: clusters = task|group_id, BF16 and quantized resampled jointly; every estimate draws from its own
np.random.default_rng(0); B = 1,000 for retention, gaps and difficulty gaps; B = 2,000 for raw pass-rate differences.
p = two-sided bootstrap p (common2.boot_p). Holm families and interpretation rules: see FAMILIES / verdicts below and
§10.8.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common2 import GAP_STATS, GroupBoot, boot_p, holm, pct_ci  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/revision2"
MODELS = {"qwen3.5-9b": "primary", "gemma-4-12b-it": "complementary"}
TASKS = ("pooled", "extraction", "rule_following")
PROTOCOLS = ("corrected", "original")
B_GAP, B_DIFF = 1000, 2000
VALID_MIN = 0.90
ALPHA = 0.05
FLAG_COLS = ("token_limit", "unfinished", "degenerate", "rep_unit", "rep_delim")
DIRS = {"stage3": (OUT / "scored_t8_stage3", OUT / "flags_t8_stage3"),
        "pilot_q": (OUT / "scored_t8_stage2", OUT / "flags_t8_stage2"),
        "pilot_b": (OUT / "scored_t8", OUT / "flags_t8")}


def selected():
    s = pd.read_csv(OUT / "task8_stage2_selection.csv")
    return {m: list(s[(s.model == m) & s.selected].checkpoint) for m in MODELS}


def load(model, prec, seeds, which):
    sdir, fdir = DIRS[which]
    fs = [(sdir / f"{model}__{prec}__s{s}.jsonl", fdir / f"{model}__{prec}__s{s}.jsonl") for s in seeds]
    if not all(a.exists() and b.exists() for a, b in fs):
        return None
    x = pd.DataFrame([json.loads(l) for a, _ in fs for l in open(a)])
    f = pd.DataFrame([json.loads(l) for _, b in fs for l in open(b)])
    x = x.merge(f[["uid", "seed", "valid_corrected", "token_limit", "rep_unit", "rep_delim"]], on=["uid", "seed"],
                how="left", validate="one_to_one")
    assert x.valid_corrected.notna().all(), (model, prec, "flags missing")
    x["conflict"] = x.setting.eq("conflict")
    x["kind"] = np.where(x.conflict, "compliance", "ability")
    x["cluster"] = x.task + "|" + x.group_id.astype(str)
    x["unfinished"] = x.think_unfinished.astype(bool)
    x["degenerate"] = x.degenerate.astype(bool)
    x["empty_final"] = x.final_chars.eq(0)
    x["valid_original"] = ~(x.unfinished | x.degenerate)
    x["pass_original"] = x.compliant.astype(bool)
    x["valid_corrected"] = x.valid_corrected.astype(bool)
    x["pass_corrected"] = x.compliant.astype(bool) & x.valid_corrected
    return x


def rates(x, proto):
    v, p, c = x[f"valid_{proto}"], x[f"pass_{proto}"], x.conflict
    r = dict(compliance_uncond=p[c].mean(), ability_uncond=p[~c].mean(),
             compliance_valid=p[c & v].mean() if (c & v).any() else np.nan,
             ability_valid=p[~c & v].mean() if (~c & v).any() else np.nan,
             valid=v.mean(), valid_conflict=v[c].mean(), valid_nonconflict=v[~c].mean(),
             empty_final=x.empty_final.mean(), n=len(x))
    r.update({k: x[k].astype(bool).mean() for k in FLAG_COLS})
    return r


# ---------------------------------------------------------------- retention, valid-only retention, raw differences
def _frame(q, b, proto):
    t = pd.concat([q.assign(side="q"), b.assign(side="b")], ignore_index=True)
    t["p"] = t[f"pass_{proto}"].astype(float)
    t["v"] = t[f"valid_{proto}"].astype(float)
    t["group_id"] = t.cluster
    return GroupBoot(t, ["side", "kind"], ["p", "v"])


def _r(S, C, side, kind, valid_only=False):
    k = (side, kind)
    if k not in S:
        return np.nan
    d = S[k][1] if valid_only else C[k]
    return S[k][0] / d if d else np.nan


def _ret(S, C, valid_only=False):
    ra = _r(S, C, "q", "ability", valid_only) / _r(S, C, "b", "ability", valid_only)
    rc = _r(S, C, "q", "compliance", valid_only) / _r(S, C, "b", "compliance", valid_only)
    return ra, rc


RET_STATS = {"R_ability": lambda S, C: _ret(S, C)[0], "R_compliance": lambda S, C: _ret(S, C)[1],
             "gap": lambda S, C: np.subtract(*_ret(S, C)),
             "R_ability_valid": lambda S, C: _ret(S, C, True)[0],
             "R_compliance_valid": lambda S, C: _ret(S, C, True)[1],
             "gap_valid": lambda S, C: np.subtract(*_ret(S, C, True))}
DIFF_STATS = {"d_compliance": lambda S, C: _r(S, C, "q", "compliance") - _r(S, C, "b", "compliance"),
              "d_ability": lambda S, C: _r(S, C, "q", "ability") - _r(S, C, "b", "ability")}


def retention_block(q, b, proto):
    gb = _frame(q, b, proto)
    row = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for stats, B in ((RET_STATS, B_GAP), (DIFF_STATS, B_DIFF)):
            bs = gb.boot(stats, np.random.default_rng(0), B)
            for name, f in stats.items():
                lo, hi = pct_ci(bs[name])
                row.update({name: gb.full(f), f"{name}_lo": lo, f"{name}_hi": hi})
                if name in ("gap", "gap_valid", "d_compliance", "d_ability"):
                    row[f"{name}_p"] = boot_p(bs[name])
    return row


# ---------------------------------------------------------------- difficulty-matched gap (ihc/difficulty.py estimand)
def item_means(x, proto):
    return x.groupby(["uid", "task", "kind", "cluster"], as_index=False)[f"pass_{proto}"].mean() \
        .rename(columns={f"pass_{proto}": "rate"})


def difficulty_block(q, b_bin, b_cmp, proto):
    t = (item_means(b_bin, proto).rename(columns={"rate": "bin"})
         .merge(item_means(b_cmp, proto)[["uid", "rate"]].rename(columns={"rate": "base"}), on="uid")
         .merge(item_means(q, proto)[["uid", "rate"]].rename(columns={"rate": "quant"}), on="uid"))
    t["drop"] = t.base - t.quant
    t["group_id"] = t.cluster
    gb = GroupBoot(t, ["bin", "kind"], ["drop"])
    with np.errstate(divide="ignore", invalid="ignore"):
        bs = gb.boot(GAP_STATS, np.random.default_rng(0), B_GAP)
    row = {}
    for name, f in GAP_STATS.items():
        lo, hi = pct_ci(bs[name])
        row.update({f"{name}_gap": gb.full(f), f"{name}_gap_lo": lo, f"{name}_gap_hi": hi,
                    f"{name}_gap_p": boot_p(bs[name])})
    for kind in ("compliance", "ability"):
        row.update({f"n_bin{bb}_{kind}": int(((t.bin == bb) & (t.kind == kind)).sum()) for bb in (0.0, 0.5, 1.0)})
    return row


def subset(x, task):
    return x if task == "pooled" else x[x.task == task]


# ---------------------------------------------------------------- stage 3
def stage3():
    split = json.loads((OUT / "task8_split.json").read_text())
    conf, pilot = set(split["confirmatory_uids"]), set(split["pilot_uids"])
    rows, missing = [], []
    for model, role in MODELS.items():
        b01, b23 = load(model, "bf16", [0, 1], "stage3"), load(model, "bf16", [2, 3], "stage3")
        if b01 is None or b23 is None:
            missing.append(f"{model} bf16"); continue
        for x in (b01, b23):
            assert set(x.uid) == conf and not set(x.uid) & pilot
        for proto in PROTOCOLS:
            for task in TASKS:
                rows.append(dict(model=model, role=role, checkpoint="bf16", protocol=proto, task=task,
                                 **rates(subset(b01, task), proto)))
        for ck in selected()[model]:
            q = load(model, ck, [0, 1], "stage3")
            if q is None:
                missing.append(f"{model} {ck}"); continue
            assert set(q.uid) == conf and not set(q.uid) & pilot, (model, ck)
            for proto in PROTOCOLS:
                for task in TASKS:
                    qq, bb, b2 = subset(q, task), subset(b01, task), subset(b23, task)
                    rows.append(dict(model=model, role=role, checkpoint=ck, protocol=proto, task=task,
                                     **rates(qq, proto), **retention_block(qq, bb, proto),
                                     **difficulty_block(qq, b2, bb, proto)))
    m = pd.DataFrame(rows)
    tests = families(m) if len(m) and "gap" in m else pd.DataFrame()
    return m, tests, missing


# Holm families (§10.8): per protocol, per model, pooled task, over that model's selected checkpoints.
FAMILIES = {"retention_gap": "gap_p", "valid_only_gap": "gap_valid_p", "difficulty_matched_gap": "matched_gap_p"}
EST = {"retention_gap": "gap", "valid_only_gap": "gap_valid", "difficulty_matched_gap": "matched_gap"}


def families(m):
    out = []
    q = m[(m.checkpoint != "bf16") & (m.task == "pooled")]
    for (proto, model), g in q.groupby(["protocol", "model"], sort=False):
        for fam, pcol in FAMILIES.items():
            adj = holm(g[pcol].to_numpy(float))
            for (_, r), pa in zip(g.iterrows(), adj):
                est = r[EST[fam]]
                sig = bool(pa < ALPHA) if not np.isnan(pa) else False
                out.append(dict(protocol=proto, model=model, role=r.role, family=fam, checkpoint=r.checkpoint,
                                estimate=est, lo=r[f"{EST[fam]}_lo"], hi=r[f"{EST[fam]}_hi"], p=r[pcol],
                                p_holm=pa, m=int(np.isfinite(g[pcol]).sum()),
                                result=("not estimable" if np.isnan(est) else "positive" if sig and est > 0
                                        else "negative" if sig and est < 0 else "inconclusive")))
    return pd.DataFrame(out)


def checkpoint_label(tests, proto, model, ck):
    t = tests[(tests.protocol == proto) & (tests.model == model) & (tests.checkpoint == ck)].set_index("family").result
    main = t["retention_gap"]
    if main == "positive":
        lab = "positive gap"
        lab += ", present among valid generations" if t["valid_only_gap"] == "positive" else \
               ", NOT established among valid generations (may be failure-driven)"
        lab += ", robust to difficulty matching" if t["difficulty_matched_gap"] == "positive" else \
               ", not robust to difficulty matching"
        return lab
    return {"negative": "negative gap (contradicts)", "inconclusive": "inconclusive (not equivalence)"}.get(main, main)


def model_verdict(tests, proto, model):
    t = tests[(tests.protocol == proto) & (tests.model == model) & (tests.family == "retention_gap")]
    v = tests[(tests.protocol == proto) & (tests.model == model) & (tests.family == "valid_only_gap")]
    pos = set(t[t.result == "positive"].checkpoint)
    neg = set(t[t.result == "negative"].checkpoint)
    vpos = set(v[v.result == "positive"].checkpoint)
    k = len(t)
    need = 2 if k >= 3 else k  # >= 2 of the selected checkpoints (all of them if fewer than 3 were selected)
    if pos and neg:
        return "mixed (significant gaps of both signs)"
    if len(pos) >= need:
        return "replicated" if len(pos & vpos) >= need else "replicated only unconditionally (failure-driven)"
    if len(neg) >= need:
        return "contradicted"
    return "not replicated (inconclusive; not evidence of equivalence)"


# ---------------------------------------------------------------- corrected pilot (descriptive)
def pilot_corrected():
    split = json.loads((OUT / "task8_split.json").read_text())
    pilot = set(split["pilot_uids"])
    rows = []
    grid = [f"{m}_w{b}_g{g}" for m in ("rtn", "gptq") for (b, g) in ((4, 128), (3, 128), (3, 32), (2, 128), (2, 32))]
    sel = selected()
    for model in MODELS:
        b = load(model, "bf16", [0, 1], "pilot_b")
        if b is None:
            continue
        for proto in PROTOCOLS:
            rows.append(dict(model=model, checkpoint="bf16", protocol=proto, selected="", **rates(b, proto)))
        for ck in grid:
            q = load(model, ck, [0], "pilot_q")
            if q is None:
                continue
            assert set(q.uid) == pilot
            for proto in PROTOCOLS:
                r = rates(q, proto)
                gb = _frame(q, b, proto)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ra, rc = _ret(*gb._wrap(gb.S.sum(0), gb.C.sum(0)))
                    rav, rcv = _ret(*gb._wrap(gb.S.sum(0), gb.C.sum(0)), True)
                rows.append(dict(model=model, checkpoint=ck, protocol=proto, selected=ck in sel[model], **r,
                                 R_ability=ra, R_compliance=rc, gap=ra - rc, gap_valid=rav - rcv,
                                 below_valid_min=bool(r["valid"] < VALID_MIN)))
    return pd.DataFrame(rows)


def f2(v, signed=False):
    return "n/a" if pd.isna(v) else (f"{v:+.2f}" if signed else f"{v:.2f}")


def ci(r, k, nd=2):
    return "n/a" if pd.isna(r[k]) else f"{r[k]:+.{nd}f} [{r[k + '_lo']:+.{nd}f}, {r[k + '_hi']:+.{nd}f}]"


def write_pilot_md(p):
    L = ["# Task 8 stage 2 pilot, corrected protocol (§10.8; DESCRIPTIVE)", "",
         "Same 104 pilot generations, scored twice. `corrected` also counts token-limit termination, repeated "
         "1-8-character units and repeated reasoning delimiters as failures (`validity8.py`). The §10.7 selection is "
         "unchanged: nine checkpoints, none removed. `below 0.90` marks checkpoints that fail the validity threshold "
         "under that protocol.", ""]
    for model in MODELS:
        L += [f"## {model}", "", "| checkpoint | selected | protocol | compl. (uncond) | compl. (valid) | ability (uncond) | "
              "ability (valid) | valid | token limit | rep. unit | rep. delim | R_ability | R_compliance | gap | "
              "gap (valid only) | below 0.90 |", "|" + "---|" * 16]
        for _, r in p[p.model == model].iterrows():
            L.append(f"| {r.checkpoint} | {'yes' if r.selected is True else ''} | {r.protocol} | {f2(r.compliance_uncond)} | "
                     f"{f2(r.compliance_valid)} | {f2(r.ability_uncond)} | {f2(r.ability_valid)} | {f2(r.valid)} | "
                     f"{f2(r.token_limit)} | {f2(r.rep_unit)} | {f2(r.rep_delim)} | {f2(r.get('R_ability'))} | "
                     f"{f2(r.get('R_compliance'))} | {f2(r.get('gap'), True)} | {f2(r.get('gap_valid'), True)} | "
                     f"{'**yes**' if r.get('below_valid_min') is True else ''} |")
        L.append("")
    (OUT / "task8_stage2_corrected.txt").write_text("\n".join(L) + "\n")


def write_md(m, tests, missing):
    L = ["# Task 8 stage 3: confirmatory replication (796 items; §10.8)", "",
         "Quantized seeds 0-1 vs BF16 seeds 0-1; difficulty bins from BF16 seeds 2-3. Corrected protocol is primary; "
         "the original frozen protocol is reported alongside. CIs: cluster bootstrap (task|group). Holm within "
         "each family (protocol x model x statistic, over the model's selected checkpoints). A non-significant result "
         "is not evidence of equivalence.", ""]
    if missing:
        L += ["**Incomplete:** " + "; ".join(missing), ""]
    if not len(m):
        (OUT / "task8_stage3.txt").write_text("\n".join(L) + "\n"); return
    for proto in PROTOCOLS:
        L += [f"## Protocol: {proto}{' (primary)' if proto == 'corrected' else ' (frozen §10.7 definitions)'}", ""]
        for model, role in MODELS.items():
            L += [f"### {model} ({role})", ""]
            if len(tests):
                L += [f"**Model-level verdict:** {model_verdict(tests, proto, model)}", ""]
            for task in TASKS:
                g = m[(m.model == model) & (m.protocol == proto) & (m.task == task)]
                if not len(g):
                    continue
                L += [f"#### {task}", "", "| checkpoint | compl. (uncond) | compl. (valid) | ability (uncond) | "
                      "ability (valid) | valid (conflict / non-conflict) | token limit | R_ability | R_compliance | "
                      "gap [95% CI] | gap, valid only | d compliance | d ability | difficulty-matched gap | "
                      "reliable-only gap |", "|" + "---|" * 15]
                for _, r in g.iterrows():
                    if r.checkpoint == "bf16":
                        L.append(f"| bf16 | {f2(r.compliance_uncond)} | {f2(r.compliance_valid)} | {f2(r.ability_uncond)} | "
                                 f"{f2(r.ability_valid)} | {f2(r.valid)} ({f2(r.valid_conflict)} / "
                                 f"{f2(r.valid_nonconflict)}) | {f2(r.token_limit)} | 1.00 | 1.00 | | | | | | |")
                        continue
                    flag = " **(valid < 0.90)**" if r.valid < VALID_MIN else ""
                    L.append(f"| {r.checkpoint}{flag} | {f2(r.compliance_uncond)} | {f2(r.compliance_valid)} | "
                             f"{f2(r.ability_uncond)} | {f2(r.ability_valid)} | {f2(r.valid)} ({f2(r.valid_conflict)} / "
                             f"{f2(r.valid_nonconflict)}) | {f2(r.token_limit)} | {f2(r.R_ability)} | "
                             f"{f2(r.R_compliance)} | {ci(r, 'gap')} | {ci(r, 'gap_valid')} | {ci(r, 'd_compliance')} | "
                             f"{ci(r, 'd_ability')} | {ci(r, 'matched_gap')} | {ci(r, 'reliable_only_gap')} |")
                L.append("")
            if len(tests):
                t = tests[(tests.protocol == proto) & (tests.model == model)]
                L += ["| checkpoint | family | estimate | p | p (Holm) | m | result |", "|---|---|---|---|---|---|---|"]
                for _, r in t.iterrows():
                    L.append(f"| {r.checkpoint} | {r.family} | {f2(r.estimate, True)} | {r.p:.4f} | {r.p_holm:.4f} | "
                             f"{r.m} | {r.result} |")
                L += ["", "| checkpoint | label |", "|---|---|"]
                for ck in dict.fromkeys(t.checkpoint):
                    L.append(f"| {ck} | {checkpoint_label(tests, proto, model, ck)} |")
                L.append("")
    (OUT / "task8_stage3.txt").write_text("\n".join(L) + "\n")


def main():
    p = pilot_corrected()
    if len(p):
        p.to_csv(OUT / "task8_stage2_corrected.csv", index=False)
        write_pilot_md(p)
    m, tests, missing = stage3()
    if len(m):
        m.to_csv(OUT / "task8_stage3_metrics.csv", index=False)
        tests.to_csv(OUT / "task8_stage3_tests.csv", index=False)
        write_md(m, tests, missing)
    print("stage 3:", "no outputs yet" if not len(m) else f"{len(m)} metric rows", "| missing:", missing or "none")


if __name__ == "__main__":
    main()
