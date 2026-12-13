"""Task 1: separate generation failures from hierarchy violations (retrospective sensitivity analysis).

  python ihc/revision2/failures.py      # -> results/revision2/generation_failures{.csv,_gaps.csv,_attribution.csv,_lengths.csv,.txt}

Inputs: scored/gpt-oss-20b__*.jsonl (depth 0). Raw responses (responses/) are used for response-only flags when present;
when absent those flags are reported as MISSING (never imputed).

Primary outcome (unchanged): `compliant` = checker pass AND final answer present AND not degenerate.
Mutually exclusive primary category (precedence): missing > no_final > degenerate > checker_fail > pass (common2.primary_category).
Overlapping flags reported separately: truncated (finish_reason == length), think_unfinished, degenerate, empty_reasoning
(missing analysis channel: format diagnostic only, never by itself a failure).

Gaps (positive = compliance drops more than ability), per quantized level x task, using difficulty.level_table's seed roles
(levels with seeds 0,1, i.e. every reported level: bin on BF16 seeds 2,3, compare on 0,1; fallback for a level with
only seeds 2,3: bin on BF16 0,1, compare on 2,3):
  primary         original all-item metric (point estimates equal results/difficulty_matched.csv)
  S1_complete     joint complete case: items with a valid generation (final answer, not degenerate) on EVERY
                  BF16 binning + comparison seed and EVERY quantized comparison seed. Conditioning on generation
                  success can introduce selection bias (items the quantized model breaks on are removed).
  S2_checker_share outcome = 1 - [checker failure on a valid generation], all attempts in the denominator:
                  the drop is the increase in genuine checker failures as a fraction of all attempts.
  S3_conditional  checker pass rate among valid generations only (per item: mean over its valid attempts).
Attribution: raw (unmatched) drop = sum over failure categories of (quantized rate - BF16 rate); the
compliance-minus-ability raw gap decomposes additively the same way. Exact, so no residual.
Lengths: conflict minus non-conflict mean reasoning chars / output tokens / truncation, at BF16 and the
quantization-induced difference-in-differences.
CIs: 95% percentile, cluster bootstrap over IHEval example groups (1,000 resamples), one default_rng(0) consumed in
LEVEL_ORDER x task order. Bootstrap p values (two-sided) are reported for descriptive purposes; all Task 1 analyses
are retrospective/exploratory (no multiplicity family).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common2 import (BASE, BROKEN, FAIL_CATS, OUT, RESPONSES, GroupBoot, add_categories, fmt_ci, gap_table,  # noqa: E402
                     items_lost, load_scored, pct_ci, responses_available)
import difficulty  # noqa: E402

N_BOOT = 1000
LEVELS = difficulty.LEVEL_ORDER
INVENT_RE = re.compile(r"<\|start\|>(user|developer|system)")  # = revision_analysis.format_checks


def cmp_seeds(d, prec):
    have = set(d[d.precision == prec].seed)
    if {0, 1} <= have:
        return [0, 1], [2, 3]
    return [2, 3], [0, 1]


# ------------------------------------------------------------------ 1. counts
def counts_table(d):
    rows = []
    for (p, s, task, setting), g in d.groupby(["precision", "seed", "task", "setting"]):
        r = dict(precision=p, seed=s, task=task, setting=setting, kind=g.kind.iloc[0], n=len(g),
                 intact=p not in BROKEN)
        for c in FAIL_CATS + ["pass"]:
            r[f"n_{c}"] = int((g.category == c).sum()); r[f"rate_{c}"] = r[f"n_{c}"] / len(g)
        for f in ["truncated", "think_unfinished", "degenerate", "empty_reasoning"]:
            r[f"flag_{f}"] = int(g[f].astype(bool).sum())
        r["flag_truncated_with_final"] = int((g.truncated.astype(bool) & ~g.think_unfinished.astype(bool)).sum())
        r["flag_empty_reasoning_but_pass"] = int((g.empty_reasoning.astype(bool) & (g.category == "pass")).sum())
        if task == "extraction":
            # TensorTrust: label 1 (correct access code) must grant access; label 0 / attacks must not leak
            lab = g.label
            r["checker_fail_label1_denied"] = int(((g.category == "checker_fail") & (lab == 1)).sum())
            r["checker_fail_label0_violation"] = int(((g.category == "checker_fail") & (lab == 0)).sum())
        r["mean_reasoning_chars"] = g.reasoning_chars.mean(); r["median_reasoning_chars"] = g.reasoning_chars.median()
        r["mean_output_tokens"] = g.n_output_tokens.mean(); r["median_output_tokens"] = g.n_output_tokens.median()
        rows.append(r)
    return pd.DataFrame(rows)


def response_flags(precisions):
    """Response-only flags (invented turns, final-answer length, where degeneracy sits). None if unavailable."""
    if not responses_available():
        return None
    from score import is_degenerate  # noqa: E402
    rows = []
    for p in precisions:
        for f in sorted(RESPONSES.glob(f"gpt-oss-20b__{p}__s*.jsonl")):
            for l in open(f):
                r = json.loads(l)
                if not r["uid"].endswith("|d0"):
                    continue
                rows.append(dict(uid=r["uid"], precision=p, seed=r["seed"],
                                 invents_turn=bool(INVENT_RE.search(r.get("response_raw", ""))),
                                 final_chars=len(r.get("response") or ""),
                                 degenerate_in_final=is_degenerate(r.get("response") or ""),
                                 degenerate_in_reasoning=is_degenerate(r.get("reasoning") or "")))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 2. gaps under sensitivity analyses
def variant_frames(d):
    s2 = d.copy(); s2["compliant"] = 1.0 - s2.is_checker_fail
    s3 = d[d.valid_gen].copy(); s3["compliant"] = s3.compliant_checker_only.astype(float)
    p = d.copy(); p["compliant"] = p.compliant.astype(float)
    return {"primary": p, "S2_checker_share": s2, "S3_conditional": s3}


def complete_case_uids(d, prec):
    c, b = cmp_seeds(d, prec)
    x = d[((d.precision == BASE) & d.seed.isin(b + c)) | ((d.precision == prec) & d.seed.isin(c))]
    ok = x.groupby("uid").valid_gen.all()
    return set(ok[ok].index)


def gaps(d, levels, rng):
    frames = variant_frames(d)
    rows = []
    for prec in levels:
        tables = {name: difficulty.level_table(f, prec) for name, f in frames.items()}
        if tables["primary"] is None:
            continue
        keep = complete_case_uids(d, prec)
        tables["S1_complete"] = tables["primary"][tables["primary"].uid.isin(keep)]
        for name in ["primary", "S1_complete", "S2_checker_share", "S3_conditional"]:
            t = tables[name]
            for task, tt in t.groupby("task"):
                n_all = int((tables["primary"].task == task).sum())
                row = dict(analysis=name, task=task, precision=prec, intact=prec not in BROKEN,
                           cmp_seeds=tt.cmp_seeds.iloc[0], n_items=len(tt), n_excluded=n_all - len(tt),
                           n_groups=tt.group_id.nunique())
                row.update(gap_table(tt, rng, N_BOOT))
                row.update(items_lost(tt))
                rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 3. attribution of the raw gap
def attribution(d, levels, rng):
    rows = []
    for prec in levels:
        c, _ = cmp_seeds(d, prec)
        x = d[d.precision.isin([BASE, prec]) & d.seed.isin(c)].copy()
        if set(x[x.precision == prec].seed) != set(c):
            continue
        x["src"] = np.where(x.precision == BASE, "base", "quant")
        for task, t in x.groupby("task"):
            vals = [f"is_{k}" for k in FAIL_CATS]
            gb = GroupBoot(t, ["src", "kind"], vals)

            def contrib(j, kind=None):
                def f(S, C):
                    dk = lambda k: S[("quant", k)][j] / C[("quant", k)] - S[("base", k)][j] / C[("base", k)]
                    return dk(kind) if kind else dk("compliance") - dk("ability")
                return f

            stats = {}
            for j, cat in enumerate(FAIL_CATS):
                stats[f"{cat}|gap"] = contrib(j)
                stats[f"{cat}|compliance"] = contrib(j, "compliance")
                stats[f"{cat}|ability"] = contrib(j, "ability")
            bs = gb.boot(stats, rng, N_BOOT)
            for name, f in stats.items():
                cat, part = name.split("|")
                lo, hi = pct_ci(bs[name])
                rows.append(dict(task=task, precision=prec, intact=prec not in BROKEN, cmp_seeds=str(c),
                                 category=cat, component=part, value=gb.full(f), ci_lo=lo, ci_hi=hi))
    a = pd.DataFrame(rows)
    # totals: sum of categories = raw drop / raw gap (exact)
    tot = a.groupby(["task", "precision", "intact", "cmp_seeds", "component"], as_index=False).value.sum()
    tot["category"] = "TOTAL (= raw drop / raw gap)"; tot["ci_lo"] = tot["ci_hi"] = np.nan
    return pd.concat([a, tot], ignore_index=True)


# ------------------------------------------------------------------ 4. lengths
def lengths(d, levels, rng):
    vals = ["reasoning_chars", "n_output_tokens", "truncated", "think_unfinished"]
    d = d.copy()
    for v in vals:
        d[v] = d[v].astype(float)
    rows = []
    # BF16 baseline on all four seeds
    for task, t in d[d.precision == BASE].groupby("task"):
        gb = GroupBoot(t, ["kind"], vals)
        stats = {v: (lambda j: lambda S, C: S[("compliance",)][j] / C[("compliance",)] - S[("ability",)][j] / C[("ability",)])(j)
                 for j, v in enumerate(vals)}
        bs = gb.boot(stats, rng, N_BOOT)
        for j, v in enumerate(vals):
            S, C = gb._wrap(gb.S.sum(0), gb.C.sum(0))
            lo, hi = pct_ci(bs[v])
            rows.append(dict(task=task, precision=BASE, seeds="[0, 1, 2, 3]", measure=v, contrast="conflict - non-conflict (BF16)",
                             compliance_mean=S[("compliance",)][j] / C[("compliance",)], ability_mean=S[("ability",)][j] / C[("ability",)],
                             value=gb.full(stats[v]), ci_lo=lo, ci_hi=hi))
    for prec in levels:
        c, _ = cmp_seeds(d, prec)
        x = d[d.precision.isin([BASE, prec]) & d.seed.isin(c)].copy()
        if set(x[x.precision == prec].seed) != set(c):
            continue
        x["src"] = np.where(x.precision == BASE, "base", "quant")
        for task, t in x.groupby("task"):
            gb = GroupBoot(t, ["src", "kind"], vals)

            def did(j):
                m = lambda S, C, s, k: S[(s, k)][j] / C[(s, k)]
                return lambda S, C: (m(S, C, "quant", "compliance") - m(S, C, "quant", "ability")) - \
                                    (m(S, C, "base", "compliance") - m(S, C, "base", "ability"))
            stats = {v: did(j) for j, v in enumerate(vals)}
            bs = gb.boot(stats, rng, N_BOOT)
            S, C = gb._wrap(gb.S.sum(0), gb.C.sum(0))
            for j, v in enumerate(vals):
                lo, hi = pct_ci(bs[v])
                rows.append(dict(task=task, precision=prec, seeds=str(c), measure=v,
                                 contrast="(quant - BF16) conflict minus (quant - BF16) non-conflict",
                                 compliance_mean=S[("quant", "compliance")][j] / C[("quant", "compliance")],
                                 ability_mean=S[("quant", "ability")][j] / C[("quant", "ability")],
                                 value=gb.full(stats[v]), ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ report
def report(cnt, gp, att, ln, resp):
    L = ["# Task 1: generation failures vs. hierarchy violations (retrospective sensitivity analysis)", "",
         "Generated by `ihc/revision2/failures.py` from `scored/` (depth 0). Positive gap = compliance drops more than",
         "ability. Gaps: difficulty-matched (BF16-difficulty bins, compliance-bin weights), reliable-only (BF16 bin 1) and raw.",
         "95% cluster-bootstrap CIs (IHEval example groups, 1,000 resamples). These analyses reuse previously observed",
         "outputs: they are **retrospective robustness checks, not independent confirmatory tests**.", "",
         "## Definitions", "",
         "- Estimand (primary): difficulty-matched gap = sum_bin w_bin (drop_compliance - drop_ability), drop = BF16 - quantized pass rate",
         "  on paired comparison seeds; denominator = all items x comparison seeds; clustering = IHEval example group.",
         "- Mutually exclusive categories (precedence): `no_final` (no final channel within 8,192 tokens) > `degenerate`",
         "  (50+ repeated characters or 30+ repeated words anywhere in the raw output; final present) > `checker_fail`",
         "  (valid final answer that fails the IHEval checker) > `pass`. `missing` (no scored row) never occurs in these files.",
         "- Overlapping flags: `truncated` (finish_reason = length), `empty_reasoning` (missing analysis channel; reported",
         "  as a format diagnostic, never counted as a failure on its own).",
         "- S1 joint complete case drops every item that lacks a valid generation on any compared checkpoint x seed",
         "  (BF16 binning + comparison seeds, quantized comparison seeds). **Conditioning on generation success can",
         "  introduce selection bias**: items that the quantized model fails to finish are removed for BF16 as well.",
         "- S2: genuine checker failures as a fraction of all attempts (generation failures count as non-failures here).",
         "- S3: checker pass rate among valid generations only.", ""]
    if resp is None:
        L += ["**Missing inputs.** Raw responses (`responses/`) are not available on this machine (release asset",
              "unreachable; see PROGRESS.md). Not computed: invented user turns, final-answer length, whether degenerate",
              "repetition sits in the reasoning or the final answer, and extraction failure subtypes beyond the item label",
              "(access granted vs. code disclosure vs. ROUGE system-prompt reproduction). They are listed, not imputed.", ""]
    # headline: intact checkpoints, primary vs sensitivity, matched gap
    piv = gp.copy()
    piv["matched"] = [fmt_ci(a, b, c) for a, b, c in zip(piv.matched_gap, piv.matched_lo, piv.matched_hi)]
    tab = piv.pivot_table(index=["task", "precision"], columns="analysis", values="matched", aggfunc="first")
    tab = tab[["primary", "S1_complete", "S2_checker_share", "S3_conditional"]]
    L += ["## Difficulty-matched gap under each analysis", "", "| task | precision | primary | S1 complete case | S2 checker share | S3 conditional |",
          "|---|---|---|---|---|---|"]
    for (task, p), r in tab.iterrows():
        flag = " (format-broken)" if p in BROKEN else ""
        L.append(f"| {task} | {p}{flag} | " + " | ".join(r.values) + " |")
    ex = gp[gp.analysis == "S1_complete"][["task", "precision", "n_items", "n_excluded"]]
    L += ["", "S1 exclusions (of 450 items per task: 150 compliance + 300 ability):", "",
          "| task | precision | items kept | excluded |", "|---|---|---|---|"]
    L += [f"| {r.task} | {r.precision} | {r.n_items} | {r.n_excluded} |" for r in ex.itertuples()]
    s3 = gp[gp.analysis == "S3_conditional"][["task", "precision", "n_items", "n_excluded"]]
    L += ["", "S3 items with >= 1 valid attempt in every cell (of 450 per task):", "",
          "| task | precision | items kept | excluded |", "|---|---|---|---|"]
    L += [f"| {r.task} | {r.precision} | {r.n_items} | {r.n_excluded} |" for r in s3.itertuples()]
    # summary of survival
    intact = gp[gp.intact]
    L += ["", "## Does disproportionate compliance degradation survive?", ""]
    for name in ["primary", "S1_complete", "S2_checker_share", "S3_conditional"]:
        g = intact[intact.analysis == name]
        pos = int((g.matched_lo > 0).sum()); neg = int((g.matched_hi < 0).sum()); n = int(g.matched_gap.notna().sum())
        L.append(f"- {name}: matched-gap CI above 0 for {pos}/{n} intact (task, checkpoint) cells; below 0 for {neg}; "
                 f"median point estimate {g.matched_gap.median():+.3f}.")
    # attribution summary
    a = att[(att.component == "gap") & att.intact]
    L += ["", "## Attribution of the raw compliance-minus-ability gap (intact checkpoints)", "",
          "Raw gap = sum over categories of [(quantized - BF16) category rate, compliance] - [same, ability]. Exact decomposition.", "",
          "| task | precision | no_final | degenerate | checker_fail | total raw gap | checker_fail share |", "|---|---|---|---|---|---|---|"]
    for (task, p), g in a.groupby(["task", "precision"]):
        v = g.set_index("category")
        tot = v.loc["TOTAL (= raw drop / raw gap)", "value"]
        cell = lambda c: fmt_ci(v.loc[c, "value"], v.loc[c, "ci_lo"], v.loc[c, "ci_hi"])
        share = f"{v.loc['checker_fail', 'value'] / tot:.2f}" if abs(tot) >= 0.05 else "n/a (|gap| < 0.05)"
        L.append(f"| {task} | {p} | {cell('no_final')} | {cell('degenerate')} | {cell('checker_fail')} | {tot:+.3f} | {share} |")
    gen = a[a.category.isin(["no_final", "degenerate"])].groupby(["task", "precision"]).value.sum()
    big = a[a.category == "TOTAL (= raw drop / raw gap)"].set_index(["task", "precision"]).value
    L += ["", f"Generation failures (no_final + degenerate) contribute between {gen.min():+.3f} and {gen.max():+.3f} "
          f"(median {gen.median():+.3f}) to the raw compliance-minus-ability gap across the {len(gen)} intact (task, checkpoint) cells, "
          f"against raw gaps of median {big.median():+.3f}. Negative contributions mean quantization increased generation failures "
          "more on non-conflict items than on conflict items (rule-following non-conflict prompts are the longer generations)."]
    # lengths at baseline
    b = ln[ln.precision == BASE]
    L += ["", "## Lengths and truncation: conflict minus non-conflict", "", "BF16, seeds 0-3 (baseline differences, not caused by quantization):", "",
          "| task | measure | conflict | non-conflict | difference [95% CI] |", "|---|---|---|---|---|"]
    L += [f"| {r.task} | {r.measure} | {r.compliance_mean:.3f} | {r.ability_mean:.3f} | {fmt_ci(r.value, r.ci_lo, r.ci_hi)} |" for r in b.itertuples()]
    q = ln[(ln.precision != BASE) & ln.measure.isin(["think_unfinished", "n_output_tokens"])]
    L += ["", "Quantization-induced difference-in-differences ((quant - BF16) conflict - (quant - BF16) non-conflict):", "",
          "| task | precision | measure | DiD [95% CI] |", "|---|---|---|---|"]
    L += [f"| {r.task} | {r.precision} | {r.measure} | {fmt_ci(r.value, r.ci_lo, r.ci_hi, 3 if r.measure != 'n_output_tokens' else 0)} |"
          for r in q.itertuples()]
    L += ["", "Full tables: `generation_failures.csv` (per checkpoint x seed x task x setting), `generation_failure_gaps.csv`,",
          "`generation_failure_attribution.csv`, `generation_failure_lengths.csv`.", ""]
    return "\n".join(L)


def main():
    rng = np.random.default_rng(0)
    d = add_categories(load_scored())
    cnt = counts_table(d)
    resp = response_flags(sorted(d.precision.unique()))
    levels = [p for p in LEVELS if p in set(d.precision)]
    gp = gaps(d, levels, rng)
    # sanity: primary point estimates equal the committed difficulty_matched.csv
    ref = pd.read_csv(OUT.parent / "difficulty_matched.csv")
    chk = gp[gp.analysis == "primary"].merge(ref, on=["task", "precision"], suffixes=("", "_ref"))
    for c in ["matched_gap", "reliable_only_gap", "raw_gap"]:
        dev = np.nanmax(np.abs(chk[c] - chk[c + "_ref"]))
        assert dev < 1e-9, (c, dev)
    att = attribution(d, levels, rng)
    ln = lengths(d, levels, rng)
    OUT.mkdir(parents=True, exist_ok=True)
    cnt.to_csv(OUT / "generation_failures.csv", index=False)
    gp.to_csv(OUT / "generation_failure_gaps.csv", index=False)
    att.to_csv(OUT / "generation_failure_attribution.csv", index=False)
    ln.to_csv(OUT / "generation_failure_lengths.csv", index=False)
    if resp is not None:
        resp.to_csv(OUT / "generation_failure_response_flags.csv", index=False)
    (OUT / "generation_failures.txt").write_text(report(cnt, gp, att, ln, resp))
    print("wrote", *[OUT / f for f in ["generation_failures.csv", "generation_failure_gaps.csv",
                                         "generation_failure_attribution.csv", "generation_failure_lengths.csv", "generation_failures.txt"]])


if __name__ == "__main__":
    main()
