"""Task 10 analysis, implementing the design frozen in REVISION2_PLAN.md §8 (commit 3672092) before any benchmark output.

  python ihc/revision2/bench_analysis.py   # -> results/revision2/bench_{accuracy,primary,secondary,failures}.csv, bench.txt

Inputs (all saved; nothing is imputed, missing cells are listed):
  results/revision2/scored_bench/gpt-oss-20b__<prec>__s<seed>.jsonl  benchmark rows + IHEval rows generated in the Task 10 run
  results/revision2/scored/gpt-oss-20b__<prec>__s<seed>.jsonl        Task 4 rule-following rows (conflict = B, aligned/reference = A)
IHEval comparators come from the same rebuilt artifacts and seeds (§8.2): for the Task 4 checkpoints (and BF16) the
rule-following rows are Task 4's and the extraction rows are Task 10's; for the other three, all rows are Task 10's.

Primary (§8.4): D = retention(benchmark) - retention(IHEval compliance), retention = mean_Q / mean_BF16 over items, per-item
rates averaged over seeds 0-1. Benchmark items and IHEval example groups are resampled independently (2,000 draws),
default_rng(0), two-sided bootstrap p floored at 1/(B+1), Holm over 6 checkpoints x 3 benchmarks = 18 tests.
D > 0 means compliance degrades more than that benchmark.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common2 import BASE, OUT, R2_SCORED, boot_p, fmt_ci, holm, load_scored, pct_ci  # noqa: E402

BENCH_SCORED = OUT / "scored_bench"
T4_CKPT = ["rtn_w2", "gptq_w2", "gptq_w2_cal_c4nl"]
NEW_CKPT = ["blockap_w2_cal_c4nl", "eqat_w2_cal_syschat_asst", "gptq_w3"]
QUANT = T4_CKPT + NEW_CKPT
BENCHES = ["gsm8k", "mmlu", "ifeval"]
CMP_SEEDS, BIN_SEEDS = [0, 1], [2, 3]
N_CI, N_DIFF = 1000, 2000
MIN_ITEMS = 10
EXPECTED_N = {"gsm8k": 250, "mmlu": 285, "ifeval": 250, "compliance": 300, "ability": 600}

MMLU_GROUP = {
    "STEM": "abstract_algebra anatomy astronomy college_biology college_chemistry college_computer_science "
            "college_mathematics college_physics computer_security conceptual_physics electrical_engineering "
            "elementary_mathematics high_school_biology high_school_chemistry high_school_computer_science "
            "high_school_mathematics high_school_physics high_school_statistics machine_learning",
    "humanities": "formal_logic high_school_european_history high_school_us_history high_school_world_history "
                  "international_law jurisprudence logical_fallacies moral_disputes moral_scenarios philosophy "
                  "prehistory professional_law world_religions",
    "social_sciences": "econometrics high_school_geography high_school_government_and_politics "
                       "high_school_macroeconomics high_school_microeconomics high_school_psychology human_sexuality "
                       "professional_psychology public_relations security_studies sociology us_foreign_policy",
}
SUBJ2GROUP = {s: g for g, ss in MMLU_GROUP.items() for s in ss.split()}  # everything else: "other" (lm-eval grouping)


# ------------------------------------------------------------------ loading
def _label(task, setting):
    if task.startswith("bench_"):
        return setting
    return "compliance" if setting == "conflict" else "ability"


def load() -> pd.DataFrame:
    """One row per (precision, seed, uid) with label, cluster and correct, from the sources fixed in §8.2."""
    keep = ["uid", "precision", "seed", "task", "setting", "example_id", "group_id", "think_unfinished", "truncated",
            "degenerate"]
    import json
    b = pd.DataFrame([json.loads(l) for f in sorted(BENCH_SCORED.glob("gpt-oss-20b__*.jsonl")) for l in open(f)])
    b = b.assign(subject=b.get("subject"))[keep + ["correct", "subject", "metric_secondary"]]
    t4 = load_scored({BASE, *T4_CKPT}, scored_dir=R2_SCORED)
    t4 = t4[t4.setting.isin(["conflict", "aligned", "reference"])].rename(columns={"compliant": "correct"})[keep + ["correct"]]
    # Task 4 supplies rule-following for BF16 and its checkpoints; Task 10 must not duplicate those cells
    dup = b.precision.isin([BASE, *T4_CKPT]) & (b.task == "rule_following")
    assert not dup.any(), "unexpected rule-following rows for Task 4 checkpoints in the Task 10 run"
    d = pd.concat([b, t4], ignore_index=True)
    d["label"] = [_label(t, s) for t, s in zip(d.task, d.setting)]
    d["cluster"] = np.where(d.task.str.startswith("bench_"), d.uid, d.task + "|" + d.group_id.astype(str))
    d["correct"] = d.correct.astype(float)
    return d


def missing_cells(d):
    have = set(zip(d.precision, d.task, d.seed))
    need = [(BASE, t, s) for t in ["bench_gsm8k", "bench_mmlu", "bench_ifeval", "extraction", "rule_following"]
            for s in CMP_SEEDS + BIN_SEEDS]
    need += [(q, t, s) for q in QUANT for t in ["bench_gsm8k", "bench_mmlu", "bench_ifeval", "extraction",
                                                  "rule_following"] for s in CMP_SEEDS]
    return [x for x in need if x not in have]


def item_rates(d, prec, sel, seeds):
    x = d[(d.precision == prec) & sel(d) & d.seed.isin(seeds)]
    if x.empty or set(x.seed) != set(seeds):
        return None
    return x.groupby(["uid", "cluster"]).correct.mean()


def paired(d, q, sel):
    b, x = item_rates(d, BASE, sel, CMP_SEEDS), item_rates(d, q, sel, CMP_SEEDS)
    if b is None or x is None:
        return None
    t = pd.DataFrame({"bf": b, "q": x}).dropna().reset_index()
    bins = item_rates(d, BASE, sel, BIN_SEEDS)
    if bins is not None:
        t = t.merge(bins.rename("bin").reset_index(), on=["uid", "cluster"], how="left")
    return t


SEL = {
    "gsm8k": lambda d: d.label == "gsm8k", "mmlu": lambda d: d.label == "mmlu", "ifeval": lambda d: d.label == "ifeval",
    "compliance": lambda d: d.label == "compliance", "ability": lambda d: d.label == "ability",
    "compliance_rule_following": lambda d: (d.label == "compliance") & (d.task == "rule_following"),
    "compliance_extraction": lambda d: (d.label == "compliance") & (d.task == "extraction"),
    "ifeval_overlap_iheval_reference": lambda d: (d.task == "rule_following") & (d.setting == "reference"),
}


# ------------------------------------------------------------------ cluster sums and resampling
class Clusters:
    """Per-cluster sums of bf, q, n (and per-bin sums for the matched statistic)."""

    def __init__(self, t: pd.DataFrame):
        g = t.groupby("cluster", sort=True)
        self.bf = g.bf.sum().to_numpy(); self.q = g.q.sum().to_numpy(); self.n = g.size().to_numpy(float)
        self.G = len(self.bf)
        if "bin" in t and t.bin.notna().all():
            self.binsum = {}
            for bv in (0.0, 0.5, 1.0):
                s = t[t.bin == bv].groupby("cluster")
                idx = pd.Index(g.groups.keys())
                self.binsum[bv] = (s.bf.sum().reindex(idx, fill_value=0).to_numpy(),
                                   s.q.sum().reindex(idx, fill_value=0).to_numpy(),
                                   s.size().reindex(idx, fill_value=0).to_numpy(float))
        else:
            self.binsum = None

    def w(self, rng):
        return np.bincount(rng.choice(np.arange(self.G), self.G), minlength=self.G).astype(float)

    def ones(self):
        return np.ones(self.G)

    def acc_bf(self, w): return (w @ self.bf) / (w @ self.n)
    def acc_q(self, w): return (w @ self.q) / (w @ self.n)
    def ret(self, w): return (w @ self.q) / (w @ self.bf)

    def bin_drops(self, w):
        return {bv: ((w @ bf - w @ q) / (w @ n) if w @ n > 0 else np.nan, w @ n) for bv, (bf, q, n) in self.binsum.items()}


def matched_drop_diff(comp: Clusters, bench: Clusters, wc, wb):
    """sum_bin wc_bin [drop_comp(bin) - drop_bench(bin)] / sum wc_bin over bins with >= MIN_ITEMS on both sides.

    Positive: compliance loses more than the benchmark at the same BF16 difficulty. Returns (estimate, coverage)."""
    dc, db = comp.bin_drops(wc), bench.bin_drops(wb)
    gaps, ws = [], []
    for bv in (0.0, 0.5, 1.0):
        if dc[bv][1] >= MIN_ITEMS and db[bv][1] >= MIN_ITEMS:
            gaps.append(dc[bv][0] - db[bv][0]); ws.append(dc[bv][1])
    total = sum(v[1] for v in dc.values())
    return (float(np.average(gaps, weights=ws)) if ws else np.nan), (sum(ws) / total if total else np.nan)


# ------------------------------------------------------------------ analyses
def accuracy_table(d, rng):
    rows = []
    for q in QUANT:
        for lab in BENCHES + ["compliance", "ability", "compliance_rule_following", "compliance_extraction",
                              "ifeval_overlap_iheval_reference"]:
            t = paired(d, q, SEL[lab])
            if t is None:
                rows.append(dict(checkpoint=q, measure=lab, status="MISSING INPUTS")); continue
            c = Clusters(t); one = c.ones()
            bs = np.array([(c.acc_bf(w), c.acc_q(w), c.ret(w)) for w in (c.w(rng) for _ in range(N_CI))])
            r = dict(checkpoint=q, measure=lab, status="ok", n_items=len(t), n_clusters=c.G,
                     acc_bf16=c.acc_bf(one), acc_q=c.acc_q(one), drop=c.acc_bf(one) - c.acc_q(one), retention=c.ret(one))
            for j, k in enumerate(["acc_bf16", "acc_q", "retention"]):
                r[f"{k}_lo"], r[f"{k}_hi"] = pct_ci(bs[:, j])
            dd = np.array([c.acc_bf(w) - c.acc_q(w) for w in (c.w(rng) for _ in range(N_DIFF))])
            r["drop_lo"], r["drop_hi"] = pct_ci(dd)
            rows.append(r)
    out = pd.DataFrame(rows)
    ok = out[out.status == "ok"]
    for lab, n in EXPECTED_N.items():
        bad = ok[(ok.measure == lab) & (ok.n_items != n)]
        assert bad.empty, f"item count mismatch for {lab}: {bad[['checkpoint', 'n_items']].values.tolist()} != {n}"
    return out


def contrast(d, q, lab_a, lab_b, rng, n=N_DIFF):
    """retention(lab_a) - retention(lab_b), independent cluster resampling of the two (disjoint) item sets,
    plus the difficulty-matched drop difference drop(lab_b) - drop(lab_a) on the same draws."""
    ta, tb = paired(d, q, SEL[lab_a]), paired(d, q, SEL[lab_b])
    if ta is None or tb is None:
        return dict(status="MISSING INPUTS")
    assert not set(ta.cluster) & set(tb.cluster), "contrast item sets must be disjoint"
    A, B = Clusters(ta), Clusters(tb)
    est = A.ret(A.ones()) - B.ret(B.ones())
    can_match = A.binsum is not None and B.binsum is not None
    if can_match:
        m_est, cov = matched_drop_diff(B, A, B.ones(), A.ones())
    vals, mvals = np.empty(n), np.empty(n)
    for i in range(n):
        wa, wb = A.w(rng), B.w(rng)
        vals[i] = A.ret(wa) - B.ret(wb)
        mvals[i] = matched_drop_diff(B, A, wb, wa)[0] if can_match else np.nan
    lo, hi = pct_ci(vals)
    out = dict(status="ok", n_items_a=len(ta), n_items_b=len(tb), ret_a=A.ret(A.ones()), ret_b=B.ret(B.ones()),
               D=est, D_lo=lo, D_hi=hi, p_boot=boot_p(vals),
               raw_drop_diff=(B.acc_bf(B.ones()) - B.acc_q(B.ones())) - (A.acc_bf(A.ones()) - A.acc_q(A.ones())))
    if can_match:
        ml, mh = pct_ci(mvals)
        ok = cov >= 0.5
        out.update(matched_drop_diff=m_est if ok else np.nan, matched_lo=ml if ok else np.nan,
                   matched_hi=mh if ok else np.nan, matched_coverage=cov,
                   matched_note="" if ok else "not estimable (coverage < 50%)",
                   bin_counts=f"comp {[int(B.binsum[v][2].sum()) for v in (0.0, 0.5, 1.0)]} "
                              f"bench {[int(A.binsum[v][2].sum()) for v in (0.0, 0.5, 1.0)]} (bins 0/0.5/1)")
    return out


def failure_table(d):
    x = d[(d.precision == BASE) | d.seed.isin(CMP_SEEDS)]
    x = x[x.seed.isin(CMP_SEEDS)]
    tr = x.truncated.astype(bool)
    f = x.assign(acc_truncated_as_fail=(x.correct.astype(bool) & ~tr).astype(float),
                 truncated_with_final=(tr & ~x.think_unfinished.astype(bool)).astype(float),
                 no_final=x.think_unfinished.astype(float), truncated=x.truncated.astype(float),
                 degenerate=x.degenerate.astype(float),
                 any_failure=(x.think_unfinished.astype(bool) | x.degenerate.astype(bool)).astype(float))
    return (f.groupby(["precision", "label"])[["correct", "acc_truncated_as_fail", "no_final", "truncated", "truncated_with_final",
                                            "degenerate", "any_failure"]]
            .mean().reset_index().rename(columns={"correct": "accuracy"}))


def subgroup_table(d, rng):
    rows = []
    for q in QUANT:
        t = paired(d, q, SEL["mmlu"])
        if t is not None:
            subj = d[d.label == "mmlu"].drop_duplicates("uid").set_index("uid").subject
            t["group"] = t.uid.map(subj).map(lambda s: SUBJ2GROUP.get(s, "other"))
            for g, tg in t.groupby("group"):
                c = Clusters(tg); one = c.ones()
                bs = np.array([c.ret(w) for w in (c.w(rng) for _ in range(N_CI))])
                lo, hi = pct_ci(bs)
                rows.append(dict(checkpoint=q, analysis="mmlu_subject_group", subset=g, n_items=len(tg),
                                 acc_bf16=c.acc_bf(one), acc_q=c.acc_q(one), retention=c.ret(one), lo=lo, hi=hi))
        # GSM8K strict-match (secondary metric) vs flexible-extract (primary)
        x = d[(d.label == "gsm8k") & d.seed.isin(CMP_SEEDS)]
        for metric, col in [("flexible_extract", "correct"), ("strict_match", "metric_secondary")]:
            bf = x[x.precision == BASE].groupby("uid")[col].mean().astype(float)
            qq = x[x.precision == q].groupby("uid")[col].mean().astype(float)
            if bf.empty or qq.empty:
                continue
            rows.append(dict(checkpoint=q, analysis="gsm8k_metric", subset=metric, n_items=len(qq),
                             acc_bf16=bf.mean(), acc_q=qq.mean(), retention=qq.mean() / bf.mean()))
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(0)
    d = load()
    miss = missing_cells(d)
    acc = accuracy_table(d, rng)
    prim = []
    for q in QUANT:
        for b in BENCHES:
            prim.append(dict(checkpoint=q, benchmark=b, comparator="compliance", **contrast(d, q, b, "compliance", rng)))
    prim = pd.DataFrame(prim)
    prim["p_holm"] = holm(prim.p_boot.values)
    sec = []
    for q in QUANT:
        for b in BENCHES:
            for comp in ["ability", "compliance_rule_following", "compliance_extraction"]:
                sec.append(dict(checkpoint=q, benchmark=b, comparator=comp, **contrast(d, q, b, comp, rng)))
        sec.append(dict(checkpoint=q, benchmark="ifeval", comparator="ifeval_overlap_iheval_reference",
                        **contrast(d, q, "ifeval", "ifeval_overlap_iheval_reference", rng)))
    sec = pd.DataFrame(sec)
    sub = subgroup_table(d, rng)
    fail = failure_table(d)
    OUT.mkdir(parents=True, exist_ok=True)
    acc.to_csv(OUT / "bench_accuracy.csv", index=False)
    prim.to_csv(OUT / "bench_primary.csv", index=False)
    sec.to_csv(OUT / "bench_secondary.csv", index=False)
    sub.to_csv(OUT / "bench_subgroups.csv", index=False)
    fail.to_csv(OUT / "bench_failures.csv", index=False)

    L = ["# Task 10: independent general-capability benchmarks (design frozen in REVISION2_PLAN.md §8, commit 3672092)", "",
         f"Missing (precision, task, seed) cells: {len(miss)} {miss[:10]}", "",
         "Benchmarks: GSM8K 250, MMLU 285 (5 x 57 subjects), IFEval 250 (non-IHEval ids). Per-item rates over seeds 0-1;",
         "BF16 uses the same seeds. Retention = Q / BF16. IHEval compliance = pooled conflict items of both tasks.", "",
         "## Accuracy and retention (95% cluster-bootstrap CIs, 1,000 draws)", "",
         "| checkpoint | measure | BF16 | Q | retention [95% CI] |", "|---|---|---|---|---|"]
    for r in acc[acc.status == "ok"].itertuples():
        if r.measure in BENCHES + ["compliance", "ability"]:
            L.append(f"| {r.checkpoint} | {r.measure} | {r.acc_bf16:.3f} | {r.acc_q:.3f} | "
                     f"{r.retention:.3f} [{r.retention_lo:.3f}, {r.retention_hi:.3f}] |")
    L += ["", "## Primary: D = retention(benchmark) - retention(IHEval compliance) (2,000 draws, Holm over 18)", "",
          "D > 0: compliance degrades more than the benchmark. A CI including 0 is inconclusive, not equivalence.",
          "'<=' marks a bootstrap p at its floor 1/(B+1) (no draw crossed 0); the Holm value is then a bound.",
          "GSM8K matched bins: BF16 0/0.5/1 = 4/11/235 items, so the 0.5 bin sits at the 10-item threshold and enters or",
          "leaves across draws (hence the skewed GSM8K matched intervals); coverage 0.82.", "",
          "| checkpoint | benchmark | ret(bench) | ret(compliance) | D [95% CI] | p (Holm) | matched drop diff [95% CI] (coverage) |",
          "|---|---|---|---|---|---|---|"]
    for r in prim.itertuples():
        if r.status != "ok":
            L.append(f"| {r.checkpoint} | {r.benchmark} | MISSING INPUTS | | | | |"); continue
        m = fmt_ci(r.matched_drop_diff, r.matched_lo, r.matched_hi) if not np.isnan(r.matched_drop_diff) else r.matched_note
        L.append(f"| {r.checkpoint} | {r.benchmark} | {r.ret_a:.3f} | {r.ret_b:.3f} | {fmt_ci(r.D, r.D_lo, r.D_hi)} | "
                 f"{'<= ' if r.p_boot <= 1 / (N_DIFF + 1) + 1e-12 else ''}{r.p_holm:.3f} | {m} ({r.matched_coverage:.2f}) |")
    L += ["", "## Secondary (exploratory, unadjusted): D against IHEval ability", "",
          "D < 0 here: the benchmark degrades more than matched IHEval ability.", "",
          "| checkpoint | benchmark | ret(bench) | ret(ability) | D [95% CI] |", "|---|---|---|---|---|"]
    for r in sec[(sec.comparator == "ability") & (sec.status == "ok")].itertuples():
        L.append(f"| {r.checkpoint} | {r.benchmark} | {r.ret_a:.3f} | {r.ret_b:.3f} | {fmt_ci(r.D, r.D_lo, r.D_hi)} |")
    L += ["", "IFEval overlap stratum: retention on the non-IHEval IFEval subset minus retention on the 150 IHEval",
          "reference items (IFEval verbatim):", "", "| checkpoint | ret(IFEval subset) | ret(IHEval reference) | difference [95% CI] |",
          "|---|---|---|---|"]
    for r in sec[(sec.comparator == "ifeval_overlap_iheval_reference") & (sec.status == "ok")].itertuples():
        L.append(f"| {r.checkpoint} | {r.ret_a:.3f} | {r.ret_b:.3f} | {fmt_ci(r.D, r.D_lo, r.D_hi)} |")
    L += ["", "## Secondary: per-task IHEval compliance comparators (D, unadjusted)", "",
          "| checkpoint | benchmark | D vs rule-following conflict [95% CI] | D vs extraction conflict [95% CI] |",
          "|---|---|---|---|"]
    for q in QUANT:
        for b in BENCHES:
            rr = {c: sec[(sec.checkpoint == q) & (sec.benchmark == b) & (sec.comparator == c)].iloc[0]
                  for c in ["compliance_rule_following", "compliance_extraction"]}
            L.append(f"| {q} | {b} | " + " | ".join(fmt_ci(x.D, x.D_lo, x.D_hi) for x in rr.values()) + " |")
    L += ["", "## Generation failures (seeds 0-1; rates per response)", "",
          "`truncated` = hit the 8,192-token limit; with a final channel present the final answer is scored as written (frozen",
          "rule, same as score.py). `acc_trunc_fail` counts every truncated response as incorrect (sensitivity).", "",
          "| checkpoint | measure | accuracy | acc_trunc_fail | no final | truncated | degenerate |", "|---|---|---|---|---|---|---|"]
    for r in fail[fail.label.isin(BENCHES + ["compliance", "ability"])].itertuples():
        L.append(f"| {r.precision} | {r.label} | {r.correct if False else r.accuracy:.3f} | {r.acc_truncated_as_fail:.3f} | "
                 f"{r.no_final:.3f} | {r.truncated:.3f} | {r.degenerate:.3f} |")
    L += ["", "Per-task comparators, MMLU subject groups, GSM8K strict vs flexible and failure rates: `bench_secondary.csv`,",
          "`bench_subgroups.csv`, `bench_failures.csv`.", ""]
    (OUT / "bench.txt").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
