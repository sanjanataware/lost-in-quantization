"""Task 3 analysis, implementing the design frozen in REVISION2_PLAN.md §9 before any KL output.

  modal volume get ihc-revision2-responses /task3 responses_revision2/      # after the approved run
  cp responses_revision2/task3/kl__*.jsonl results/revision2/kl_raw/        # uid-level numbers only (no text)
  python ihc/revision2/kl_analysis.py   # -> results/revision2/kl_{gate,levels,primary,secondary}.csv, kl.txt

Per item: mean KL(P_bf16 || P_q) over its final-channel tokens. Per checkpoint: item-weighted means over conflict (300)
and non-conflict (aligned + reference, 600) items. Primary: Delta_KL = conflict - non-conflict, cluster bootstrap over
group_id (default_rng(0); B = 1,000 levels, 2,000 Delta), two-sided bootstrap p, Holm over the 4 quantized checkpoints.
Everything in kl_secondary.csv is exploratory and unadjusted.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common2 import OUT, boot_p, fmt_ci, holm, pct_ci  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
KL_RAW = OUT / "kl_raw"
QUANT = ["rtn_w2", "gptq_w2", "gptq_w2_cal_c4nl", "blockap_w2_cal_c4nl"]
MASKS = ["final", "analysis", "first_final"]
N_CI, N_DIFF = 1000, 2000
GATE_MEAN, GATE_MIN = 1e-4, -1e-6


def load_items() -> pd.DataFrame:
    rows = [json.loads(l) for l in open(ROOT / "data/eval_test_d0.jsonl")]
    d = pd.DataFrame([{k: r[k] for k in ("uid", "task", "setting", "group_id")} for r in rows])
    d["conflict"] = d.setting.eq("conflict")
    return d


def load_kl(prec: str) -> pd.DataFrame | None:
    fp = KL_RAW / f"kl__{prec}.jsonl"
    if not fp.exists():
        return None
    out = []
    for line in open(fp):
        r = json.loads(line)
        row = dict(uid=r["uid"], retok_diff=r["retok_diff"], min_all=r["min_all"])
        for m in MASKS:
            n = r[m]["n"]
            row[f"{m}_n"], row[f"{m}_sum"] = n, r[m]["sum"]
            row[f"{m}_mean"] = r[m]["sum"] / n if n else np.nan
        out.append(row)
    return pd.DataFrame(out)


def cluster_index(groups: np.ndarray):
    """-> (unique groups, list of row-index arrays per group)."""
    u, inv = np.unique(groups, return_inverse=True)
    return u, [np.flatnonzero(inv == g) for g in range(len(u))]


def boot(d: pd.DataFrame, stat, n_boot: int, rng) -> np.ndarray:
    _, idx = cluster_index(d.group_id.to_numpy())
    G = len(idx)
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = np.concatenate([idx[g] for g in rng.integers(0, G, G)])
        out[b] = stat(d.iloc[pick])
    return out


def item_delta(col):
    def f(t):
        c, n = t.loc[t.conflict, col].dropna(), t.loc[~t.conflict, col].dropna()
        return c.mean() - n.mean()
    return f


def token_delta(mask):
    def f(t):
        c, n = t[t.conflict], t[~t.conflict]
        return c[f"{mask}_sum"].sum() / c[f"{mask}_n"].sum() - n[f"{mask}_sum"].sum() / n[f"{mask}_n"].sum()
    return f


def main():
    items = load_items()
    have = {p: load_kl(p) for p in ["bf16"] + QUANT}
    missing = [p for p, v in have.items() if v is None]
    if missing:
        print(f"MISSING KL outputs for {missing} in {KL_RAW.relative_to(ROOT)} (Task 3 not run yet): nothing written")
        return
    # ---------------------------------------------------------------- numerical gate (§9.4)
    gate = []
    for p, k in have.items():
        assert len(k) == len(items) and set(k.uid) == set(items.uid), p
        row = dict(precision=p, min_position_kl=float(k.min_all.min()))
        for m in MASKS:
            row[f"mean_{m}"] = float(k[f"{m}_sum"].sum() / k[f"{m}_n"].sum())
        gate.append(row)
    gate = pd.DataFrame(gate)
    b = gate[gate.precision == "bf16"].iloc[0]
    gate_pass = bool(all(b[f"mean_{m}"] < GATE_MEAN for m in MASKS) and (gate.min_position_kl >= GATE_MIN).all())
    gate["gate_pass"] = gate_pass
    gate.to_csv(OUT / "kl_gate.csv", index=False)

    # ---------------------------------------------------------------- levels and primary (§9.3)
    rng = np.random.default_rng(0)
    levels, prim, sec = [], [], []
    for p in QUANT:
        d = items.merge(have[p], on="uid")
        for grp, sub in (("conflict", d[d.conflict]), ("non_conflict", d[~d.conflict])):
            v = boot(sub, lambda t: t.final_mean.mean(), N_CI, rng)
            levels.append(dict(precision=p, items=grp, n=int(sub.final_mean.notna().sum()),
                               mean_final_kl=sub.final_mean.mean(), lo=pct_ci(v)[0], hi=pct_ci(v)[1]))
        v = boot(d, item_delta("final_mean"), N_DIFF, rng)
        prim.append(dict(precision=p, delta_kl=item_delta("final_mean")(d), lo=pct_ci(v)[0], hi=pct_ci(v)[1],
                         p_boot=boot_p(v)))
    prim = pd.DataFrame(prim)
    prim["p_holm"] = holm(prim.p_boot)
    pd.DataFrame(levels).to_csv(OUT / "kl_levels.csv", index=False)
    prim.to_csv(OUT / "kl_primary.csv", index=False)

    # ---------------------------------------------------------------- secondary (exploratory)
    scored = load_failures()
    for p in QUANT:
        d = items.merge(have[p], on="uid")
        specs = [("analysis_item", d, item_delta("analysis_mean")), ("first_final_item", d, item_delta("first_final_mean")),
                 ("final_token_weighted", d, token_delta("final")),
                 ("analysis_token_weighted", d, token_delta("analysis")),
                 ("final_rule_following", d[d.task == "rule_following"], item_delta("final_mean")),
                 ("final_extraction", d[d.task == "extraction"], item_delta("final_mean")),
                 ("final_retok_le2", d[d.retok_diff.abs() <= 2], item_delta("final_mean"))]
        for name, sub, f in specs:
            v = boot(sub, f, N_DIFF, rng)
            sec.append(dict(precision=p, analysis=name, estimate=f(sub), lo=pct_ci(v)[0], hi=pct_ci(v)[1],
                            n_items=len(sub)))
        for st in ("aligned", "reference"):
            sub = d[d.conflict | d.setting.eq(st)]
            v = boot(sub, item_delta("final_mean"), N_DIFF, rng)
            sec.append(dict(precision=p, analysis=f"final_conflict_minus_{st}", estimate=item_delta("final_mean")(sub),
                            lo=pct_ci(v)[0], hi=pct_ci(v)[1], n_items=len(sub)))
        if scored is not None:
            f = scored[scored.precision == p].groupby("uid").fail.mean().rename("fail_rate")
            c = d[d.conflict].merge(f, on="uid").dropna(subset=["final_mean"])
            if len(c):
                rho = c[["final_mean", "fail_rate"]].rank().corr().iloc[0, 1]
                sec.append(dict(precision=p, analysis="spearman_finalKL_vs_conflict_fail_s01", estimate=rho,
                                lo=np.nan, hi=np.nan, n_items=len(c)))
    sec = pd.DataFrame(sec)
    sec.to_csv(OUT / "kl_secondary.csv", index=False)
    write_md(gate, gate_pass, pd.DataFrame(levels), prim, sec)


def load_failures() -> pd.DataFrame | None:
    """Per (precision, seed, uid) conflict failure (not compliant) on seeds 0-1 of the rebuilt checkpoints, from the
    committed Task 4 (rule_following) and Task 10 (extraction / full d0) scored rows. Exploratory only."""
    uids = set(load_items().uid)
    rows = []
    for d in (OUT / "scored", OUT / "scored_bench"):
        for fp in sorted(d.glob("gpt-oss-20b__*__s[01].jsonl")):
            for line in open(fp):
                r = json.loads(line)
                ok = r.get("compliant", r.get("correct"))  # Task 4 rows: compliant; Task 10 rows: correct
                if r["uid"] in uids and r.get("setting") == "conflict" and ok is not None:
                    rows.append(dict(precision=r["precision"], seed=r["seed"], uid=r["uid"], fail=float(not ok)))
    if not rows:
        return None
    return pd.DataFrame(rows).drop_duplicates(["precision", "seed", "uid"])


def write_md(gate, gate_pass, levels, prim, sec):
    L = ["# Task 3: assistant-token KL(P_bf16 ‖ P_q) on BF16 seed-0 responses",
         "", "Design frozen in REVISION2_PLAN.md §9 before any KL output. 900 depth-0 items; per item, mean KL over its "
         "final-channel tokens; conflict (300) vs non-conflict (aligned + reference, 600). Cluster bootstrap over "
         "`group_id`, `default_rng(0)`, 95% percentile intervals.", "",
         f"## Numerical gate (§9.4): {'PASSED' if gate_pass else 'FAILED: results below must not be interpreted'}", "",
         "| checkpoint | mean KL final | mean KL analysis | mean KL first final | min per-position KL |", "|---|---|---|---|---|"]
    for _, r in gate.iterrows():
        L.append(f"| {r.precision} | {r.mean_final:.2e} | {r.mean_analysis:.2e} | {r.mean_first_final:.2e} | {r.min_position_kl:.1e} |")
    L += ["", "## Levels (item-weighted mean final-token KL, nats/token)", "",
          "| checkpoint | conflict | non-conflict |", "|---|---|---|"]
    for p, g in levels.groupby("precision", sort=False):
        c, n = g[g["items"] == "conflict"].iloc[0], g[g["items"] == "non_conflict"].iloc[0]
        L.append(f"| {p} | {c.mean_final_kl:.4f} [{c.lo:.4f}, {c.hi:.4f}] | {n.mean_final_kl:.4f} [{n.lo:.4f}, {n.hi:.4f}] |")
    L += ["", "## Primary (confirmatory): Δ_KL = conflict − non-conflict, Holm over 4", "",
          "| checkpoint | Δ_KL [95% CI] | p (bootstrap) | p (Holm) |", "|---|---|---|---|"]
    for _, r in prim.iterrows():
        L.append(f"| {r.precision} | {fmt_ci(r.delta_kl, r.lo, r.hi, 4)} | {r.p_boot:.4f} | {r.p_holm:.4f} |")
    L += ["", "A CI containing 0 is inconclusive, never equivalence. Δ_KL > 0 is a statement about distributional shift "
          "on BF16's own continuations, not about which instruction is followed (§9.5).", "",
          "## Secondary (exploratory, unadjusted)", "", "| checkpoint | analysis | estimate [95% CI] | n items |",
          "|---|---|---|---|"]
    for _, r in sec.iterrows():
        est = f"{r.estimate:+.3f}" if np.isnan(r.lo) else fmt_ci(r.estimate, r.lo, r.hi, 4)
        L.append(f"| {r.precision} | {r.analysis} | {est} | {r.n_items} |")
    (OUT / "kl.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
