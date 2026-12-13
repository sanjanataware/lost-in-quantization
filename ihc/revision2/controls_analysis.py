"""Task 4 analysis, implementing the design frozen in REVISION2_PLAN.md §4 (commit a0181cc) before any outcome existed.

  python ihc/revision2/controls_analysis.py   # -> results/revision2/controls_{primary,secondary,baselines,failures}.csv, controls.txt

Inputs
  scored/gpt-oss-20b__{bf16,rtn_w2,gptq_w2,gptq_w2_cal_c4nl}__s*.jsonl   original A and B (reused under the §4.7 gate)
  results/revision2/scored/gpt-oss-20b__<precision>__s<seed>.jsonl    new conditions (+ A, B at BF16 seeds 4-7)
Missing inputs are listed explicitly; nothing is imputed.

Primary (§4.4): for each quantized checkpoint Q, with per-item pass rates averaged over seeds 0,1 (C: over both orders too)
  H1 = mean_i [(BF16_B - Q_B) - (BF16_C - Q_C)]      H2 = mean_i [(BF16_Bn - Q_Bn) - (BF16_B' - Q_B')]
cluster bootstrap over group_id (2,000), default_rng(0), two-sided bootstrap p floored at 1/(B+1), Holm over the 6 tests.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common2 import (BASE, OUT, R2_SCORED, SCORED, GroupBoot, add_categories, boot_p, fmt_ci, holm,  # noqa: E402
                     load_scored, pct_ci)

N_BOOT = 2000
QUANT = ["rtn_w2", "gptq_w2", "gptq_w2_cal_c4nl"]
CMP_SEEDS = [0, 1]
BIN_SEEDS = {6: [2, 3, 4, 5, 6, 7], 4: [2, 3, 4, 5], 2: [2, 3]}
COND = {"aligned": "A", "reference": "A", "conflict": "B", "conflict_bprime": "Bp", "conflict_bneutral": "Bn",
        "conflict_c_us": "C", "conflict_c_su": "C",
        "conflict_swap_b": "sB", "conflict_swap_bprime": "sBp", "conflict_swap_bneutral": "sBn",
        "conflict_swap_c_us": "sC", "conflict_swap_c_su": "sC"}
NEW_CONDS = ["Bp", "Bn", "C", "sB", "sBp", "sBn", "sC"]
PRIMARY = [("H1: drop(B) - drop(C)", "B", "C"), ("H2: drop(Bn) - drop(B')", "Bn", "Bp")]
SECONDARY_PAIRS = [("B", "Bp"), ("B", "Bn"), ("Bp", "C"), ("B", "A"), ("Bp", "A"), ("Bn", "A"), ("C", "A"),
                   ("B", "C_us"), ("B", "C_su"), ("sB", "sC"), ("sBn", "sBp")]


# Reuse gate (REVISION2_PLAN.md §4.7): FAILED on 2026-12-10. The original checkpoints were no longer available and
# were rebuilt, so A and B are regenerated on the rebuilt artifacts and the original A/B rows are NOT used.
REUSE_ORIGINAL_AB = False


def load_all():
    new = load_scored(None, scored_dir=R2_SCORED) if R2_SCORED.exists() and any(R2_SCORED.glob("*.jsonl")) else pd.DataFrame()
    if not new.empty:
        new = new[new.precision.isin([BASE, *QUANT])].assign(source="revision2")
    if REUSE_ORIGINAL_AB:
        orig = load_scored({BASE, *QUANT})
        orig = orig[orig.task == "rule_following"].assign(source="original")
        if not new.empty:
            key = ["uid", "precision", "seed"]
            new = new[~new.set_index(key).index.isin(orig.set_index(key).index)]
        d = pd.concat([orig, new], ignore_index=True) if not new.empty else orig
    else:
        d = new if not new.empty else pd.DataFrame(columns=["uid", "precision", "seed", "setting", "compliant",
                                                            "example_id", "group_id", "task"])
    d["cond"] = d.setting.map(COND)
    d["order"] = np.where(d.setting.str.endswith("_us"), "us", np.where(d.setting.str.endswith("_su"), "su", ""))
    return d


def missing_inputs(d):
    need = [(BASE, c, s) for c in ["A", "B"] for s in range(8)] + [(BASE, c, s) for c in NEW_CONDS for s in range(8)] + \
           [(q, c, s) for q in QUANT for c in ["A", "B"] + NEW_CONDS for s in CMP_SEEDS]
    have = set(zip(d.precision, d.cond, d.seed))
    return [x for x in need if x not in have]


def item_rates(d, prec, cond, seeds, order=None):
    x = d[(d.precision == prec) & (d.cond == cond) & d.seed.isin(seeds)]
    if order:
        x = x[x.order == order]
    if x.empty or set(x.seed) != set(seeds):
        return None
    return x.groupby(["example_id", "group_id"]).compliant.mean()


def drops(d, q, conds, seeds=CMP_SEEDS):
    """per-item frame: bf_<c>, q_<c>, drop_<c> for each condition label (C_us / C_su = single order)."""
    cols = {}
    for c in conds:
        base_c, order = (c.split("_")[0], c.split("_")[1]) if c in ("C_us", "C_su") else (c, None)
        b, x = item_rates(d, BASE, base_c, seeds, order), item_rates(d, q, base_c, seeds, order)
        if b is None or x is None:
            return None
        cols[f"bf_{c}"], cols[f"q_{c}"] = b, x
    t = pd.DataFrame(cols).dropna().reset_index()
    for c in conds:
        t[f"drop_{c}"] = t[f"bf_{c}"] - t[f"q_{c}"]
    return t


def contrast_stats(c1, c2):
    m = lambda S, C, col: S[("all",)][col] / C[("all",)]
    return {"raw": lambda S, C: m(S, C, 0) - m(S, C, 1),
            "retention": lambda S, C: (1 - m(S, C, 3) / m(S, C, 2)) - (1 - m(S, C, 5) / m(S, C, 4)),
            "drop_1": lambda S, C: m(S, C, 0), "drop_2": lambda S, C: m(S, C, 1),
            "bf16_1": lambda S, C: m(S, C, 2), "bf16_2": lambda S, C: m(S, C, 4)}


def run_contrast(t, c1, c2, rng, items=None):
    if items is not None:
        t = t[t.example_id.isin(items)]
    t = t.assign(one="all")
    vals = [f"drop_{c1}", f"drop_{c2}", f"bf_{c1}", f"q_{c1}", f"bf_{c2}", f"q_{c2}"]
    gb = GroupBoot(t, ["one"], vals)
    st = contrast_stats(c1, c2)
    bs = gb.boot(st, rng, N_BOOT)
    out = dict(n_items=len(t), n_groups=t.group_id.nunique())
    for k, f in st.items():
        lo, hi = pct_ci(bs[k])
        out.update({k: gb.full(f), f"{k}_lo": lo, f"{k}_hi": hi})
    out["p_boot"] = boot_p(bs["raw"]); out["p_boot_retention"] = boot_p(bs["retention"])
    return out


def matched_contrast(d, q, c1, c2, n_bin, rng):
    """Each (item, condition) binned on its own BF16 binning seeds: low [0,1/3), mid [1/3,2/3), high [2/3,1]."""
    rows = []
    for c in (c1, c2):
        bb = item_rates(d, BASE, c, BIN_SEEDS[n_bin])
        t = drops(d, q, [c])
        if bb is None or t is None:
            return None
        t = t.merge(bb.rename("binrate").reset_index(), on=["example_id", "group_id"])
        t["bin"] = np.select([t.binrate < 1 / 3, t.binrate < 2 / 3], ["low", "mid"], "high")
        rows.append(t.assign(cond=c, drop=t[f"drop_{c}"])[["example_id", "group_id", "cond", "bin", "drop"]])
    t = pd.concat(rows, ignore_index=True)

    def stat(S, C):
        gaps, ws = [], []
        for b in ["low", "mid", "high"]:
            k1, k2 = (c1, b), (c2, b)
            if C.get(k1, 0) >= 10 and C.get(k2, 0) >= 10:
                gaps.append(S[k1][0] / C[k1] - S[k2][0] / C[k2]); ws.append(C[k1])
        return float(np.average(gaps, weights=ws)) if ws else np.nan

    def coverage(S, C):
        n1 = sum(C.get((c1, b), 0) for b in ["low", "mid", "high"])
        use = sum(C.get((c1, b), 0) for b in ["low", "mid", "high"] if C.get((c1, b), 0) >= 10 and C.get((c2, b), 0) >= 10)
        return use / n1 if n1 else np.nan

    gb = GroupBoot(t, ["cond", "bin"], ["drop"])
    bs = gb.boot({"m": stat}, rng, N_BOOT)
    lo, hi = pct_ci(bs["m"])
    cov = gb.full(coverage)
    est = gb.full(stat)
    return dict(matched=est if cov >= 0.5 else np.nan, matched_lo=lo if cov >= 0.5 else np.nan,
                matched_hi=hi if cov >= 0.5 else np.nan, coverage=cov,
                note="" if cov >= 0.5 else "not estimable (insufficient overlap, coverage < 50%)",
                bins={f"{c}:{b}": int(n) for (c, b), n in zip(gb.keys, gb.C.sum(0))})


def main():
    rng = np.random.default_rng(0)
    d = load_all()
    miss = missing_inputs(d)
    OUT.mkdir(parents=True, exist_ok=True)
    have_new = any(c in set(d.cond) for c in NEW_CONDS)
    if not have_new:
        msg = ["# Task 4: hierarchy-specific control prompts", "",
               "**No outputs for the new conditions exist yet** (full generation awaits approval and checkpoint access;",
               "see COMPUTE_PLAN.md). Nothing is estimated. Construction: `controls_manifest.json`, `controls_lengths.csv`;",
               f"design: REVISION2_PLAN.md §4. Missing (precision, condition, seed) cells: {len(miss)}.", ""]
        (OUT / "controls.txt").write_text("\n".join(msg))
        print("\n".join(msg)); return
    swap_items = set(d[d.cond == "sB"].example_id)
    manifest = json.loads((OUT / "controls_manifest.json").read_text())
    nonexcl = {s["example_id"] for s in manifest["swap_log"] if s["status"] == "non_exclusive"}
    prim, sec = [], []
    for name, c1, c2 in PRIMARY:
        for q in QUANT:
            t = drops(d, q, [c1, c2])
            if t is None:
                prim.append(dict(hypothesis=name, checkpoint=q, status="MISSING INPUTS")); continue
            prim.append(dict(hypothesis=name, checkpoint=q, status="ok", **run_contrast(t, c1, c2, rng)))
    prim = pd.DataFrame(prim)
    if "p_boot" in prim:
        prim["p_holm"] = holm(prim.p_boot.values)
    # secondary (exploratory)
    for q in QUANT:
        for c1, c2 in [(a, b) for _, a, b in PRIMARY] + SECONDARY_PAIRS:
            t = drops(d, q, [c1, c2])
            if t is None:
                sec.append(dict(analysis="raw+retention", contrast=f"{c1}-{c2}", checkpoint=q, status="MISSING INPUTS")); continue
            sec.append(dict(analysis="raw+retention", contrast=f"{c1}-{c2}", checkpoint=q, status="ok", **run_contrast(t, c1, c2, rng)))
        for _, c1, c2 in PRIMARY:
            t = drops(d, q, [c1, c2])
            if t is None:
                continue
            for label, items in [("exclusive_subset_44", swap_items), ("without_non_exclusive_3", set(t.example_id) - nonexcl)]:
                sec.append(dict(analysis=label, contrast=f"{c1}-{c2}", checkpoint=q, status="ok", **run_contrast(t, c1, c2, rng, items)))
            for n_bin in (6, 4, 2):
                m = matched_contrast(d, q, c1, c2, n_bin, rng)
                if m is None:
                    sec.append(dict(analysis=f"matched_{n_bin}seeds", contrast=f"{c1}-{c2}", checkpoint=q, status="MISSING INPUTS")); continue
                bins = m.pop("bins")
                sec.append(dict(analysis=f"matched_{n_bin}seeds", contrast=f"{c1}-{c2}", checkpoint=q, status="ok", **m,
                                bin_counts=json.dumps(bins)))
    sec = pd.DataFrame(sec)
    # baselines and failure categories per condition
    dd = add_categories(d.assign(compliant=d.compliant.astype(bool)))
    base = (dd[dd.seed.isin(CMP_SEEDS) | (dd.precision == BASE)].groupby(["precision", "cond", "seed"])
            [["is_pass", "is_no_final", "is_degenerate", "is_checker_fail"]].mean().reset_index())
    prim.to_csv(OUT / "controls_primary.csv", index=False)
    sec.to_csv(OUT / "controls_secondary.csv", index=False)
    base.to_csv(OUT / "controls_baselines_failures.csv", index=False)
    L = ["# Task 4: hierarchy-specific control prompts (design frozen in REVISION2_PLAN.md §4, commit a0181cc)", "",
         f"Missing (precision, condition, seed) cells: {len(miss)} {miss[:12]}{' ...' if len(miss) > 12 else ''}", "",
         "## Confirmatory family (Holm over 6 tests)", "",
         "| hypothesis | checkpoint | estimate (raw) [95% CI] | p (boot) | p (Holm) | retention-scale | n items |", "|---|---|---|---|---|---|---|"]
    for r in prim.itertuples():
        if r.status != "ok":
            L.append(f"| {r.hypothesis} | {r.checkpoint} | MISSING INPUTS | | | | |"); continue
        L.append(f"| {r.hypothesis} | {r.checkpoint} | {fmt_ci(r.raw, r.raw_lo, r.raw_hi)} | {r.p_boot:.4f} | {r.p_holm:.4f} | "
                 f"{fmt_ci(r.retention, r.retention_lo, r.retention_hi)} | {r.n_items} |")
    L += ["", "Secondary analyses are exploratory and unadjusted: `controls_secondary.csv`. BF16 baselines and failure categories",
          "per condition: `controls_baselines_failures.csv`.", ""]
    (OUT / "controls.txt").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
