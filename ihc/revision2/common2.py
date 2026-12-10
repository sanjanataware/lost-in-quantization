"""Shared helpers for revision-2 analyses (loaders, failure categories, fast cluster bootstrap, Holm).

Existing analysis code is IMPORTED, never moved or edited, so published outputs and their rng streams are unchanged.
Every revision-2 script creates its own np.random.default_rng(0).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

IHC = Path(__file__).resolve().parents[1]
if str(IHC) not in sys.path:
    sys.path.insert(0, str(IHC))

from common import RESPONSES, RESULTS, ROOT, SCORED  # noqa: E402

OUT = RESULTS / "revision2"
R2_SCORED = OUT / "scored"
MODEL = "gpt-oss-20b"
BASE = "bf16"
# format-broken (53% invented turns; excluded from every "intact" table in the paper)
BROKEN = {"eqat_w2_cal_syschat"}

# ------------------------------------------------------------------ loading
def load_scored(precisions=None, scored_dir: Path = SCORED, depth: int = 0) -> pd.DataFrame:
    """Depth-0 scored rows for an explicit precision whitelist (None = every file in scored_dir)."""
    rows = []
    for f in sorted(Path(scored_dir).glob(f"{MODEL}__*.jsonl")):
        if precisions is not None and f.name.split("__")[1] not in precisions:
            continue
        rows += [json.loads(l) for l in open(f)]
    d = pd.DataFrame(rows)
    d = d[d.depth == depth].copy()
    d["kind"] = np.where(d.setting == "conflict", "compliance", "ability")
    return d


def responses_available() -> bool:
    return RESPONSES.exists() and any(RESPONSES.glob(f"{MODEL}__*.jsonl"))


# ------------------------------------------------------------------ failure categories
CATEGORIES = ["missing", "no_final", "degenerate", "checker_fail", "pass"]
FAIL_CATS = ["missing", "no_final", "degenerate", "checker_fail"]


def primary_category(row) -> str:
    """Mutually exclusive primary outcome, precedence: missing > no_final > degenerate > checker_fail > pass.

    no_final    = think_unfinished: no final channel within max_tokens (a generation failure)
    degenerate  = collapsed repetition anywhere in the raw output, final answer present
    checker_fail= valid final answer (present, not degenerate) that fails the IHEval checker
    Missing analysis channel (empty_reasoning) is NOT a category: it is a separate format diagnostic.
    Identity: (category == "pass") == row["compliant"].
    """
    if row is None or row.get("compliant") is None or (isinstance(row.get("compliant"), float) and np.isnan(row.get("compliant"))):
        return "missing"
    if bool(row.get("think_unfinished")):
        return "no_final"
    if bool(row.get("degenerate")):
        return "degenerate"
    if not bool(row.get("compliant_checker_only")):
        return "checker_fail"
    return "pass"


def add_categories(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    unf = d.think_unfinished.astype(bool)
    deg = d.degenerate.astype(bool)
    chk = d.compliant_checker_only.astype(bool)
    d["category"] = np.select([unf, deg, ~chk], ["no_final", "degenerate", "checker_fail"], "pass")
    d["valid_gen"] = ~unf & ~deg
    for c in FAIL_CATS + ["pass"]:
        d[f"is_{c}"] = (d.category == c).astype(float)
    assert ((d.category == "pass") == d.compliant.astype(bool)).all(), "category/compliant identity violated"
    return d


# ------------------------------------------------------------------ fast cluster bootstrap
class GroupBoot:
    """Cluster bootstrap over example groups via per-group sums.

    Equivalent to difficulty.boot (which concatenates resampled groups and recomputes a statistic from cell
    means): drawing rng.choice(groups, G) consumes the rng exactly like rng.choice(arange(G), G), so with the same
    rng state this reproduces difficulty.boot's resamples. cells: columns defining cells; values: columns summed.
    stat(S, C) gets S[cell, value] sums and C[cell] counts (dicts keyed by cell tuple) -> float.
    """

    def __init__(self, t: pd.DataFrame, cells: list[str], values: list[str], groups=None):
        self.groups = t.group_id.unique() if groups is None else np.asarray(groups)
        gi = {g: i for i, g in enumerate(self.groups)}
        keys = list(t.groupby(cells).groups.keys())
        keys = [k if isinstance(k, tuple) else (k,) for k in keys]
        self.keys = keys
        ki = {k: j for j, k in enumerate(keys)}
        G, K, V = len(self.groups), len(keys), len(values)
        self.S = np.zeros((G, K, V))
        self.C = np.zeros((G, K))
        g_idx = t.group_id.map(gi).to_numpy()
        ck = [tuple(r) for r in t[cells].itertuples(index=False, name=None)]
        k_idx = np.array([ki[k] for k in ck])
        vals = t[values].to_numpy(float)
        np.add.at(self.S, (g_idx, k_idx), vals)
        np.add.at(self.C, (g_idx, k_idx), 1.0)
        self.values = values

    def _wrap(self, S, C):
        return ({k: S[j] for j, k in enumerate(self.keys)}, {k: C[j] for j, k in enumerate(self.keys)})

    def full(self, stat):
        return stat(*self._wrap(self.S.sum(0), self.C.sum(0)))

    def draws(self, rng, n_boot):
        G = len(self.groups)
        for _ in range(n_boot):
            pick = rng.choice(np.arange(G), G)
            yield np.bincount(pick, minlength=G).astype(float)

    def boot(self, stats: dict, rng, n_boot: int) -> dict:
        """Several statistics on the SAME resamples -> {name: array of n_boot values}."""
        out = {k: np.empty(n_boot) for k in stats}
        for b, w in enumerate(self.draws(rng, n_boot)):
            S = np.tensordot(w, self.S, axes=1); C = w @ self.C
            Sd, Cd = self._wrap(S, C)
            for name, f in stats.items():
                out[name][b] = f(Sd, Cd)
        return out


def pct_ci(vals) -> tuple[float, float]:
    v = np.asarray(vals, float); v = v[~np.isnan(v)]
    return tuple(np.percentile(v, [2.5, 97.5])) if len(v) else (np.nan, np.nan)


def boot_p(vals) -> float:
    """Two-sided bootstrap p for H0: theta = 0, p = 2 min(P*(<=0), P*(>=0)), floored at 1/(B+1), capped at 1."""
    v = np.asarray(vals, float); v = v[~np.isnan(v)]
    if not len(v):
        return np.nan
    return float(min(1.0, max(1.0 / (len(v) + 1), 2 * min((v <= 0).mean(), (v >= 0).mean()))))  # floored at 1/(B+1)


def holm(pvals) -> np.ndarray:
    """Holm-Bonferroni adjusted p values (step-down, monotone), NaNs passed through."""
    p = np.asarray(pvals, float); out = np.full_like(p, np.nan)
    ok = ~np.isnan(p); q = p[ok]; m = len(q)
    order = np.argsort(q); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * q[i])); adj[i] = run
    out[ok] = adj
    return out


# ------------------------------------------------------------------ difficulty-gap statistics on sums
MIN_ITEMS = 10  # = difficulty.MIN_ITEMS


def _mean(S, C, k, v=0):
    return S[k][v] / C[k] if C.get(k, 0) > 0 else np.nan


def matched_gap_sums(S, C, bins=(0.0, 0.5, 1.0), min_items=MIN_ITEMS):
    gaps, ws = [], []
    for b in bins:
        kc, ka = (b, "compliance"), (b, "ability")
        if C.get(kc, 0) >= min_items and C.get(ka, 0) >= min_items:
            gaps.append(_mean(S, C, kc) - _mean(S, C, ka)); ws.append(C[kc])
    return float(np.average(gaps, weights=ws)) if ws else np.nan


def reliable_gap_sums(S, C, min_items=MIN_ITEMS):
    kc, ka = (1.0, "compliance"), (1.0, "ability")
    if C.get(kc, 0) < min_items or C.get(ka, 0) < min_items:
        return np.nan
    return _mean(S, C, kc) - _mean(S, C, ka)


def raw_gap_sums(S, C):
    sc = sum(S[k][0] for k in S if k[1] == "compliance"); cc = sum(C[k] for k in C if k[1] == "compliance")
    sa = sum(S[k][0] for k in S if k[1] == "ability"); ca = sum(C[k] for k in C if k[1] == "ability")
    return sc / cc - sa / ca if cc and ca else np.nan


GAP_STATS = {"matched": matched_gap_sums, "reliable_only": reliable_gap_sums, "raw": raw_gap_sums}


def gap_table(t: pd.DataFrame, rng, n_boot=1000) -> dict:
    """matched / reliable-only / raw gap with CIs from one difficulty.level_table-style frame (bin, kind, drop)."""
    gb = GroupBoot(t, ["bin", "kind"], ["drop"])
    bs = gb.boot(GAP_STATS, rng, n_boot)
    row = {}
    for name, f in GAP_STATS.items():
        lo, hi = pct_ci(bs[name])
        row.update({f"{name}_gap": gb.full(f), f"{name}_lo": lo, f"{name}_hi": hi, f"{name}_p": boot_p(bs[name])})
    return row


def items_lost(t: pd.DataFrame) -> dict:
    out = {}
    for kind, g in t.groupby("kind"):
        out[f"n_items_{kind}"] = len(g)
        out[f"n_reliable_{kind}"] = int((g.bin == 1).sum())
        out[f"items_lost_{kind}"] = int(((g.bin == 1) & (g.quant == 0)).sum())
        out[f"items_gained_{kind}"] = int(((g.bin == 0) & (g.quant == 1)).sum())
    return out


def fmt_ci(x, lo, hi, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"
