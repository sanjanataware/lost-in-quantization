"""Task 3: assistant-token KL(P_bf16 || P_q) on BF16 seed-0 IHEval depth-0 responses (CPU-testable core).

Sequence = render(messages) + response_raw [+ "<|return|>" when finish_reason == "stop"], tokenized canonically with
the gpt-oss tokenizer. Prompt token counts match the recorded n_prompt_tokens exactly on all 900 rows; the response is
retokenized from text, so it can differ from the sampled ids by a few tokens (recorded per uid as `retok_diff`).

Token masks (over *predicted* positions, i.e. target index t >= 1) come from a harmony state machine adapted from
ihc/diagnostics/chat_loss_breakdown.py that also records the channel name:
  analysis      assistant content in the analysis channel (response part only)
  final         assistant content in the final channel, plus its closing <|return|>/<|end|>
  first_final   the first content token of the final channel
Only positions inside the response (t >= n_prompt) are ever masked in.

KL is exact over the full vocabulary, in float32, computed in position chunks. The math is written against a tiny
array-module adapter so the same code runs on numpy (tests) and torch (Modal).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "ihc"))

SPECIAL = ("<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|return|>", "<|call|>")
MASKS = ("analysis", "final", "first_final")
BF16_S0 = [ROOT / "responses_revision2/task4/gpt-oss-20b__bf16__s0.jsonl",
           ROOT / "responses_revision2/task10/gpt-oss-20b__bf16__s0.jsonl"]


# ---------------------------------------------------------------------------------------------- sequences
def load_items(d0_path=ROOT / "data/eval_test_d0.jsonl", paths=BF16_S0):
    """-> list of (eval row, BF16 s0 response row) for the 900 depth-0 uids, sorted by uid; prompt hashes checked."""
    d0 = {}
    with open(d0_path) as f:
        for line in f:
            r = json.loads(line)
            d0[r["uid"]] = r
    got = {}
    for p in paths:
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                if r["uid"] in d0:
                    assert r["prompt_sha"] == d0[r["uid"]]["prompt_sha"], r["uid"]
                    assert r["uid"] not in got, r["uid"]
                    got[r["uid"]] = r
    assert set(got) == set(d0), (len(got), len(d0))
    return [(d0[u], got[u]) for u in sorted(d0)]


def build_sequence(tok, ev, resp, dec):
    """-> dict(ids, n_prompt, retok_diff). Rendering matches ihc/generate.py exactly."""
    from generate import render
    prompt = render(tok, ev["messages"], True, dec)
    pi = tok(prompt, add_special_tokens=False).input_ids
    assert len(pi) == resp["n_prompt_tokens"], (ev["uid"], len(pi), resp["n_prompt_tokens"])
    raw = resp["response_raw"]
    if resp["finish_reason"] == "stop" and not raw.rstrip().endswith(("<|return|>", "<|call|>")):
        raw = raw + "<|return|>"
    oi = tok(raw, add_special_tokens=False).input_ids
    return dict(ids=pi + oi, n_prompt=len(pi), retok_diff=len(oi) - resp["n_output_tokens"])


def special_ids(tok):
    return {t: tok.convert_tokens_to_ids(t) for t in SPECIAL}


def token_masks(ids, n_prompt, sp, decode):
    """Harmony state machine. -> dict mask name -> list[bool] over target positions t = 1..len(ids)-1
    (index t-1), i.e. aligned with logits[:-1]. `decode(list[int]) -> str` names roles and channels."""
    n = len(ids)
    lab = [None] * n
    state, hdr, chan, role, first_done = "unknown", [], [], None, False
    for t, x in enumerate(ids):
        if x == sp["<|start|>"]:
            state, hdr, chan, role = "header", [], [], None
        elif x == sp["<|channel|>"]:
            if state == "header":
                role = (decode(hdr).strip().split() or ["?"])[0]
            state, chan = "channel", []
        elif x == sp["<|message|>"]:
            if state == "header":
                role = (decode(hdr).strip().split() or ["?"])[0]
            cname = (decode(chan).strip().split() or [""])[0] if state == "channel" else ""
            state = f"content:{role}:{cname}"
        elif x in (sp["<|end|>"], sp["<|return|>"], sp["<|call|>"]):
            if state == "content:assistant:final":
                lab[t] = "final"  # the stop decision belongs to the final answer
            state = "between"
        elif state == "header":
            hdr.append(x)
        elif state == "channel":
            chan.append(x)
        elif state == "content:assistant:analysis":
            lab[t] = "analysis"
        elif state == "content:assistant:final":
            lab[t] = "final"
            if not first_done and t >= n_prompt:
                lab[t], first_done = "final+first", True
    out = {m: [False] * (n - 1) for m in MASKS}
    for t in range(max(1, n_prompt), n):
        l = lab[t]
        if l is None:
            continue
        if l.startswith("analysis"):
            out["analysis"][t - 1] = True
        if l.startswith("final"):
            out["final"][t - 1] = True
        if l == "final+first":
            out["first_final"][t - 1] = True
    return out


# ---------------------------------------------------------------------------------------------- KL math
class NP:
    """numpy adapter."""
    import numpy as _np

    @staticmethod
    def f32(x):
        return NP._np.asarray(x, dtype=NP._np.float32)

    @staticmethod
    def log_softmax(x):
        m = x.max(axis=-1, keepdims=True)
        z = x - m
        return z - NP._np.log(NP._np.exp(z).sum(axis=-1, keepdims=True))

    @staticmethod
    def rowsum(x):
        return x.sum(axis=-1)

    @staticmethod
    def exp(x):
        return NP._np.exp(x)

    @staticmethod
    def cat(xs):
        return NP._np.concatenate(xs)


class TORCH:
    """torch adapter (imported lazily on the GPU container)."""

    @staticmethod
    def f32(x):
        return x.float()

    @staticmethod
    def log_softmax(x):
        import torch
        return torch.log_softmax(x, dim=-1)

    @staticmethod
    def rowsum(x):
        return x.sum(dim=-1)

    @staticmethod
    def exp(x):
        return x.exp()

    @staticmethod
    def cat(xs):
        import torch
        return torch.cat(xs)


def kl_rows(logits_p, logits_q, xp=NP, chunk=1024):
    """Per-position KL(softmax(p) || softmax(q)) in float32, over the full vocabulary, in position chunks.
    logits_*: [T, V]. Returns [T]."""
    outs = []
    for s in range(0, logits_p.shape[0], chunk):
        lp = xp.log_softmax(xp.f32(logits_p[s:s + chunk]))
        lq = xp.log_softmax(xp.f32(logits_q[s:s + chunk]))
        outs.append(xp.rowsum(xp.exp(lp) * (lp - lq)))
    return xp.cat(outs)


def summarize(kl, masks):
    """kl: per-position list/array aligned with masks (length T-1). -> {mask: (sum, n, max)} plus 'min_all'."""
    kl = [float(v) for v in kl]
    out = {"min_all": min(kl) if kl else 0.0}
    for m in MASKS:
        vals = [v for v, b in zip(kl, masks[m]) if b]
        out[m] = dict(sum=sum(vals), n=len(vals), max=max(vals) if vals else None)
    return out
