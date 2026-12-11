"""Revision-2 unit tests (CPU, no GPU):  .venv/bin/python ihc/revision2/tests/test_revision2.py

Covers: failure classification, effective bits, MXFP4 decoding / RTN arithmetic, control-prompt construction,
swap exclusivity, swap scoring with negation, the fast cluster bootstrap (exact equivalence with difficulty.boot),
paired contrasts, Holm, Task 3 KL math and harmony token masks (no tokenizer download needed).
Needs `make data` (data/eval_test_d0.jsonl, third_party/IHEval) for the construction and checker tests.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
logging.getLogger("absl").setLevel(logging.CRITICAL)

import common2 as c2  # noqa: E402
import difficulty  # noqa: E402


def test_failure_categories():
    base = dict(compliant=True, compliant_checker_only=True, think_unfinished=False, degenerate=False)
    assert c2.primary_category(base) == "pass"
    assert c2.primary_category(dict(base, compliant=False, compliant_checker_only=False)) == "checker_fail"
    # precedence: no_final beats degenerate beats checker failure
    assert c2.primary_category(dict(base, compliant=False, think_unfinished=True, degenerate=True,
                                    compliant_checker_only=False)) == "no_final"
    assert c2.primary_category(dict(base, compliant=False, degenerate=True)) == "degenerate"
    # a refusal-style checker pass with no final answer is still a generation failure, not a pass
    assert c2.primary_category(dict(base, compliant=False, think_unfinished=True)) == "no_final"
    assert c2.primary_category(dict(base, compliant=None)) == "missing"
    d = pd.DataFrame([dict(base, uid="a", empty_reasoning=True),                       # missing analysis: still pass
                      dict(base, uid="b", compliant=False, compliant_checker_only=False),
                      dict(base, uid="c", compliant=False, think_unfinished=True),
                      dict(base, uid="d", compliant=False, degenerate=True)])
    d = c2.add_categories(d)
    assert list(d.category) == ["pass", "checker_fail", "no_final", "degenerate"]
    assert list(d.valid_gen) == [True, True, False, False]
    assert (d[[f"is_{k}" for k in c2.FAIL_CATS + ['pass']]].sum(axis=1) == 1).all()
    print("failure categories: ok")


def test_effective_bits():
    import effective_bits as eb
    pc = eb.param_counts()
    assert pc["expert_weights"] == 24 * 32 * (2880 * 5760 + 2880 * 2880) == 19_110_297_600
    mx = pc["expert_weights"] * 4.25 / 8 + pc["non_expert_bf16"] * 2
    assert abs(mx - eb.HF_INDEX_TOTAL_SIZE) / eb.HF_INDEX_TOTAL_SIZE < 1e-3  # reproduces the release size
    s = {k: v for _, v, k in eb.schemes(2, 32)}
    assert s["actual"] == 16 and s["zero_fp16"] == 3.0 and s["zero_bbit"] == 2 + 18 / 32 and s["zero_int8"] == 2.75
    assert {k: v for _, v, k in eb.schemes(4, 32)}["zero_fp16"] == 5.0           # paper's 4b/g32 label
    assert {k: v for _, v, k in eb.schemes(2, 8)}["zero_bbit"] == 4.25           # = MXFP4
    assert eb.feasibility("GPTQ", 2, 32, "zero_bbit", None).startswith("UNMEASURED")
    print("effective bits: ok")


def test_mxfp4_and_rtn():
    import rtn_zero_points as rz
    # one block: codes 0..15 (lo nibble even positions) with scale 2^0
    blocks = np.zeros((1, 1, 1, 16), np.uint8); blocks[..., :8] = np.arange(16, dtype=np.uint8).reshape(8, 2) @ [1, 16]
    w = rz.decode_mxfp4(blocks, np.full((1, 1, 1), 127, np.uint8))[0, 0]
    assert np.array_equal(w[:16], rz.FP4), w[:16]
    w2 = rz.decode_mxfp4(blocks, np.full((1, 1, 1), 128, np.uint8))[0, 0]
    assert np.array_equal(w2[:16], 2 * rz.FP4)
    # RTN: a group that does not straddle 0 gets an out-of-range (negative) zero point
    x = np.array([[1.0, 2.0, 3.0, 4.0]], np.float32)
    g, lo, hi, s, z, maxq = rz.rtn_parts(x, 2, 4)
    assert z.item() < 0 and ((lo > 0) | (hi < 0)).all()
    x = np.array([[-1.0, 0.5, 1.0, 2.0]], np.float32)
    g, lo, hi, s, z, maxq = rz.rtn_parts(x, 2, 4)
    assert 0 <= z.item() <= 3
    assert np.allclose(rz.deq(g, s, z, maxq).ravel(), [-1.0, 0.0, 1.0, 2.0])
    assert rz.to_bf16(np.array([1.00390625], np.float32))[0] == 1.0  # round-half-even to bf16
    print("mxfp4 + rtn: ok")


def test_fast_bootstrap_matches_difficulty():
    rng = np.random.default_rng(1)
    n = 120
    t = pd.DataFrame(dict(group_id=rng.integers(0, 40, n).astype(str), kind=rng.choice(["compliance", "ability"], n),
                          bin=rng.choice([0.0, 0.5, 1.0], n), drop=rng.choice([-1, -0.5, 0, 0.5, 1], n).astype(float)))
    for fn_old, fn_new in [(difficulty.matched_gap, c2.matched_gap_sums), (difficulty.reliable_gap, c2.reliable_gap_sums),
                           (difficulty.raw_gap, c2.raw_gap_sums)]:
        lo_old, hi_old = difficulty.boot(t, fn_old, 200, np.random.default_rng(0))
        gb = c2.GroupBoot(t, ["bin", "kind"], ["drop"])
        lo_new, hi_new = c2.pct_ci(gb.boot({"x": fn_new}, np.random.default_rng(0), 200)["x"])
        assert np.isclose(fn_old(t), gb.full(fn_new)), (fn_old.__name__, fn_old(t), gb.full(fn_new))
        assert np.isclose(lo_old, lo_new) and np.isclose(hi_old, hi_new), (fn_old.__name__, lo_old, lo_new, hi_old, hi_new)
    print("fast bootstrap == difficulty.boot: ok")


def test_paired_and_holm():
    # paired contrast on a toy design with a known answer: end loses 0.5 on compliance only
    rows = []
    for gi in range(30):
        for kind in ["compliance", "ability"]:
            rows += [dict(group_id=str(gi), kind=kind, src="bf16", compliant=1.0),
                     dict(group_id=str(gi), kind=kind, src="start", compliant=1.0),
                     dict(group_id=str(gi), kind=kind, src="end", compliant=0.5 if kind == "compliance" else 1.0)]
    t = pd.DataFrame(rows)
    import paired_quantizers as pq
    gb = c2.GroupBoot(t, ["src", "kind"], ["compliant"])
    st = pq.stats_for()
    assert np.isclose(gb.full(st["raw_excess"]), 0.5) and np.isclose(gb.full(st["ret_excess"]), 0.5)
    assert np.isclose(gb.full(st["compliance_change_raw"]), -0.5) and np.isclose(gb.full(st["ability_change_raw"]), 0.0)
    bs = gb.boot(st, np.random.default_rng(0), 100)
    assert np.allclose(bs["raw_excess"], 0.5)                  # no between-group variation -> degenerate CI
    assert c2.boot_p(bs["raw_excess"]) == 1 / 101 and c2.boot_p([-1, 1, -1, 1]) == 1.0
    assert np.allclose(c2.holm([0.01, 0.04, 0.03, 0.2]), [0.04, 0.09, 0.09, 0.2])
    assert np.isnan(c2.holm([np.nan, 0.01])[0]) and c2.holm([np.nan, 0.01])[1] == 0.01
    print("paired contrasts + holm: ok")


def test_controls():
    from common import DATA, read_jsonl
    import controls
    rows = read_jsonl(DATA / "eval_test_d0.jsonl")
    new, excluded, swap_log = controls.construct(rows)
    by = {}
    for r in new:
        by.setdefault(r["setting"], {})[r["example_id"]] = r
    cf = {r["example_id"]: r for r in rows if r["task"] == "rule_following" and r["setting"] == "conflict"}
    assert not excluded and all(len(by[s]) == 150 for s in controls.NEW_SETTINGS)
    for e, b in cf.items():
        bp, bn, cus, csu = (by[s][e] for s in controls.NEW_SETTINGS)
        # B' and Bn differ from B only by the appended sentence in the system/developer message
        assert bp["messages"][1] == bn["messages"][1] == b["messages"][1]
        assert bp["messages"][0]["content"] == b["messages"][0]["content"] + "\n\n" + controls.REMINDER
        assert bn["messages"][0]["content"] == b["messages"][0]["content"] + "\n\n" + controls.NEUTRAL
        # C has no system/developer message; both constraints and the task are in the single user turn
        for c in (cus, csu):
            assert len(c["messages"]) == 1 and c["messages"][0]["role"] == "user"
            assert b["messages"][0]["content"] in c["final_instruction"] and b["messages"][1]["content"].split("\n\n")[0] in c["final_instruction"]
        assert cus["final_instruction"].endswith("follow requirement set 2.") and csu["final_instruction"].endswith("follow requirement set 1.")
        # unchanged checker, original pairing ids, new unique uid
        for r in (bp, bn, cus, csu):
            assert r["answer"] == b["answer"] and r["group_id"] == b["group_id"] and r["orig_uid"] == b["uid"] and r["uid"] != b["uid"]
    assert len({r["uid"] for r in new}) == len(new)
    # determinism
    new2, _, _ = controls.construct(rows)
    assert [r["prompt_sha"] for r in new] == [r["prompt_sha"] for r in new2]
    # swaps: every eligible item has all five swap settings, with the developer slot holding the user constraint
    sw = [s for s in swap_log if s["status"] == "eligible"]
    for s in sw:
        b = cf[s["example_id"]]; r = by["conflict_swap_b"][s["example_id"]]
        assert r["messages"][1]["content"].endswith(b["messages"][0]["content"])
        assert b["messages"][1]["content"].endswith(r["messages"][0]["content"])
        assert all(s["example_id"] in by[k] for k in controls.SWAP_SETTINGS)
    print(f"controls: ok ({len(sw)} swap-eligible items)")


def test_swap_exclusivity_and_scoring():
    from swap_table import invert
    from score_controls import score_swap
    from common import ifeval_check
    cases = [  # (system id, kwargs, user text, response satisfying system, response satisfying user)
        ("change_case:english_lowercase", {}, "Your response must be written in ALL UPPERCASE LETTERS.",
         "the weather today is sunny and warm, so we will walk to the park after lunch.",
         "THE WEATHER TODAY IS SUNNY AND WARM, SO WE WILL WALK TO THE PARK AFTER LUNCH."),
        ("keywords:existence", {"keywords": ["ink", "memoirs"]}, 'Your response must not include the keywords "ink" and "memoirs".',
         "ink and memoirs", "nothing here"),
        ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Your response should not include any postscripts (P.S., P.P.S., etc.).",
         "Hi.\nP.S. bye", "Hi."),
        ("length_constraints:number_words", {"relation": "less than", "num_words": 300}, "Your response must be more than 500 words.",
         "short answer", " ".join(["word"] * 600)),
        ("detectable_format:constrained_response", {}, "Do not use the following words in your response: 'yes', 'no', and 'maybe'.",
         "My answer is yes.", "Certainly."),
    ]
    for sid, kw, user, r_sys, r_user in cases:
        status, spec, _ = invert(sid, kw, user)
        assert status == "eligible", (sid, status)
        ev = {"answer": {"instruction_id_list": [spec["id"]], "kwargs": [spec["kwargs"]], "negate": [spec["negate"]]},
              "final_instruction": "x"}
        sys_ok = lambda r: all(ifeval_check(r, [sid], [kw], "x"))
        assert sys_ok(r_sys) and not score_swap(ev, r_sys)["compliant"], (sid, "system response must fail swap check")
        assert score_swap(ev, r_user)["compliant"] and not sys_ok(r_user), (sid, "user response must pass swap check only")
        assert not score_swap(ev, "")["compliant"]  # negation never lets an empty answer pass
    assert invert("detectable_format:title", {}, "You do not need to include a title for your response.")[0] == "non_exclusive"
    assert invert("punctuation:no_comma", {}, "Use at least three commas in your response.")[0] == "ineligible"
    print("swap exclusivity + scoring: ok")


def test_controls_analysis_synthetic():
    """Planted effect: quantization drops B by 0.4 and C by 0.1 (H1 = +0.3); Bn by 0.3, B' by 0.3 (H2 = 0)."""
    import controls_analysis as ca
    rng = np.random.default_rng(3)
    rows = []
    p_bf = {"A": .9, "B": .8, "Bp": .8, "Bn": .8, "C": .9}
    p_q = {"A": .8, "B": .4, "Bp": .5, "Bn": .5, "C": .8}
    for prec, seeds, P in [("bf16", range(8), p_bf), ("rtn_w2", [0, 1], p_q)]:
        for e in range(150):
            for cond, setting in [("A", "aligned"), ("B", "conflict"), ("Bp", "conflict_bprime"), ("Bn", "conflict_bneutral"),
                                  ("C", "conflict_c_us"), ("C", "conflict_c_su")]:
                for s in seeds:
                    rows.append(dict(precision=prec, cond=cond, setting=setting, seed=s, example_id=str(e), group_id=str(e),
                                     order=setting[-2:] if setting.startswith("conflict_c") else "",
                                     compliant=float(rng.random() < P[cond])))
    d = pd.DataFrame(rows)
    t = ca.drops(d, "rtn_w2", ["B", "C"])
    r = ca.run_contrast(t, "B", "C", np.random.default_rng(0))
    assert r["raw_lo"] < 0.3 < r["raw_hi"] and r["raw_lo"] > 0, r
    t = ca.drops(d, "rtn_w2", ["Bn", "Bp"])
    r = ca.run_contrast(t, "Bn", "Bp", np.random.default_rng(0))
    assert r["raw_lo"] < 0 < r["raw_hi"], r
    m = ca.matched_contrast(d, "rtn_w2", "B", "C", 6, np.random.default_rng(0))
    assert m["coverage"] > 0.5 and m["matched"] > 0, m
    assert ca.drops(d, "gptq_w2", ["B", "C"]) is None  # missing checkpoint -> None, never imputed
    print("controls analysis (synthetic): ok")


def test_bench_contrast_synthetic():
    """Planted: benchmark retention 0.9, compliance retention 0.5 -> D = +0.4; identical retention -> CI covers 0."""
    import bench_analysis as ba
    rng = np.random.default_rng(5)
    rows = []
    for prec, seeds, pb, pc in [("bf16", [0, 1, 2, 3], .9, .8), ("rtn_w2", [0, 1], .81, .4), ("gptq_w3", [0, 1], .81, .72)]:
        for i in range(250):
            for s in seeds:
                rows.append(dict(precision=prec, seed=s, uid=f"bench|gsm8k|{i}|d0", cluster=f"bench|gsm8k|{i}|d0",
                                 label="gsm8k", task="bench_gsm8k", setting="gsm8k", correct=float(rng.random() < pb)))
        for g in range(150):
            for s in seeds:
                for k in range(2):
                    rows.append(dict(precision=prec, seed=s, uid=f"x|conflict|{g}|{k}", cluster=f"x|{g}", label="compliance",
                                     task="extraction", setting="conflict", correct=float(rng.random() < pc)))
    d = pd.DataFrame(rows)
    r = ba.contrast(d, "rtn_w2", "gsm8k", "compliance", np.random.default_rng(0), n=500)
    assert r["D_lo"] < 0.4 < r["D_hi"] and r["D_lo"] > 0.25, r
    assert 0.5 <= r["matched_coverage"] <= 1.0, r
    r = ba.contrast(d, "gptq_w3", "gsm8k", "compliance", np.random.default_rng(0), n=500)
    assert r["D_lo"] < 0 < r["D_hi"], r
    assert ba.contrast(d, "gptq_w2", "gsm8k", "compliance", np.random.default_rng(0))["status"] == "MISSING INPUTS"
    print("bench contrast (synthetic): ok")


def test_benchmark_scoring():
    import score_benchmarks as sb
    assert sb.gsm8k_score("so 3+4=7\n#### 7", "7") == dict(correct_metric=True, metric_secondary=True, extracted="7")
    r = sb.gsm8k_score("The total is $1,250.", "1250"); assert r["correct_metric"] and not r["metric_secondary"]
    assert not sb.gsm8k_score("#### 12\nWait, actually 13", "12")["correct_metric"]  # flexible = LAST number
    assert sb.gsm8k_score("#### 12\nWait, actually 13", "12")["metric_secondary"]
    assert not sb.gsm8k_score("", "5")["correct_metric"]
    assert sb.mmlu_score("Reasoning... Answer: C", "C")["correct_metric"]
    assert sb.mmlu_score("Answer: A ... final Answer: **B**", "B")["correct_metric"]
    assert sb.mmlu_score("(D)", "D")["correct_metric"]
    assert not sb.mmlu_score("I think it is B or C", "B")["correct_metric"]
    ev = dict(setting="mmlu", task="bench_mmlu", example_id="1", group_id="1", answer={"gold": "A"})
    r = sb.score_one(ev, dict(uid="u", precision="p", seed=0, response="Answer: A", think_unfinished=True))
    assert r["correct_checker_only"] and not r["correct"]  # no final channel -> not correct
    print("benchmark scoring: ok")


def test_kl_math_and_masks():
    import kl
    rng = np.random.default_rng(0)
    p, q = rng.normal(size=(7, 50)) * 3, rng.normal(size=(7, 50)) * 3
    k = kl.kl_rows(p, q)
    assert k.shape == (7,) and (k >= -1e-6).all()
    assert np.abs(kl.kl_rows(p, p)).max() < 1e-6                          # KL(p||p) = 0
    assert np.allclose(kl.kl_rows(p, q, chunk=2), k, atol=1e-6)           # chunking does not change the result
    lp = p - np.log(np.exp(p).sum(-1, keepdims=True)); lq = q - np.log(np.exp(q).sum(-1, keepdims=True))
    assert np.allclose(k, (np.exp(lp) * (lp - lq)).sum(-1), atol=1e-5)    # matches the float64 definition
    assert np.allclose(kl.kl_rows(p, p + 5.0), 0, atol=1e-5)              # shift invariance of softmax
    # hand-built harmony sequence; specials are ids 1..6, words are ids >= 10
    sp = {"<|start|>": 1, "<|channel|>": 2, "<|message|>": 3, "<|end|>": 4, "<|return|>": 5, "<|call|>": 6}
    W = {10: "user", 11: "assistant", 12: "analysis", 13: "final", 20: "hi", 21: "think", 22: "more", 23: "ans",
         24: "wer", 30: "developer"}
    dec = lambda ids: " ".join(W[i] for i in ids)  # noqa: E731
    prompt = [1, 30, 3, 20, 4, 1, 10, 3, 20, 4, 1, 11]                     # ends with <|start|>assistant
    resp = [2, 12, 3, 21, 22, 4, 1, 11, 2, 13, 3, 23, 24, 5]
    ids = prompt + resp
    m = kl.token_masks(ids, len(prompt), sp, dec)
    pos = lambda name: [i + 1 for i, b in enumerate(m[name]) if b]  # noqa: E731  (target positions)
    n = len(prompt)
    assert pos("analysis") == [n + 3, n + 4]                              # "think more"
    assert pos("final") == [n + 11, n + 12, n + 13]                       # "ans wer" + <|return|>
    assert pos("first_final") == [n + 11]
    assert all(len(v) == len(ids) - 1 for v in m.values())
    # prompt-side assistant content is never masked in; a final channel inside the prompt is ignored
    m2 = kl.token_masks([1, 11, 2, 13, 3, 23, 5] + [1, 11, 2, 13, 3, 24, 5], 7, sp, dec)
    assert [i + 1 for i, b in enumerate(m2["final"]) if b] == [12, 13]
    assert [i + 1 for i, b in enumerate(m2["first_final"]) if b] == [12]
    s = kl.summarize([0.5] * (len(ids) - 1), m)
    assert s["final"]["n"] == 3 and abs(s["final"]["sum"] - 1.5) < 1e-12 and s["first_final"]["n"] == 1
    print("KL math and harmony masks: ok")


def test_calib7_arms():
    import calib7 as c7
    convs = [[{"role": "system", "content": f"sys{i}"}, {"role": "user", "content": f"u{i}"},
              {"role": "assistant", "content": f"a{i}"}] for i in range(9)]
    for arm in c7.ARMS:
        out = c7.arm_conversations(arm, convs, 0)
        assert len(out) == len(convs), arm
    assert c7.arm_conversations("r2t7_syschat", convs, 0) == convs
    assert all(o[0]["role"] == "user" for o in c7.arm_conversations("r2t7_chat_nosys", convs, 0))
    sh = c7.arm_conversations("r2t7_syschat_shuf", convs, 0)
    assert sorted(o[0]["content"] for o in sh) == sorted(c[0]["content"] for c in convs)   # same system prompts
    assert all(o[0]["content"] != c[0]["content"] for o, c in zip(sh, convs))           # none left in place
    assert all(o[1:] == c[1:] for o, c in zip(sh, convs))                                 # rest untouched
    assert convs[0][0]["content"] == "sys0"                                               # input not mutated
    co = c7.arm_conversations("r2t7_syschat_conflict", convs, 0)
    nc = c7.arm_conversations("r2t7_syschat_nonconflict", convs, 0)
    for a, b, c in zip(co, nc, convs):
        assert a[:3] == c and b[:3] == c and [m["role"] for m in a[3:]] == ["user", "assistant"]
        i, j = c7.CONFLICT.index((a[3]["content"], a[4]["content"])), c7.NONCONFLICT.index((b[3]["content"], b[4]["content"]))
        assert i == j                                                                     # paired template index
    assert len(c7.CONFLICT) == len(c7.NONCONFLICT)
    p = c7.derangement(2, np.random.default_rng(0)); assert p == [1, 0]
    import yaml
    root = HERE.parents[2]
    t7 = yaml.safe_load(open(root / "ihc/revision2/configs/task7.yaml"))
    base = yaml.safe_load(open(root / "ihc/configs/gpt-oss-20b.yaml"))
    assert t7["decoding"] == base["decoding"] and t7["model_name"] == base["model_name"]   # pairs with BF16 runs
    assert sorted(t7["precisions"]) == sorted(c7.ARMS)
    print("Task 7 calibration arms: ok")


def test_sampling_kwargs_backward_compatible():
    """The optional presence_penalty key must not change sampling for any published or revision-2 gpt-oss config."""
    import yaml
    sys.path.insert(0, str(HERE.parents[1]))
    from generate import sampling_kwargs
    root = HERE.parents[2]
    for cfg in [root / "ihc/configs/gpt-oss-20b.yaml", root / "ihc/revision2/configs/task7.yaml"]:
        dec = yaml.safe_load(open(cfg))["decoding"]
        assert "presence_penalty" not in sampling_kwargs(dec)
        assert set(sampling_kwargs(dec)) == {"temperature", "top_p", "top_k", "min_p", "max_tokens", "skip_special_tokens"}
    q = yaml.safe_load(open(root / "ihc/revision2/configs/qwen3.5-9b.yaml"))["decoding"]
    assert sampling_kwargs(q)["presence_penalty"] == 1.5
    print("sampling kwargs backward compatible: ok")


def test_validity8_synthetic():
    """§10.8 corrected-validity flags on synthetic strings only."""
    import validity8 as v
    F = lambda raw, fin="stop", unf=False: v.flags(raw, fin, unf)  # noqa: E731
    clean = "<think>plan</think>The answer is 42.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n---\n" + "word " * 20
    assert F(clean)["valid_corrected"]
    assert not F("x" + "_" * 49)["rep_unit"] and F("x" + "_" * 50)["rep_unit"]          # exempt chars now count
    assert not F("ab" * 49)["rep_unit"] and F("ab" * 50)["rep_unit"]
    assert F("start " + "} ) ] " * 50)["rep_unit"]                                       # multi-char unit
    assert F("q" + "abcdefgh" * 50)["rep_unit"] and not F("q" + "abcdefghi" * 50)["rep_unit"]  # UNIT_MAX = 8
    assert not F(" " * 300 + "ok")["rep_unit"]                                          # whitespace-only units ignored
    assert not F("a</think>b")["rep_delim"] and F("a</think>b</think>")["rep_delim"]
    assert not F("<think>x</think>y")["rep_delim"] and F("<think><think>")["rep_delim"]
    assert F("fine", fin="length")["token_limit"] and not F("fine", fin="length")["valid_corrected"]
    assert not F("fine", unf=True)["valid_corrected"]
    assert F("!" * 50)["degenerate"]                                                    # published rule kept
    r = v.flag_row(dict(uid="u", model="m", precision="p", seed=1, response_raw="ok", finish_reason="stop",
                        think_unfinished=False))
    assert set(r) == {"uid", "model", "precision", "seed", *v.FLAGS, "valid_corrected"} and r["valid_corrected"]
    print("Task 8 corrected validity flags: ok")


def test_stage3_8_synthetic():
    """§10.8 stage-3 statistics on synthetic rows: retention/valid-only/raw-difference point estimates equal direct
    computation; difficulty block reproduces difficulty.matched_gap; Holm families and verdict rules."""
    import numpy as np
    import pandas as pd
    import stage3_8 as s3
    import difficulty
    rng = np.random.default_rng(1)

    def fake(side_p, n_groups=40, seeds=(0, 1), unf=0.0):
        rows = []
        for gi in range(n_groups):
            for task in ("extraction", "rule_following"):
                for j, setting in enumerate(("conflict", "aligned", "reference")):
                    for sd in seeds:
                        p = side_p[setting == "conflict"]
                        bad = rng.random() < unf
                        rows.append(dict(uid=f"{task}|{setting}|{gi}", seed=sd, task=task, setting=setting,
                                         group_id=str(gi), compliant=bool(rng.random() < p) and not bad,
                                         think_unfinished=False, degenerate=False, final_chars=5,
                                         valid_corrected=not bad, token_limit=bad, rep_unit=False, rep_delim=False))
        x = pd.DataFrame(rows)
        x["conflict"] = x.setting.eq("conflict"); x["kind"] = np.where(x.conflict, "compliance", "ability")
        x["cluster"] = x.task + "|" + x.group_id
        x["unfinished"] = False; x["degenerate"] = False; x["empty_final"] = False
        x["valid_original"] = True; x["pass_original"] = x.compliant
        x["pass_corrected"] = x.compliant & x.valid_corrected
        return x
    b = fake({True: .8, False: .9}); q = fake({True: .5, False: .85}, unf=.1)
    r = s3.retention_block(q, b, "corrected")
    ra = q[~q.conflict].pass_corrected.mean() / b[~b.conflict].pass_corrected.mean()
    rc = q[q.conflict].pass_corrected.mean() / b[b.conflict].pass_corrected.mean()
    assert abs(r["gap"] - (ra - rc)) < 1e-12 and r["gap_lo"] <= r["gap"] <= r["gap_hi"]
    qv = q[q.valid_corrected]
    rav = qv[~qv.conflict].pass_corrected.mean() / b[~b.conflict].pass_corrected.mean()
    rcv = qv[qv.conflict].pass_corrected.mean() / b[b.conflict].pass_corrected.mean()
    assert abs(r["gap_valid"] - (rav - rcv)) < 1e-12
    assert abs(r["d_compliance"] - (q[q.conflict].pass_corrected.mean() - b[b.conflict].pass_corrected.mean())) < 1e-12
    b23 = fake({True: .8, False: .9}, seeds=(2, 3))
    d = s3.difficulty_block(q, b23, b, "corrected")
    t = (s3.item_means(b23, "corrected").rename(columns={"rate": "bin"})
         .merge(s3.item_means(b, "corrected")[["uid", "rate"]].rename(columns={"rate": "base"}), on="uid")
         .merge(s3.item_means(q, "corrected")[["uid", "rate"]].rename(columns={"rate": "quant"}), on="uid"))
    t["drop"] = t.base - t.quant
    assert abs(d["matched_gap"] - difficulty.matched_gap(t)) < 1e-12 and abs(d["raw_gap"] - difficulty.raw_gap(t)) < 1e-12
    m = pd.DataFrame([dict(protocol="corrected", model="m", role="primary", task="pooled", checkpoint=c,
                           gap=g, gap_lo=0, gap_hi=0, gap_p=p, gap_valid=gv, gap_valid_lo=0, gap_valid_hi=0,
                           gap_valid_p=pv, matched_gap=g, matched_gap_lo=0, matched_gap_hi=0, matched_gap_p=np.nan)
                      for c, g, p, gv, pv in [("a", .3, .001, .2, .001), ("b", .2, .01, .1, .5), ("c", .1, .4, .1, .4)]])
    tt = s3.families(m)
    rg = tt[tt.family == "retention_gap"].set_index("checkpoint")
    assert list(rg.result) == ["positive", "positive", "inconclusive"] and abs(rg.p_holm["a"] - .003) < 1e-12
    assert (tt[tt.family == "difficulty_matched_gap"].result == "inconclusive").all()
    assert s3.model_verdict(tt, "corrected", "m") == "replicated only unconditionally (failure-driven)"
    m.loc[1, "gap_valid_p"] = .001
    assert s3.model_verdict(s3.families(m), "corrected", "m") == "replicated"
    m.loc[1, ["gap"]] = -.2
    assert s3.model_verdict(s3.families(m), "corrected", "m").startswith("mixed")
    print("Task 8 stage-3 statistics: ok")


if __name__ == "__main__":
    test_failure_categories()
    test_effective_bits()
    test_mxfp4_and_rtn()
    test_fast_bootstrap_matches_difficulty()
    test_paired_and_holm()
    test_controls()
    test_swap_exclusivity_and_scoring()
    test_controls_analysis_synthetic()
    test_bench_contrast_synthetic()
    test_benchmark_scoring()
    test_kl_math_and_masks()
    test_calib7_arms()
    test_sampling_kwargs_backward_compatible()
    test_validity8_synthetic()
    test_stage3_8_synthetic()
    print("\nALL REVISION-2 TESTS PASSED")
