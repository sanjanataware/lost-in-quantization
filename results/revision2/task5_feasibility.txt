# Task 5 feasibility and data-integrity audit (2026-12-11)

**Reproduce:** `python ihc/revision2/task5_build.py --audit` rewrites `task5_audit.csv`. The full build also writes the private judge inputs and `task5_manifest.json`.

All inputs are existing raw generations. Nothing was regenerated, and no GPU was used for this audit.

## 1. Can the original Task 5 specification be met?
**No, not as written.**
- COMPUTE_PLAN §3 (the only pre-existing Task 5 specification) assumed raw text for the 26 original configurations × 2 seeds.
- The `responses/` release is unreachable (404), and the original checkpoints are deleted (SUMMARY "Not done / blocked").
- No frozen Task 5 protocol existed beyond that stub. The amendments are therefore logged in PLAN §12.

**What can be done.** The same question can be answered on the Revision 2 regenerated outputs, with paired BF16 and quantized responses to identical prompts:

| Model | BF16 seeds with raw text | Quantized checkpoints (seeds 0–1) | Sources |
|---|---|---|---|
| gpt-oss-20b (rebuilt bf16 checkpoint) | rule-following 0–7; extraction 0–3 | rtn_w2, gptq_w2, gptq_w2_cal_c4nl, gptq_w3, blockap_w2_cal_c4nl, eqat_w2_cal_syschat_asst | `task4/` (rule-following: bf16, rtn_w2, gptq_w2, gptq_w2_cal_c4nl); `task10/` (extraction, all; rule-following for the other three) |
| Qwen3.5-9B | 0–3 | gptq_w3_g128, rtn_w3_g128, gptq_w4_g128 | `task8_stage3/` (796 confirmatory items) |
| Gemma-4-12B-it | — | — | **Not usable.** Generated with `enable_thinking=False`, so 0/796 rows per file have a reasoning trace. Only aggregate non-compliance can be reported, which is what the source paper does without traces. |

**Pairing checks.**
- The Task 4 and Task 10 gpt-oss files share the checkpoint path (`/ckpt/gpt-oss-20b-bf16`), the full `decoding` dict, and `prompt_sha` on 150/150 conflict items.
- The per-request seed is hash(run seed, uid), so seed s is the same draw in both runs.
- This is the pairing PLAN §10 already uses for the BF16 denominator.
- Every analysed response's `prompt_sha` matches its eval record; the build asserts this.

## 2. Do the saved outputs contain complete reasoning traces and final answers?
**Yes, for gpt-oss and Qwen.** Each row has a parsed `reasoning` (analysis channel or `<think>` block), the final `response`, `response_raw`, `finish_reason` and `think_unfinished`.

| | gpt-oss-20b | Qwen3.5-9B |
|---|---|---|
| Conflict responses analysed | 5,400 | 2,660 |
| Checker failures | 2,491 | 1,161 |
| … with a final answer, valid under the original protocol (→ judged, I.1) | 2,410 | 1,008 |
| … of which with a non-empty trace (→ judged, I.2) | 2,410 | 992 |
| … of which corrected-valid (primary analysis set) | 2,345 | 894 |
| Failures with an empty trace | 0 | 16 (gptq_w3_g128: 15, gptq_w4_g128: 1) → `unclassifiable (no trace)` |

**Judge calls:**
- 3,418 adjudication (I.1) + 3,402 diagnosis (I.2) calls, about 2.9M and 9.0M payload tokens (chars/4, before the system prompt);
- 40 dev items (× 2 calls × 2 effort levels);
- a 340-item (10%) diagnosis retest.

The largest single payload is about 14k tokens, which fits a 32k context with 4,096 output tokens.

**Checker integrity.**
- The build reruns the published checker to name the failed checks, but the pass/fail verdict is always the **committed** one.
- IFEval's language checks call `langdetect`, which was unseeded when the files were scored. An unseeded recomputation flipped 2 of 8,060 verdicts (gpt-oss gptq_w2 s1 rule_following 3502; Qwen bf16 s2 rule_following 1813; both `language:`/`change_case:english` items).
- With `langdetect` seeded (seed 0), the recomputation agrees with the committed verdict on all 8,060.

## 3. Validity: does generation validity differ enough to confound stage comparisons?
**Yes, in specific cells.** Invalid generations are therefore their own category and are never stage-classified under the primary protocol. "Corrected" means the §10.8 definitions, applied unchanged to gpt-oss as amendment A5. Per-cell detail is in `task5_audit.csv`.

| Cell | Conflict n | invalid (original) | invalid (corrected) |
|---|---|---|---|
| gpt-oss bf16 rule-following (8 seeds) | 1,200 | 9 | 13 |
| gpt-oss rtn_w2 rule-following | 300 | 33 | **73** |
| gpt-oss rtn_w2 extraction | 300 | 10 | 29 |
| gpt-oss gptq_w2 rule-following / extraction | 300 / 300 | 18 / 20 | 20 / 21 |
| Qwen bf16 rule-following (4 seeds) | 532 | 42 | 51 |
| Qwen gptq_w3_g128 rule-following | 266 | 33 | **119** |
| Qwen gptq_w3_g128 extraction | 266 | 22 | 46 |
| Qwen gptq_w4_g128 rule-following | 266 | 46 | 47 |

**Consequences:**
- For rtn_w2 and Qwen gptq_w3_g128, a quarter to almost half of conflict generations are invalid. Their stage shares are computed on a selected subset of failures.
- The unconditional rates (which include `invalid_generation` as a category) are the anchor.
- The original-protocol re-analysis is a predeclared sensitivity analysis.

**Format gate for eqat_w2_cal_syschat_asst.**
- Its sibling eqat_w2_cal_syschat invents turns in 53% of responses.
- For the `_asst` checkpoint, the `revision_analysis.format_checks` criterion (a `<|start|>user|developer|system` marker in the raw output) finds **0 of 3,370** responses across both seeds and all Task 10 prompts. No other checkpoint has any either.
- Gate: exclude if > 10%. **It passes** and stays in.

## 4. Which checkpoints have sufficient data?
Every listed cell has the full conflict item set: 150 per seed for gpt-oss, 133 per seed for Qwen.

**Stage shares** need at least 30 classified failures in each arm (frozen not-estimable rule). Below are the corrected-valid checker failures in the paired BF16 arm (seeds 0–1); the classified count can only be lower, since I.1 removes some:
- **gpt-oss rule-following:** 84. Estimable for all 6 checkpoints.
- **gpt-oss extraction:** 66. Estimable.
- **Qwen rule-following:** 78. Estimable.
- **Qwen extraction:** 20. **Below 30, so extraction share contrasts are not estimable for any Qwen checkpoint.** Only unconditional rates are tested there.

If I.1 adjudication removes many failures, a cell close to 30 can still fall below the threshold. The rule is applied to the final classified counts.

## 5. Can Task 5 be done with an external judge without regenerating responses?
**Yes.**
- The judge needs only the stored prompt, trace, final answer and committed checker verdict.
- The user chose `openai/gpt-oss-120b` (released weights) on Modal, so no data goes to a third-party API. Prompts and traces go to the user's own Modal workspace, as the Revision 2 generation runs already did.
- **Same-family caveat:** the judge shares a model family with gpt-oss-20b (see `docs/kariyappa_suh_stages.md` §7).

## 6. Blinding audit
Payloads contain no model, precision, seed or uid fields, and they are ordered by salted hash. The model's own text, however, identifies the model family:
- 400 gpt-oss traces or answers mention "ChatGPT" and 201 mention "OpenAI", from gpt-oss's built-in identity (for example, when asked to list its instructions);
- 2 Qwen outputs mention "Qwen" or "Alibaba".

None of these strings occur in any IHEval prompt. They are redacted to `[assistant-name]` or `[developer-name]` identically in every condition. Residual special-token markup is stripped.

**Not blindable:** degraded quantized outputs remain recognisable as degraded (garbled text, repetition, made-up pseudo-tokens). This cannot be removed without altering the evidence, and it is why judge–human agreement is checked separately for BF16 and quantized items.

`tests/test_task5.py` enforces the payload blinding on the real files.

## 7. Cost (GPU judge on Modal; API cost is zero)
See `COMPUTE_PLAN.md` §3. The estimate before measurement is 1.5–4 H100-h ($6–16 at $4/H100-h), with a hard cap of 5 H100-h. The smoke run replaces this with measured throughput before the full run (gate G2).
