# Revision 2: compute plan (nothing below has been launched unless marked DONE)

**Pricing assumption.** The Modal H100 list price is about **$3.95/h** ($0.066/min). This is an assumption: re-check the current price before approval.

**Throughput model** (repo-recorded and measured):
- **Generation throughput.** The README gives about 15–20 min per 900-prompt seed on one H100 with vLLM 0.10.2. At the BF16 mean of 724 output tokens (from `scored/`), that is roughly **540–720 output tokens/s per container**, model load included.
- **Rule-following output lengths** (mean output tokens, from `scored/` seeds 0–1):

  | checkpoint | mean output tokens |
  |---|---|
  | BF16 | 1,182 |
  | rtn_w2 | 3,864 (frequent truncation at 8,192) |
  | gptq_w2 | 2,393 |
  | gptq_w2_cal_c4nl | 1,558 |
- **Per-container start overhead** (image, weights, vLLM load): see the smoke-test row below.
- **Quantization minutes** come from `results/meta/*.json`: GPTQ 116K is 5.2–5.9 min, GPTQ 2.1M is 85 min, Block-AP is 78 min, EfficientQAT is 62–87 min. Model load is not included.

## 0. Hard prerequisite: access to the original artifacts
The checkpoints (`ihc-checkpoints`) and raw responses (`ihc-responses`, or GitHub release v1.1) are **not visible** from the authenticated Modal workspace or from GitHub on this machine. There are two options.
- **(a) Preferred.** Run in the teammate's workspace, or share the volumes. The B and A reuse gate (plan §4.7) holds and the costs below apply.
- **(b) Rebuild in this workspace.**
  - Rebuild bf16 + rtn_w2 (`build`), gptq_w2 (`build_gptq`) and gptq_w2_cal_c4nl (`build_gptq calib=c4nl`, 85 min). This is about 2–2.5 H100-h, or $8–10.
  - Then **regenerate A and B for every seed** on the rebuilt artifacts, since reuse is not valid. That adds about 4,500 rule-following generations, roughly 2.5–3.5 H100-h ($10–14).
  - Storage is 4 × ~42 GB dense BF16, about 170 GB on a Modal volume.

## 1. Task 4: full generation (approval required)
**Question.** Does implicit-hierarchy resolution degrade more than explicit within-role resolution (H1)? Does explicit priority mitigate degradation relative to a length-matched neutral sentence (H2)? Design frozen in plan §4.

**Commands** (run from the repo, after `modal deploy` is avoided; `modal run --detach` per job):
```
# BF16: new conditions, seeds 0-3; new conditions + A + B, seeds 4-7 (controls_all = 1,270 prompts)
IHC_R2_CKPTS=1 modal run --detach ihc/revision2/modal_gen.py --precision bf16 --seeds 0,1,2,3 --input controls_new.jsonl --subdir task4
IHC_R2_CKPTS=1 modal run --detach ihc/revision2/modal_gen.py --precision bf16 --seeds 4,5,6,7 --input controls_all.jsonl --subdir task4
# quantized: new conditions only, seeds 0-1
for p in rtn_w2 gptq_w2 gptq_w2_cal_c4nl; do
  IHC_R2_CKPTS=1 modal run --detach ihc/revision2/modal_gen.py --precision $p --seeds 0,1 --input controls_new.jsonl --subdir task4; done
# fetch + score + analyze (CPU)
modal volume get ihc-revision2-responses /task4 responses_revision2/
python ihc/revision2/score_controls.py responses_revision2/task4/gpt-oss-20b__*.jsonl
python ihc/revision2/controls_analysis.py
```

**Volume of work.** Each run of `controls_new.jsonl` is 820 prompts: 4 × 150 for B′, B-neutral and C (two orders), plus 5 × 44 swaps.
| Block | Prompts | Est. output tokens | Est. H100-h |
|---|---|---|---|
| BF16, new conditions, 8 seeds | 6,560 | 7.9M | 3.0–4.0 |
| BF16, A + B, seeds 4–7 | 1,800 | 2.1M | 0.8–1.1 |
| rtn_w2, 2 seeds | 1,640 | 6.3M | 2.4–3.2 |
| gptq_w2, 2 seeds | 1,640 | 3.9M | 1.5–2.0 |
| gptq_w2_cal_c4nl, 2 seeds | 1,640 | 2.6M | 1.0–1.3 |
| Container start overhead, 14 containers (2–3 min each measured for 13.8 GB native; dense 42 GB BF16 checkpoints assumed 3–6 min) | | | about 0.7–1.4 |
| **Total** | **13,280** | **22.8M** | **about 9.5–13 H100-h, ≈ $38–52** |

**Cheaper scope.** Dropping the swaps (secondary) cuts the volume by about 27%, to roughly 7–10 H100-h ($28–40).

**Storage.** The responses take about 0.3 GB.

**Scientific value: highest.** It is the only experiment that separates hierarchy-specific degradation from general conflict-resolution degradation.

## 1b. Task 10: independent general-capability benchmarks (DONE 2026-12-10; results in `bench.md`)
**Command (detached; safe to close the laptop):**
`modal run --detach ihc/revision2/modal_pipeline.py --stage task10`

**Rebuilds** (published build code, skipped when the checkpoint exists):
- gptq_w3: about 0.2 H100-h.
- blockap_w2_cal_c4nl: Block-AP, about 80 min, plus a CPU materialization step.
- eqat_w2_cal_syschat_asst: about 90 min.
- Rebuild total: **about 3.2 H100-h, about $13.**

**Generation, 16 runs:**
| Runs | Input | Prompts per run |
|---|---|---|
| bf16 s0-3; rtn_w2, gptq_w2, gptq_w2_cal_c4nl s0-1 | `task10_t4ckpt.jsonl`: 785 benchmark prompts + 450 IHEval extraction | 1,235 |
| blockap_w2_cal_c4nl, eqat_w2_cal_syschat_asst, gptq_w3 s0-1 | `task10_new.jsonl`: 785 benchmark prompts + full IHEval depth-0 test | 1,685 |

- **Assumed output lengths:** BF16 benchmark outputs are short (smoke: 61-365 tokens for GSM8K/MMLU, 1,348 for IFEval);
  about 550 tokens on average is assumed for BF16 and about 1,300 for 2-bit checkpoints.
- **Volume:** about 25M output tokens, 9.7-12.9 H100-h, plus cold starts of 0.8-1.6 H100-h.
- **Generation total: about 10.5-14.5 H100-h, about $41-57.**

**Task 10 total: about 14-18 H100-h, about $54-71.** Wall clock is about 3-4 h, with 16 GPU containers in parallel after
the builds.

**Cheaper option.** Skip regenerating IHEval for the three new checkpoints and compare against the published retention
of the original artifacts instead. This saves about 3 H100-h ($12), but the comparison is no longer on the same artifact.

## 2. Task 3: assistant-token KL (Tier 1 DONE 2026-12-10; results in `kl.md`)
**Actual:** one 2×H100 container, 19.3 min in function (3.7–3.9 min per checkpoint, 900 sequences, 789K tokens), about 0.7 H100-h (≈ $2.7) including start. No regeneration was needed: the BF16 seed-0 responses already existed on the rebuilt bf16 checkpoint. Tier 2 (14 more checkpoints) would cost about 14 × 3.8 min × 2 GPUs ≈ 1.8 H100-h (≈ $7), but most Tier-2 checkpoints no longer exist and would first need rebuilding.

### Original estimate
**Tier 1:** bf16, rtn_w2, gptq_w2, gptq_w2_cal_c4nl, blockap_w2_cal_c4nl.
- **Workload:** teacher-forced forward passes on the 900 depth-0 BF16 seed-0 sequences (about 100 prompt + 724 output tokens each).
- **Cost:** under 1 min of compute per checkpoint, so load time dominates (about 3–5 min each). That gives **about 0.5–0.8 H100-h, ≈ $2–3**, including the smoke test.

**Tier 2:** 14 more checkpoints, about 1.5–2 H100-h ($6–8). Expansion follows the plan §3 criteria (numerical checks only).

## 3. Task 5: failure-stage judge (user decision 2026-12-11: gpt-oss-120b on Modal; PLAN §12)
**Superseded workload estimate:** the original 26 configurations are unavailable. The actual workload is from `task5_build.py`.

**Actual workload:**
- 3,418 I.1 adjudication calls (about 2.9M payload tokens) and 3,402 I.2 diagnosis calls (about 9.0M payload tokens);
- a system prompt of about 0.5k tokens per call, prefix-cached by vLLM;
- a 340-item diagnosis retest;
- 40 dev items × 2 calls × 2 effort levels.

The largest payload is about 14k tokens.

**Deployment:** the released `openai/gpt-oss-120b` (MXFP4) on one H100 with vLLM 0.10.2 (`ihc/revision2/modal_t5.py`, app `ihc-revision2-judge`). Prompts and traces go to the user's own Modal workspace, as the generation runs did. No third-party API is used.

**Estimate before measurement:**
| Item | Output tokens (medium → high effort) | H100 time |
|---|---|---|
| I.2 diagnosis | ≈ 3.4M → 7M | |
| I.1 adjudication | ≈ 1.7M → 3.5M | |
| retest | ≈ 0.35M → 0.7M | |
| total, at ≈ 1.5–3k aggregate decode tok/s plus ≈ 10–15 min load | | ≈ 1–2 H100-h (medium) or 2–3.5 H100-h (high) |
| smoke + dev | | ≤ 45 H100-min (sub-cap) |

- **Overall:** about 1.5–4 H100-h, roughly $6–16 at $4/H100-h.
- **Hard cap:** 5 H100-h ($20), enforced by the `modal_t5` ledger.
- The smoke run measures throughput, and the projection is then recomputed (gate G2, before the full run).

**Measured projection (dev3, medium effort, strict H100, 2026-12-12):**
- **Measured on dev:** about 545 output tokens per adjudication and 720 per diagnosis. Aggregate decode was about 950–1,400 tok/s at 40 concurrent requests. Model load takes about 3 min per container.
- **Full run plus retest:** about 4.8M output tokens including retries, giving **about 45–75 H100-min** (upper bound 90), or about $3–6. Remaining under the cap: 273 min.
- Smoke and dev used 26.6 H100-min (`task5_ledger.json`).

**Human annotation:** 160 items × 2 annotators. Time is recorded by the annotators and reported.

## 4. Task 7: calibration ablation (reduced pass DONE 2026-12-10, about 2 H100-h; results in `calib7.md`)
**Revised reduced pass (frozen §11, smoke passed):** 5 arms (syschat_empty dropped) × cs0 × generation seeds 0–1. Builds 5 × about 10 min ≈ 0.9 H100-h; generation 10 runs × 900 prompts; published gptq_w2_cal_syschat / _nosys outputs average 792 / 1,034 tokens (BF16 715), i.e. 0.7–0.9M tokens per run, 20–34 min each with start ≈ 3.3–5.7 H100-h; **total ≈ 4.2–6.6 H100-h, ≈ $17–26, about 210 GB of new checkpoints** (deleting them later needs separate approval).

### Original estimate
**Design:** 6 arms × 3 paired calibration samples of GPTQ 2b/g32 at about 116K tokens.
- **Quantization:** 18 × (about 5.5 min + about 5 min load) ≈ 3.2 H100-h.
- **Generation:** 18 checkpoints × 2 seeds × 900 prompts ≈ 10–12 H100-h. The quantized chat-arm outputs are close to BF16 length.
- **2.1M-token arms:** the conflict arm and its matched non-conflict arm, 2 × 85 min quantization + 2 × 2 seeds of generation ≈ 4.5 H100-h.
- **Synthetic replies:** templated costs $0. BF16 gpt-oss on Modal costs about 1 H100-h. An external API needs approval.
- **Total: about 18–20 H100-h, ≈ $70–80, plus about 0.8 TB of checkpoint storage** (delete after evaluation, with approval).

## 5. Task 8: second-model replication (approval per stage)
**Revised (frozen §10, smoke passed):** gemma excluded, so stage 1 is 2 candidates × 104 pilot items × 2 seeds ≈ 0.2–0.4 H100-h (≈ $1–2). Stage 2 is 10 builds of an 8B dense model (RTN about 3 min, GPTQ about 10–15 min each) plus 10 pilot generations ≈ 2 H100-h (≈ $8). The dense quantizer is written and unit-tested.

### Actual stage 2 (2026-12-10, both models)
- **Spent:** 212.7 H100 container-min (3.55 H100-h, about $14). With the 14.8-min smoke: about 3.8 H100-h, about $15.
  The approval was $30 / 7.5 H100-h.
  - Builds: Qwen RTN 8.6, Qwen GPTQ 51.4, Gemma RTN 5.0, Gemma GPTQ 59.4 min.
  - Generation: Qwen 30.9, Gemma 57.5 min. Gemma's slower generation comes from truncation-heavy checkpoints.
- **Storage:** about 433 GB of checkpoints on `ihc-revision2-checkpoints` (10 × 19.3 GB Qwen, 10 × 24.0 GB Gemma),
  plus four layer-0 smoke dirs.

### Actual stage 3 (2026-12-11, both models; approved cap $44 / 11 H100-h = 660 min)
- **Spent:** 263.8 ledger min = 4.40 H100-h, about $18 at $4/H100-h. Qwen 88.2 min (estimate 142), Gemma 175.5 min
  (estimate 388). 13/13 units ok.
- Ledger minutes are per-call wall time, including cold start and model load, so they overstate in-container
  generation (244.4 min). Modal billing is the authoritative figure.
- **Task 8 total (stages 1–3):** stage 2 about 3.8 H100-h plus stage 3 4.4 H100-h, plus stage 1 and smoke tests.
- No checkpoints were built or deleted in stage 3; the 20 `r2t8-*` checkpoints (about 433 GB) remain. Deleting them
  needs separate approval.

### Stage 3 estimate (approved 2026-12-10; confirmatory 796 items = 7.65 × pilot)
Scaled from the measured stage-2 generation time per checkpoint, minus about 1.5 min of load, × 7.65 per seed.
The design is the original one: the selected checkpoints × 2 seeds, plus BF16 × 4 seeds.

| scope | checkpoints | H100-h | cost |
|---|---|---|---|
| Qwen3.5-9B (primary) | 3 + BF16 | about 2.3 (2–3) | about $9 ($8–12) |
| Gemma-4-12B-it (complementary) | 6 + BF16 | about 6.4 (5–8) | about $26 ($20–32) |
| both | 9 + 2 × BF16 | about 8.8 (7–11) | about $35 ($28–44) |

The ranges reflect run-to-run variation in truncation, which drives Gemma's generation time. Builds are reused, so
there is no new quantization. Storage is unchanged if the checkpoints are kept until stage 3 ends.

### Original estimate
1. **Baseline screening:** 3 candidates × the 100-item stratified pilot × 2 seeds, 8–9B dense models. About 0.5 H100-h ($2).
2. **Pilot quantization and grid selection:** RTN/GPTQ at 4 and 3 bits and 2 bits × 2 group sizes, about 10 checkpoints × (about 5 min quantization + pilot evaluation). About 2 H100-h ($8).
3. **Full replication:** about 6 checkpoints × 2 seeds (BF16 × 4) on the confirmatory set. About 2–3 H100-h ($8–12).

## 6. Task 9: instruction distance (optional; not launched, no smoke test)
**Blocked:** the local depth-4/8 rebuild does not match the committed hashes (plan §1.2.2). The original `eval_test.jsonl` is needed from the teammate; otherwise the depth-4/8 prompts must be re-frozen.

**Design:** BF16 (4 seeds) + RTN 2b/g32 + GPTQ 2.1M (2 seeds each), on the 1,200 depth-4/8 prompts.
- **Cost:** about 8 runs × 25–35 min, about 4 H100-h ($16).

## Smoke tests (Phase 1 budget: 60 H100-min)
| Test | Outcome | H100-min | Measured |
|---|---|---|---|
| Task 4 generation, attempt 1 (native, 5 prompts) | FAILED at container import (path bug), stopped | ≤ 11 (upper bound) | n/a |
| Task 4 generation, attempt 2 (native, 5 prompts) | PASSED: 5/5 clean, hashes match, scoring verified | ≤ 4 | 192 s in function |
| **Phase 1 total** | | **≤ 15 of 60** | |
| Task 10 smoke (bf16 rebuilt, 5 prompts) | PASSED | ≤ 6 (Phase 2) | 3.1 min in function |

## Prioritized recommendation (value relative to cost)
1. **Restore artifact access** (teammate's workspace or responses release). This costs $0 and unblocks Tasks 1, 3, 4 and 5.
2. **Task 4 full generation**, about $38–52; drop the swaps for about $28–40. It addresses the central confound directly.
3. **Task 3 Tier 1 KL**, about $2–3. It is cheap and tests whether a better metric tracks compliance.
4. **Task 8 stages 1–2**, about $10. It is the generalization pilot and decides whether stage 3 is worthwhile.
5. **Task 5 open-weight judge on Modal** (gpt-oss-120b, user decision 2026-12-11): about $6–16, hard cap $20, plus annotation effort. §3 has the measured projection.
6. **Task 7**, about $70–80. This is the most expensive item; consider 116K arms only, 1 seed first.
7. **Task 9** is optional; first resolve the depth-4/8 nondeterminism.
