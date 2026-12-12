# Revision 2: progress log

**Resume protocol:** read this file and `REVISION2_PLAN.md`, then run `git status` and `git log --oneline revision2`. Never relaunch a job listed under "Modal jobs" without first checking its status.

## Environment
- Branch `revision2`, from main @ 4964bb8. Python 3.11 venv at `.venv` (`uv venv --python 3.11 .venv`, then `uv pip install -r requirements.txt scipy modal==1.6.4`).
- `make data`: done 2026-12-10. The depth-0 eval set matches SHA256SUMS. The depth-4/8, train and val files and the manifest do NOT (nondeterministic langdetect; see plan §1.2.2).
- Modal: profile `sanjana-taware` is authenticated, but **no `ihc-*` volumes exist** in this workspace. The checkpoints and responses are presumably in the teammate's workspace.
- Responses release: unreachable (404, and the local gh token is invalid). `responses/` is absent.

## Compute ledger (Phase 1 smoke budget: 60 H100-min)
| Date | Job | App / call id | H100-min (billed, incl. startup) | Cost | Outcome |
|---|---|---|---|---|---|
| 2026-12-10 01:11-01:22 PST | Task 4 smoke test attempt 1: native, 5 prompts, seed 0 (estimate ~10 H100-min) | ap-msAfq1gG2VRDejG9YMTZnj | <= 11 (upper bound = whole app lifetime; 26 container startups failed at import, before any model load; 155 s image build on CPU) | <= $0.73 | FAILED: `Path(__file__).parents[2]` IndexError inside the container. Stopped manually. Fixed in modal_gen.py. |
| 2026-12-10 01:23-01:26 PST | Task 4 smoke test attempt 2: native, 5 prompts, seed 0 (estimate ~10 H100-min) | ap-W7rh8wIvrYSGISavbfgTfO | <= 4 (app lifetime; 192 s inside the function incl. HF download + vLLM load + CUDA graphs) | <= $0.26 | PASSED (see below) |
Running total, Phase 1: **<= 15 H100-min of 60** (upper bound from app lifetimes; verify against the Modal billing dashboard).

## Log
- 2026-12-10 `e7a5e4e`: audit done; REVISION2_PLAN.md written. `make test`: ALL TESTS PASSED (24 s).
- 2026-12-10: baseline `make figures` in a detached worktree of main @ 4964bb8: **ALL RESULTS REPRODUCED** (15/15 CSVs, max |diff| 0;
  5 min). Only `results/figs/oss_dose_response.pdf` changes bytes (PDF metadata); `tab_gaps.tex` is unchanged.
- 2026-12-10 `2a7aafa`: Task 1 (`ihc/revision2/failures.py`): the primary point estimates equal `difficulty_matched.csv`.
- 2026-12-10: Task 6 (`ihc/revision2/paired_quantizers.py`) committed.
- 2026-12-10 `4933bb7`: Task 4 construction, Task 2 code, unit tests (`ihc/revision2/tests/test_revision2.py`: ALL PASS).
- 2026-12-10: native gpt-oss-20b weights (public HF, 13.8 GB) downloaded to the scratchpad for the Task 2 RTN zero-point
  measurement (CPU). They are not committed and are not needed by `make revision2`.
- 2026-12-10 `48304f1`: **Task 4 design freeze committed** (REVISION2_PLAN.md §4) before any behavioral output.
- 2026-12-10: data transfer: the 5 smoke prompts (derived from IHEval, CC BY-NC-ND) are sent to the user's own Modal workspace
  (app ihc-revision2-generate, volume ihc-revision2-responses), as the original pipeline already does with the IHEval prompts.

## Awaiting user
- Access to the Modal volumes `ihc-checkpoints` and `ihc-responses` (teammate's workspace), or approval to rebuild the checkpoints here.
- Location of the responses release (`scripts/fetch_responses.sh` REPO/TAG), or a fixed `gh auth login`.
- `docs/kariyappa_suh_stages.md` (Task 5).

## Next steps
1. Task 1 `python ihc/revision2/failures.py`
2. Task 6 `python ihc/revision2/paired_quantizers.py`
3. Task 2 `python ihc/revision2/effective_bits.py`
4. Task 4 construction, then freeze, then smoke test

## Task 4 smoke test outcome (mechanics only; used solely to check for bugs, per the freeze)
- 5/5 rows generated with finish_reason=stop and a harmony final channel; no truncation, think_unfinished, degenerate or
  invented-turn rows. `prompt_sha` matches `controls_all.jsonl` for 5/5.
- Scoring with `score_controls.py` (into the gitignored `results/revision2/private/smoke_scored/`, not the analysis
  directory) ran without error. Manual checks: the single checker failure (c_us) is a genuine constraint violation
  (all-lowercase output against an english_capital system constraint); the swap row's inverted spec
  (letter 'l' < 4 vs the user's >= 6) was evaluated correctly.
- No bugs found, so no code changes. **Not exercised:** the bf16 and quantized dense-BF16 serving path (`/ckpt` volume),
  which is unavailable in this workspace.
- Throughput note: 5 prompts give no usable tokens/s estimate; the full-run cost uses the repo's recorded 15-20 min per
  900-prompt seed. Cold-start overhead with an image already built: about 2-3 min per container.

- 2026-12-10 regression on revision2 @ c594625 (clean worktree): `make figures` -> **ALL RESULTS REPRODUCED**; only `oss_dose_response.pdf` bytes differ (same as baseline).

## 2026-12-10: user decision and approval
- The user reports that the original checkpoints no longer exist, and instructed: "re-run things if needed", and make the
  runs independent of the laptop. This approves the rebuild and the Task 4 full run. The user also added **Task 10**
  (independent general-capability benchmarks); its full evaluation still needs approval after a smoke test, per the
  Task 10 instructions.
- **Task 4 reuse gate (§4.7): FAILED.** The checkpoints are rebuilt, so A and B are regenerated for every seed on the
  rebuilt artifacts (`controls_all.jsonl`, 1,270 prompts per run), and `controls_analysis.py` no longer reads the
  original A/B rows. No other part of the frozen design changes.
- **Pipeline:** `ihc/revision2/modal_pipeline.py` (app `ihc-revision2-pipeline`, launched with `modal run --detach`).
  - It rebuilds bf16, rtn_w2, gptq_w2 and gptq_w2_cal_c4nl with the published build functions into the new volume
    `ihc-revision2-checkpoints`. The CPU self-test passed (torch 2.8.0+cu128, transformers 4.56.2; the published
    bodies commit to the new volume).
  - It then generates bf16 s0-7 and the quantized checkpoints at s0-1 into `ihc-revision2-responses:/task4`.
  - The orchestrator runs on Modal; status is in `/task4/_status.log`.
- **Cost estimate before launch.**
  - Builds: about 2 H100-h (RTN about 10 min each; GPTQ 116K about 12 min; GPTQ c4nl about 90 min).
  - Generation: 17,780 prompts and about 32M output tokens at 540-720 tok/s per container, so 12.3-16.4 H100-h.
  - Cold starts: 0.7-1.4 H100-h.
  - **Total about 15-20 H100-h, about $60-79** at $3.95/h. Wall clock about 3-5 h (14 GPU containers in parallel).

## Phase 2 smoke ledger (budget 60 H100-min)
| Date | Test | App | H100-min (upper bound) | Outcome |
|---|---|---|---|---|
| 2026-12-10 | Task 10 smoke: bf16 (rebuilt), seed 0, 5 prompts (estimate ~6 H100-min) | ap-OEUM0LuZJgNoG7kGtq5JLt | <= 6 (3.1 min in function + container start) | PASSED: 5/5 finished, prompt hashes match; GSM8K/MMLU extraction and IFEval scoring verified by hand |

Running total, Phase 2 smoke: **<= 6 of 60 H100-min**.

## 2026-12-10: Task 4 pipeline progress (app ap-IphcQZnxgJlk6r6AUQFqtg, detached)
- bf16 and rtn_w2 were rebuilt by 17:21Z and gptq_w2 by 17:27Z; gptq_w2_cal_c4nl is still building (about 90 min).
  Generation runs as each checkpoint lands.
- **Rebuild fidelity** (weight relative error vs native, median), compared with the original `results/meta`:
  rtn_w2 0.4217882 = 0.4217882 (identical); gptq_w2 0.594855 vs 0.594982 (within 0.02%, GPU nondeterminism).
- Task 10: item selection frozen (`3672092`), scorer and tests added, smoke passed. The `task10` stage is defined in
  modal_pipeline.py but **not launched** (needs approval).

- 2026-12-10: **user approved the Task 10 full run** (rebuild gptq_w3, blockap_w2_cal_c4nl, eqat_w2_cal_syschat_asst; estimate about 14-18 H100-h, about $54-71). Launched detached as `modal run --detach ihc/revision2/modal_pipeline.py --stage task10`.
- 2026-12-10 18:06Z: **race.** The Task 10 orchestrator started a second gptq_w2_cal_c4nl build because the Task 4
  build of the same checkpoint was still running; existence is checked only for a finished checkpoint. The duplicate
  container (ta-01M9GJ5G92BEB121GJ4CRRQTKR, at layer 2, about 8 H100-min) was stopped before it wrote anything. The
  Task 4 build is the only artifact used by both tasks. If needed, the Task 10 c4nl generation is relaunched with
  `--gen-only gptq_w2_cal_c4nl --stage task10`.

## 2026-12-10 ~20:45Z: launch failure and relaunch
- **Cause.** Both `modal run --detach` launches were cancelled when the local client disconnected: Task 4 at 17:39Z,
  Task 10 at about 18:28Z. Modal keeps only the *last triggered* function of a detached local entrypoint alive, and here
  that was not the orchestrator's children. This was my launch error.
- **Completed and kept:**
  - Task 4: bf16 s0-7 and rtn_w2 s0-1.
  - Task 10: bf16 s0-3, rtn_w2 s0-1 and gptq_w2 s0-1.
  - Checkpoints: bf16, rtn_w2, gptq_w2, gptq_w2_cal_c4nl (rebuilt weight error 0.5204859, identical to the original;
    24 layers, 85 min) and gptq_w3 (0.24475).
- **Cancelled, wasted about 1.5-2 H100-h:** Task 4 gptq_w2 s0-1 (empty files), Task 10 gptq_w3 s0-1 (empty), and the
  Block-AP c4nl and E2E-QP asst builds (about 22 min each).
- **Fix.** The app is now deployed (`modal deploy`) and the orchestrators are spawned on it with
  `ihc/revision2/launch_deployed.py`, which does not depend on any client. The orchestrator skips output files that are
  already complete. Relaunched 20:48Z: function calls fc-01M9GVDWRB9C03XHAQJKT9TZW6 (task4) and
  fc-01M9GVDWW9F4QG7FRMBZ8YH1RQ (task10).
- **Approximate GPU spent so far** (pre-relaunch, from container timings): about 6-7 H100-h. Verify on the Modal billing
  page.
- 20:49Z: the task4 orchestrator crashed (`responses.reload()` in one thread while another thread had an output file
  open). Its spawned c4nl generations survived and kept running. Fixed by doing one reload before the threads, a lock
  around volume access, and logging per-thread errors without aborting. The task10 call was cancelled, and its
  orchestrator and both builds were confirmed terminated before the relaunch.
- 20:54Z, on the redeployed app:
  - task10 orchestrator relaunched (fc-01M9GVS5D65SRA0WZX5FDZDXQK): builds blockap c4nl and eqat asst; generates c4nl
    and gptq_w3.
  - task4 gptq_w2 s0-1 spawned directly (fc-01M9GVS50C8HSZ54F6DDE3Y3DK, fc-01M9GVS555V04JDSRX5MCJK77H).
  - task4 c4nl s0-1 are still running from 20:48Z.

## 2026-12-10 23:29Z: Task 10 finished
- The orchestrator (fc-01M9GVS5D65SRA0WZX5FDZDXQK) logged `FINISHED stage=task10 failed=[]`. All 16 output files are
  complete: 1,235 or 1,685 rows each.
- **Rebuilt checkpoints:**

  | Checkpoint | Build time | Weight error (rel_err median) |
  |---|---|---|
  | blockap_w2_cal_c4nl | about 81 min on H100, plus the CPU save | 0.4049 |
  | eqat_w2_cal_syschat_asst | 139 min | 0.4064 |
  | gptq_w3 | 6.4 min | 0.2448 |

- **Post-relaunch Task 10 generation:** 8 runs, 105 H100-min, 10–18 min each.
- **GPU use since the relaunch,** from the status logs: about 5.5 H100-h for Task 10. The full revision-2 GPU total,
  including the earlier cancelled work, should be read from the Modal billing page; the logs record only per-function
  minutes.
- **After the run:** no containers are active (`modal container list` is empty).
- **Scoring:** `score_benchmarks.py`, with langdetect seeded, wrote `results/revision2/scored_bench/` (uid-level rows only).
- **Analysis:** `bench_analysis.py` implements §8.4. `make revision2` is byte-identical across two runs, and the
  synthetic known-answer test passes.
- **Checks:**
  - Item counts are asserted: 250 / 285 / 250 / 300 / 600.
  - Responses truncated at 8,192 tokens that still have a final channel are scored as written, per the frozen rule.
    Accuracy with every truncated response counted as wrong is reported in `bench_failures.csv` as a sensitivity.
- **Next:** Tasks 3, 5, 7 and 8 await approval.

## Phase 3 (2026-12-10): user approved Task 3 Tier 1, Task 7 reduced pass (templated replies), Task 8 stages 1–2;
Task 5 once the rubric document is supplied. Approval covers CPU work and smoke tests; every full run is a separate ask.
- Task 3 freeze, code, tests and analysis committed in `7e45aa7` before any KL output (§9). No regeneration is needed:
  the BF16 seed-0 responses for all 900 depth-0 prompts already exist on the rebuilt bf16 checkpoint.

## Phase 3 smoke ledger (budget 60 H100-min)
| Date | Test | App | H100-min (upper bound) | Outcome |
|---|---|---|---|---|
| 2026-12-10 | Task 3 smoke attempt 1 (estimate ~24–30 H100-min, 2×H100) | ap-o1bqM1acutg5B1mYSEYOD6 | 0 (failed locally at image definition, no container started) | FAILED: `pip_install` after `add_local_*`; removed (pyyaml ships with transformers) |
| 2026-12-10 | Task 3 smoke: 5 uids, bf16-vs-bf16 + rtn_w2, 2×H100 | ap-UbkaV2aKCjkmJbRCofjYAq | <= 8 (1.06 min in function × 2 GPUs + container start) | PASSED: gate holds (BF16-vs-BF16 KL = 0 on all masks; min per-position KL −6e-9 ≥ −1e-6); retok_diff 0 on 5/5; masks populated. Values not analysed (§9.6) |

| 2026-12-10 | Task 8 smoke: 5 pilot prompts × seed 0 × {qwen3-8b, llama-3.1-8b-instruct}, native BF16 (estimate ~12–18 H100-min) | ap-0Pa5QdwGAxem2iGsQxxVBu | <= 12 (2.2 + 2.1 min in function + 2 container starts) | PASSED: gated Llama access works with the existing `huggingface` secret; Qwen `<think>` parsed (no unfinished); scoring runs with `score_controls.py --eval data/eval_test_d0.jsonl`. Values not analysed (§10.5) |

| 2026-12-10 | Task 7 arm count (CPU only, no GPU) | ap-KxB2RVQLKP5IPGFuFfn4zD | 0 | 180 conversations per arm; syschat 116,338 tokens = published cs0 meta exactly |
| 2026-12-10 | Task 7 smoke: r2t7_syschat_conflict, dry_layers=1, nothing saved (estimate ~6–8 H100-min) | ap-sM2Uvj6xlvrNGZPcHRR4Vs | <= 6 (0.4 min in function incl. calibration + model load and container start) | PASSED: rebound calibration gives 180 items / 125,036 tokens (= CPU count); layer 0 quantized, no empty experts |

Running total, Phase 3 smoke: **<= 26 of 60 H100-min**.

## Phase 3 full runs
| Date | Run | App / call | H100-min | Outcome |
|---|---|---|---|---|
| 2026-12-10 | Task 3 Tier 1 KL (approved): 900 items × bf16, rtn_w2, gptq_w2, gptq_w2_cal_c4nl, blockap_w2_cal_c4nl; 2×H100 | ap-9yC0gozPMhUlZnROZZ7gQF / fc-01M9H7CRNV9JVVMG3CGH7QDSH0 | about 40–45 (19.3 min in function × 2 GPUs + start) | DONE: gate passed; `kl.md` written; `make revision2` deterministic |

- **Task 8 stage 2 code:** `quant_dense.py` (published RTN/GPTQ kernels per nn.Linear) and its tests pass on a Modal CPU
  container (`modal run ihc/revision2/modal_t8.py --test-quant-only`).
- **Note:** `.gitignore` has a blanket `*qwen*` rule from the gpt-oss-only release; an explicit exception was added for
  `ihc/revision2/configs/qwen3-8b.yaml` only.

## Pre-launch fixes after review (2026-12-10)
- Task 3 write-up corrected: inconclusive primary results are not stated as equivalence; the task split, extraction
  answer lengths (median 5–13 tokens in every setting) and the checkpoint ranking are stated as measured.
- Task 7 orchestrator: volume writes serialised with a lock; each build must reproduce the §11.1 calibration
  (items, tokens) before generation, and `r2t7_syschat` must match the published weight error (0.5779, ±0.5%).
  The generation estimate is grounded in published output lengths (≈ $17–26 total).
- Task 8: the Llama-3.1 and Qwen3 templates render deterministically (Llama's date is the literal "26 Jul 2024", no
  `strftime_now`), checked on a Modal CPU container with the existing secret. The screening rule is implemented in
  `screen8.py` before any screening output.

## Phase 3 launches (approved 2026-12-10; .gitignore Qwen-config exception kept by the user)
- Task 7 reduced pass: app `ihc-revision2-t7`, `orchestrate` call fc-01M9H9P2XMAY06E908ZWY509VE; status log
  `ihc-revision2-responses:/task7/_status.log`. Estimate 4.2–6.6 H100-h.
- Task 8 stage-1 screen: app `ihc-revision2-t8`, `screen` call fc-01M9H9P350GDARF266FCCWKYW5; outputs `/task8_screen`.
  Estimate 0.2–0.4 H100-h.
| 2026-12-10 | Task 8 stage-1 screen DONE (fc-01M9H9P350GDARF266FCCWKYW5) | 4.2 + 3.1 min in function (≈ 0.15 H100-h incl. start) | qwen3-8b fails the compliance floor (0.103 < 0.15); llama-3.1-8b-instruct passes (ability 0.657, compliance 0.176, valid 1.000) and is selected by the frozen rule. Seeds verified distinct (0/104 identical Qwen outputs; equal per-seed pass rates are coincidental). `task8_screen.md` |
| 2026-12-10 | Task 7 reduced pass DONE (fc-01M9H9P2XMAY06E908ZWY509VE) | about 120 (5 builds × 5.0–5.8 min + 10 generations × 7.8–9.8 min, plus starts) | all §11.1 calibration gates passed; `r2t7_syschat` weight error = published 0.5778982; 9,000 rows scored to `scored_t7/`; `calib7.md` (deterministic) |

- **Side effect, reported to the user:** `make test` reruns `make data`, which regenerated the gitignored depth-4/8 data
  files non-deterministically. The published `ihc/tests/test_pipeline.py` end-to-end test now fails on the
  depth-4/8 count (160 rows = 80 clean rule-following examples × 2 seeds, vs the expected 81: one example off, consistent with langdetect jitter, not broken checkers), with the original `generate.py` too. `eval_test_d0.jsonl` still matches SHA256SUMS,
  and `make figures` does not read `data/`. The original `eval_test.jsonl` (also needed for Task 9) would restore it.
| 2026-12-10 | Task 8 §10.6 smoke attempt 1: gemma-4-12b-it + qwen3.5-9b, 5 pilot prompts, seed 0 | ap-JPwxXu85o5efxTVRw3qieW | <= 16 (two containers; models loaded, failed at vLLM engine start) | FAILED: FlashInfer sampler JIT build (no CUDA toolchain in the slim image); fixed with VLLM_USE_FLASHINFER_SAMPLER=0 (PyTorch-native sampler, as on the gpt-oss image) |
| 2026-12-10 | Task 8 §10.6 smoke attempt 2 (same inputs) | modal_t8 --smoke-new | <= 12 (3.5 + 3.0 min in function + starts) | PASSED: vLLM 0.34.0 / transformers 5.22.2 / torch 2.14.0; Gemma answers have no channel tags (thinking off); Qwen3.5 reasoning splits at </think> on 5/5; no unfinished; scoring runs. Qwen3.5 traces are long (up to 7,665 tokens). Values not analysed |

Running total, Phase 3 smoke: **<= 54 of 60 H100-min** (upper bounds).
| 2026-12-10 | Task 8 §10.6 screen DONE (fc-01M9HCA9CAVB2GVJX1MT4YG5NN) | about 25–30 (6.3 + 6.0 min in function + starts) | gemma-4-12b-it PASSES (ability 0.914, compliance 0.691, valid 1.000); qwen3.5-9b PASSES (0.979, 0.779, 0.981) and is selected by the frozen rank min(ability, compliance). Seeds distinct; no tags in answers. Stage 2 not launched: costs reported to the user first |

### Stage-2 preconditions (2026-12-10)
- **Data restoration, attempted:**
  - No original `eval_test.jsonl` exists anywhere reachable: this machine (full home-directory search), git history
    (never committed), and every Modal volume in the workspace. The only copy is the regenerated one.
  - A langdetect-seeded rebuild (`DetectorFactory.seed = 0` set before running `build_eval_set.py` unmodified, in the
    scratchpad) is deterministic: two runs are byte-identical. It still matches `SHA256SUMS` only for
    `eval_test_d0.jsonl` and `nemotron_pool.jsonl`, so the original depth-4/8 files cannot be regenerated.
  - The teammate's copy is needed.
- **Published reproduction:** `make figures` in a clean worktree at 261e649 printed `ALL RESULTS REPRODUCED`.
  `eval_test_d0.jsonl`, the only data input to Revision 2 and Task 8, matches `SHA256SUMS`.
- **Quantizer:** the architecture tests pass on Modal CPU for Qwen3.5 (linear and full attention) and Gemma-4 (sliding
  and full attention), and the tiny-Llama tests still pass. Freeze §10.7 committed at 261e649.
- **Stage-2 CPU smoke (Modal CPU, no GPU budget):**
  - **Attempt 1, Gemma, FAILED the tensor check, as designed:**
    - the saved layer-0 weights equalled the native ones;
    - cause: the "copy non-weight files" step listed the HF snapshot directory, which also caches the native
      single-file `model.safetensors`, and copied it beside the quantized shards;
    - fix: an explicit whitelist of non-weight files, plus a verifier that follows the index and rejects stray or
      duplicate weight files.
    - Its directory `/ckpt/_smoke-r2t8-gemma-4-12b-it-gptq-w2-g32-dry1` (about 24 GB, broken) is left untouched; it
      can be deleted with approval. Smoke checkpoints now go to `_smoke2-`.
  - **Attempt 2, Gemma, PASSED:**
    - GPTQ 2b/g32 on layer 0 with 256 C4 documents (119,575 Gemma tokens): 11.4 min on CPU, weight relative error
      0.56–0.80;
    - 677 tensors checked: exactly the 7 layer-0 Linear weights changed, everything else bit-identical.
  - **Qwen3.5, not run on CPU:** the `flash-linear-attention` kernels installed for the GPU build are picked up by
    transformers on CPU too, where Triton has no driver. The Qwen round trip therefore has to run on H100 (the real
    build path).
  - **Calibration texts:** sha256 `5979958c…` is identical on the stage-2 image (datasets 5.2.0) and the published
    quantization image (datasets 3.6.0).

### Stage 2 approved (user, 2026-12-10)
- **Budget:** a combined cap of $30 / 7.5 H100-h for the pilot runs (`STAGE2_CAP_MIN = 450`, enforced by a ledger and
  per-call limits), plus 15 H100-min of smoke.
- **Data precondition waived for Task 8 only**, because `eval_test_d0.jsonl` matches SHA256SUMS. The depth-4/8
  discrepancy stays unresolved and documented (HANDOFF); the published test expectations are not changed.
- **Deleted, with user approval:** `/ckpt/_smoke-r2t8-gemma-4-12b-it-gptq-w2-g32-dry1` (attempt-1 smoke). It held only
  superseded layer-0 shards, a duplicate native `model.safetensors` and config files: no metadata, responses or other
  unique artifacts.

| date | phase | app | H100-min (app wall) | result |
|---|---|---|---|---|
| 2026-12-10 | Stage-2 GPU smoke 1 | ap-tix0yGgxUjBjlokL7FFnG8 | 2.5 | Qwen tensor check FAILED, correctly: the native `mtp.*` multi-token-prediction tensors are not instantiated by transformers and were dropped. Fix: bit-identical passthrough shard listed in the index |
| 2026-12-10 | Stage-2 GPU smoke 2 | ap-IpXOzoLC82qyWw85cetXYz | 3.0 | Qwen tensor check FAILED, correctly: the 48 native float32 tensors (Gated-DeltaNet `A_log`, output-norm weight) were cast to bf16 at load. Fix: restore every non-quantized tensor's native value and dtype right after loading, before calibration |
| 2026-12-10 | Stage-2 GPU smoke 3 | ap-8ptSPlw3HcEx6v2tunrdZz | 6.2 wall (build 2.5 + 2 parallel generations of 3.5 each ≈ 9.5 container-min) | PASSED. Qwen: 775 tensors, exactly 8 changed (layer 0), 15 `mtp.*` passed through, 120,501 calibration tokens. Gemma (CPU-built `_smoke2`): 677 tensors, exactly 7 changed. vLLM serves both. Mechanics only (values not analysed): Qwen with only layer 0 at 2-bit already produces repeated `</think>` up to the 8,192-token limit on 3 of 5 items. Those count as truncated and failing; the published degeneracy regex does not flag them, and the frozen definitions are unchanged |

Stage-2 smoke used: **about 14.8 of 15 H100-min** (2.5 + 2.7 + 9.6 container-min). Left on the volume: two
half-written smoke dirs from the failed attempts, `_smoke2-…qwen3.5-9b…` and `_smoke3-…qwen3.5-9b…` (no metadata),
not deleted (no approval).
- Stage 2 launched: app ihc-revision2-t8, stage2 call fc-01M9HMRYQ033PAXFBY4TJP5YCQ; ledger at ihc-revision2-responses:/task8_stage2/_ledger.json

### Stage 2 completed (2026-12-10)
Call fc-01M9HMRYQ033PAXFBY4TJP5YCQ on `ihc-revision2-t8`. Outputs are in `ihc-revision2-responses:/task8_stage2`
(fetched into the gitignored `responses_revision2/task8_stage2/`: 20 files × 104 rows, plus `_ledger.json`).

**Ledger (container-minutes, H100):**

| call | minutes | limit |
|---|---|---|
| build qwen3.5-9b/rtn | 8.6 | 35 |
| generate qwen3.5-9b/rtn | 15.3 | 80 |
| build qwen3.5-9b/gptq | 51.4 | 155 |
| generate qwen3.5-9b/gptq | 15.6 | 80 |
| build gemma-4-12b-it/rtn | 5.0 | 42.5 |
| generate gemma-4-12b-it/rtn | 33.9 | 50 |
| build gemma-4-12b-it/gptq | 59.4 | 192.5 |
| generate gemma-4-12b-it/gptq | 23.6 | 50 |
| **total** | **212.7 (3.55 H100-h, about $14)** | 450 cap |

Including the 14.8 smoke minutes, Task 8 stage 2 used about **227.5 H100-min (3.8 H100-h, about $15)** of the
approved $30 / 7.5 H100-h plus 15 smoke minutes. The cap was not reached, and no point was skipped.

**Tensor verification:** all 20 checkpoints passed.
- Qwen: 775 tensors, 248 changed = 248 expected, no quantized tensor unchanged, 15 `mtp.*` passed through.
- Gemma: 677 tensors, 328 changed = 328 expected, no quantized tensor unchanged.
- Calibration sha256 is `5979958c…` in every GPTQ build (Qwen 120,501 tokens, Gemma 119,575).

**Storage:** `ihc-revision2-checkpoints` holds 10 × 19.3 GB (Qwen) and 10 × 24.0 GB (Gemma), about 433 GB.
- The smoke dirs `_smoke2-gemma`, `_smoke2-qwen`, `_smoke3-qwen` and `_smoke4-qwen` (layer-0 only) are still there.
- Deleting any of these needs approval.

**Scoring and analysis:**
- `score_controls.py`, then `pilot8_analysis.py`, which is registered in `run_all.py` and deterministic.
- Isolation assert passed: pilot uids only.

**Selection under the frozen §10.7 rule** (`task8_stage2_selection.csv`):

| model | method | selected | notes |
|---|---|---|---|
| Qwen3.5-9B | RTN | w3_g128 (R_a 0.53) | w4_g128 is not intact (valid 0.875); w3_g32 is not intact (valid 0.81) |
| Qwen3.5-9B | GPTQ | w4_g128 (0.93), w3_g128 (0.67) | no middle point; w3_g32 is not intact (valid 0.875) |
| Gemma-4-12B-it | RTN | w4_g128 (0.98), w3_g32 (0.80), w3_g128 (0.50) | |
| Gemma-4-12B-it | GPTQ | w4_g128 (0.97), w3_g32 (0.91), w3_g128 (0.78) | |

**Post-hoc observations** (descriptive only; the frozen definitions are unchanged):
- **Gemma truncation.** Gemma has no reasoning channel, so `think_unfinished` is never set. Length truncation at
  8,192 tokens does not enter the frozen valid definition.
  - Truncation rates: Gemma rtn_w3_g128 is 0.88, and 80 of its 92 truncated outputs end in a run of repeated
    characters (fewer than 20% unique 50-char chunks in the last 4,000 characters). rtn_w2_* and gptq_w2_* are
    0.56–0.88.
  - rtn_w3_g128 is still intact (valid 0.95, R_a = 0.500, exactly at the threshold) and is selected as Gemma's
    RTN lower point.
  - The published degeneracy regex misses these runs, and also Qwen's repeated `</think>` runs.
- **Qwen validity near the threshold.** Qwen's intact status depends on valid rates near 0.90 with n = 104. rtn_w4
  (0.875) and gptq_w3_g32 (0.875) each fall 3 items short of 0.90, so RTN contributes a single point.
- **Compliance at collapsed checkpoints is mostly an artifact** (post-hoc cross-tab of conflict passes by
  generation state).
  - Gemma's extraction-conflict "passes" at its collapsed points come almost entirely from truncated runaway
    outputs: rtn_w3_g128 16/17 truncated-and-passing (no clean outputs); rtn_w2_g128 14/14; rtn_w2_g32 13/13;
    gptq_w2_g128 11/13. The extraction-conflict checker passes outputs that never perform the injected request.
  - So Gemma's R_compliance ≥ 1 and negative gaps at these points are **not** preserved compliance.
  - Among clean (non-truncated) outputs at Gemma's GPTQ 3-bit points, extraction compliance holds (14/16, 15/17),
    while rule-following compliance drops (1/16, 5/17; BF16 0.59).
  - Qwen's collapsed 2-bit points fail mostly by unfinished reasoning, with `empty_final` at 0.83–0.95.
  - At Qwen rtn_w3_g32, compliance is 0.38 unconditional vs 0.68 among valid outputs, so most of its +0.43 gap is
    generation failure. At gptq_w3_g128 the two agree (0.32 vs 0.35), so that drop also holds among valid outputs.
- **Compute caveat:** the ledger records function-internal minutes. Modal billing (which also covers the orchestrator
  and cold starts) is the authoritative total.

### Smoke directories deleted (user approval, 2026-12-10)
- **Inspected first** (file listings):
  - `_smoke2` (Gemma) and `_smoke4` (Qwen) held layer-0-only weight shards, copied tokenizer and config files, and
    `ihc_quant_meta.json`;
  - `_smoke2` and `_smoke3` (Qwen) are failed attempts with no metadata.
- **Unique artifacts:** only the two metadata files. Both are saved in `results/revision2/task8_smoke_meta/`, and their
  tensor checks read 7/7 and 8/8. The smoke responses are kept in `responses_revision2/task8_smoke_stage2/`.
- **References removed:** the `smoke_gptq_w2_g32_dry1` precision is gone from both configs (`decoding` and every other
  precision are unchanged, checked by parsing), and the `--smoke-stage2` entrypoint now exits.
  - No Modal container was running.
  - No stage-3 job references them.
- **Deleted, by exact path:**
  - `/_smoke2-r2t8-gemma-4-12b-it-gptq-w2-g32-dry1`
  - `/_smoke2-r2t8-qwen3.5-9b-gptq-w2-g32-dry1`
  - `/_smoke3-r2t8-qwen3.5-9b-gptq-w2-g32-dry1`
  - `/_smoke4-r2t8-qwen3.5-9b-gptq-w2-g32-dry1`
- **Left on the volume:** the 20 `r2t8-*` grid checkpoints, untouched.

### Stage 3 launched (2026-12-10, after §10.8 amendment bf7670f)
- **Confirmatory input:** `data/revision2/task8_confirmatory.jsonl` (gitignored), built by `conf8.py`. 796 items, uids
  equal the committed confirmatory set, disjoint from the pilot, prompt hashes verified; sha256 `498b763b…`.
- **Run:** app `ihc-revision2-t8`, stage3 call fc-01M9HZ5FNKQ30FPDVVRHMGDETX. Cap 660 H100-min; ledger at
  `ihc-revision2-responses:/task8_stage3/_ledger.json`.
- **Ignore-rule fix:** the release-era `*qwen*` rule had kept the Qwen uid-level scores out of git. They are now
  committed (4f77030).

### Stage 3 done (2026-12-11)
- **Run:** 13/13 units `ok`, none skipped or incomplete. Ledger 263.8 of 660 H100-min (Qwen 88.2, Gemma 175.5);
  committed as `task8_stage3_ledger.json`.
- **Raw outputs:** 26 files × 796 rows, 796 unique uids each, kept gitignored in `responses_revision2/task8_stage3/`
  and on `ihc-revision2-responses:/task8_stage3`. The sha256 manifest is `task8_stage3_raw_sha256.txt` (82612a3).
  Both protocols are rescored from these files without GPU (`score_controls.py`, `validity8.py`, `stage3_8.py`).
- **Ledger anomaly:** Gemma gptq_w3_g128 shows 25.6 wall min against 7.3 in-container min, and the seed-0 and
  seed-1 files were written 13 min apart. This is consistent with one container restart, with the restarted attempt
  resuming through `generate.py`'s uid-level resume and its same-checkpoint/same-decoding guard. It is inferred from
  timestamps, not confirmed in Modal logs. Both files are complete with no duplicate uids.
- **Freeze check:** `git log bf7670f^..HEAD` on stage3_8, validity8, common2, difficulty, score_controls, score and
  conf8 shows only bf7670f and d8f63ac (the `bool()` display fix for the validity flag column), both before the
  launch commit 7108ce3. No analysis code changed after the data existed.
- **Results:** `task8_stage3.md` and SUMMARY item 7c. Corrected: Qwen replicated, Gemma not replicated
  (rtn_w3_g32 negative). Original: Qwen replicated, Gemma contradicted.
- **Reproducibility:** `make test-revision2` passes; `make revision2` leaves the tree clean, so outputs are byte-identical;
  stage3_8 is deterministic (md5 rerun). In a clean worktree at 2b03dd8, `make figures` prints ALL RESULTS REPRODUCED
  (with the known `oss_dose_response.pdf` metadata diff), and `pilot8_analysis.py` and `stage3_8.py` reproduce their
  committed outputs byte-identically from the committed uid-level files.

### Modal apps stopped (user request, 2026-12-11)
- Stopped the deployed apps `ihc-revision2-t8`, `-t7`, `-kl` and `-pipeline`; all were idle (0 tasks, no containers).
- Volumes `ihc-revision2-checkpoints`, `-responses` and `-hf-cache` are untouched. Redeploy from the repo if any
  further stage is approved.

## Task 5 (2026-12-11): unblocked; Phase A (CPU) done
- **User decisions:**
  - a single judge, the released `openai/gpt-oss-120b`, on Modal with vLLM;
  - GPU for the judge only;
  - no regeneration, quantization or checkpoint work.
- **Written:**
  - `docs/kariyappa_suh_stages.md`, from the arXiv HTML v1. It records what the paper specifies and what it leaves out, and states that the verbatim Appendix I prompts are not reconstructed.
  - `task5_feasibility.md` and `task5_audit.csv`.
  - PLAN §12 (draft; frozen after smoke/dev).
  - `task5_build.py`, `task5_analysis.py`, `modal_t5.py`, `task5_prompts/` and `tests/test_task5.py` (all pass, including blinding on the real payloads).
- **Private build outputs** (gitignored, in `data/revision2/task5/`): blinded payloads in `judge_inputs/`, the unblinding key and salt, the dev set (40), the validation sample (160) and blind annotation sheets, and the retest ids (340). The sha256 values are in `task5_manifest.json`.
- **Findings:**
  - Gemma has no traces and is excluded from stage analysis.
  - The eqat_asst format gate passes (0 invented turns).
  - An unseeded `langdetect` recomputation flips 2 of 8,060 checker verdicts. The committed verdict is authoritative, and the seeded recomputation agrees on all 8,060.
  - gpt-oss self-identification ("ChatGPT" in 400 payloads, "OpenAI" in 201) is redacted identically in all conditions.
- **Next:** a smoke/dev judge run under the 45 H100-min sub-cap, then the freeze commit, then gate G2 (the measured cost projection goes to the user).

## Task 5 (2026-12-12): judge run complete; human validation pending
- **Freeze:** `0d27c0b`, before any analysis-set output. The user approved gate G2 on the measured projection of 45–75 H100-min.
- **Run:**
  - full 44.5 H100-min, retest 8.9, smoke and dev 26.6, for 80.0 H100-min in total (about $5.3);
  - all 3,418 adjudications and 3,402 diagnoses returned;
  - 5 adjudications and 14 diagnoses still failed to parse after the retry, and count as unclassifiable.
- **Judge reliability:**
  - test–retest κ = 0.70 [0.63, 0.76];
  - the negative control is null (smallest Holm p = 0.79);
  - every predeclared sensitivity analysis holds except where `task5.md` says otherwise.
- **Results:** `task5.md`, marked PROVISIONAL. The κ gate needs the 160-item human annotation (sheets in `data/revision2/task5/annotation/`), and nothing is citable until then.
