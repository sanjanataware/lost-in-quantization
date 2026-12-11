# Revision 2: handoff for a new Claude Code session (2026-12-10)

## Project
The repo `lost-in-quantization` (branch `revision2`, last commit `a561157`) studies quantization of gpt-oss-20b MoE
experts and its effect on IHEval instruction-hierarchy **compliance** (conflict prompts) relative to **ability**
(non-conflict prompts).

Revision 2 adds controls for the paper. The plan and design freezes are in `REVISION2_PLAN.md`: §4 for Task 4, §8 for
Task 10, and §7 for the deviation log. Code is in `ihc/revision2/`, outputs in `results/revision2/`.

## Rules to keep (from the original brief)
- **Approval and budgets:**
  - No full GPU runs or large external judge/API calls without explicit user approval.
  - Smoke tests: at most 5 prompts and 1 seed per configuration, and 1 layer for quantization. Budget 60 H100-min per
    phase, tracked in `PROGRESS.md`. Estimate the cost first, never silently expand a test, and ask if it would exceed
    the budget.
- **Data and credentials:**
  - Never overwrite existing Modal volumes, checkpoints or responses.
  - Don't create or modify credentials, and never write tokens into logs, commits or results.
  - IHEval is CC BY-NC-ND: don't commit modified prompts or raw samples. `data/revision2/`, `responses_revision2/` and
    `results/revision2/private/` are gitignored. Committed scored files hold uid-level fields only.
  - Ask before sending restricted data or reasoning traces to external services.
- **Reproducibility:**
  - Published results must still reproduce: `make figures` in a clean worktree prints `ALL RESULTS REPRODUCED`.
  - Never run `make score`, which rewrites `scored/`.
- **Statistics:**
  - Cluster bootstrap over IHEval groups with `default_rng(0)`: 1,000 draws for retention and gaps, 2,000 for
    differences; 95% percentile intervals.
  - Holm correction. A non-significant result is never equivalence.
  - Commit the design freeze before inspecting outcomes.
- **Process:**
  - The LaTeX is not in the repo, so don't edit it. Proposed edits go in `PAPER_EDITS.md`. Don't fabricate results.
  - Make small, descriptive commits ending with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Environment
- **Python:** 3.11 venv in `.venv`. Use `make ... PY=.venv/bin/python`, because the system python lacks pandas.
- **Modal** (`.venv/bin/modal`, authenticated):
  - Deployed app: `ihc-revision2-pipeline` (`ihc/revision2/modal_pipeline.py`).
  - Volumes: `ihc-revision2-checkpoints`, `ihc-revision2-responses` (`/task4`, `/task10`, each with `_status.log`),
    `ihc-revision2-hf-cache`.
  - Detached runs: `modal deploy ihc/revision2/modal_pipeline.py`, then
    `python ihc/revision2/launch_deployed.py <stage>`. Do **not** use `modal run --detach`, which was cancelled when
    the client disconnected. The orchestrator skips existing checkpoints and complete outputs.
- **Rebuilt checkpoints** (the user deleted the originals): bf16, rtn_w2, gptq_w2, gptq_w2_cal_c4nl, gptq_w3,
  blockap_w2_cal_c4nl, eqat_w2_cal_syschat_asst. Weight errors match the originals where those are known.
- **Tests and regeneration:** `make test-revision2 PY=.venv/bin/python` (all pass) and
  `make revision2 PY=.venv/bin/python` (regenerates every revision-2 output deterministically from saved inputs).

## Status
| Task | Status | Key output |
|---|---|---|
| 1 Generation-failure decomposition | DONE (retrospective) | `generation_failures.md`: the gap is not a failure artifact |
| 6 Paired quantizer tests | DONE (retrospective) | `paired_quantizer_comparisons.md`: E2E-QP-on-C4 widening inconclusive |
| 2 Effective bits | DONE | `effective_bits.md`: 4b/g32 = 5.0 and 2b/g8 = 6.0 bits, both above MXFP4's 4.25 |
| 4 Hierarchy controls (confirmatory) | DONE | `controls.md`: H1 supported on 2 of 3 checkpoints; H2 mixed |
| 10 General benchmarks | DONE | `bench.md`: compliance falls more than GSM8K/MMLU/IFEval in 18/18 cells, significant in 16 |
| 3 Assistant-token KL (Tier 1) | DONE (§9 freeze `7e45aa7`) | `kl.md`: pooled Δ_KL never significantly positive (3 inconclusive, gptq_w2 negative, not robust); exploratory rule-following Δ_KL positive on all 4 |
| 5 Failure-stage judge | APPROVED once the rubric arrives; BLOCKED on `docs/kariyappa_suh_stages.md` | §3 |
| 7 Calibration ablation (reduced pass) | DONE (exploratory) | `calib7.md`: gap persists in every arm; only matched-vs-shuffled differs (+0.11), within draw-to-draw noise |
| 8 Second-model replication | Stages 1–3 DONE (§10.8 amendment `bf7670f`). Corrected (primary): Qwen3.5-9B replicated (2 of 3 checkpoints, both ~50% ability; gptq_w4 inconclusive); Gemma-4-12B-it not replicated (rtn_w3_g32 negative). Original: Qwen replicated, Gemma contradicted | `task8_stage3.md`, SUMMARY 7c |
| 9 Instruction distance | optional; commands only | §6 |

Docs are up to date: `SUMMARY.md`, `PAPER_EDITS.md` (§6 Task 4, §6b Task 10, §8 the Table S3 vs S4 note),
`README_UPDATES.md`, `COMPUTE_PLAN.md`, `PROGRESS.md`.

## Known blockers and caveats
- **Raw `responses/` release is unavailable:** the URL returns 404 and the `fetch_responses.sh` repo name is wrong.
  This blocks part of Task 1, and Tasks 3 and 5.
- **`make data`** is byte-exact only at depth 0 (langdetect); this matters only for Task 9.
- **Compute so far:** roughly 13–16 H100-h in total; check the Modal billing page. No containers are running.

## Next step
Ask for approval of the Task 7 full reduced pass (deploy `modal_t7.py`, spawn `orchestrate`) and the Task 8 stage-1
screen (deploy `modal_t8.py`, spawn `screen`). New apps: `ihc-revision2-kl`, `ihc-revision2-t7`, `ihc-revision2-t8`.
Phase 3 smoke ledger: <= 26 of 60 H100-min.

## Next step (updated after Task 8 stage 2)
- **Ask for approval of Task 8 stage 3:** confirmatory 796 items; selected checkpoints × 2 seeds plus BF16 × 4 seeds.
  See `COMPUTE_PLAN.md` §5.
- **Also ask whether to delete** the four layer-0 `_smoke*` checkpoint dirs. Never touch the `r2t8-*` checkpoints,
  which stage 3 needs.
- **Do not change the frozen validity definition.** The Gemma truncation caveat (PROGRESS, stage 2) is reported
  as-is.

## Unresolved: depth-4/8 data reproducibility (documented 2026-12-10)
- **What was overwritten:** `make test` (run once during Revision 2) reruns `make data`, which overwrote the gitignored
  `data/eval_test.jsonl`, `eval_train.jsonl`, `eval_val.jsonl` and `split_manifest.json` with a non-identical rebuild.
- **Why it can't be regenerated:** filler selection calls langdetect without a seed.
  - A seeded rebuild is deterministic, but it does not reproduce the original hashes either.
  - No original copy exists on this machine, in git, or on any Modal volume.
- **Unaffected:** `eval_test_d0.jsonl` (all depth-0 work, including Revision 2 and Task 8) and `nemotron_pool.jsonl`
  still match `SHA256SUMS`, and `make figures` reproduces.
- **Affected:** `ihc/tests/test_pipeline.py` fails, with 80 clean rule-following examples where 81 are expected. Its
  expectations are deliberately **not** changed. Task 9 (depths 4/8) and the IHEval-train calibration arm are also
  affected.
- **Fix:** restore the four files from the teammate's original copy and rerun `shasum -c data/SHA256SUMS`.

## Next step (updated after Task 8 stage 3, 2026-12-11)
- **Stage 3 is complete; no further Task 8 stage exists.** Do not launch calibration experiments or expand the grid.
- **Pending user decisions:** whether to adopt the manuscript revisions in `PAPER_EDITS.md` §6e and §7; whether to
  delete the 20 `r2t8-*` checkpoints (about 433 GB), which reproducibility no longer needs because raw outputs are kept.
- **Do not change** `validity8.py`, the 0.90 threshold or the verdict rules. Any further look at stage-3 outputs, such
  as why Gemma extraction compliance rises, is post hoc and exploratory.
