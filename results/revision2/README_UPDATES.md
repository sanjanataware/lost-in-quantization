# Revision 2: repository and reproduction changes

The published pipeline is unchanged: no existing script, config, scored file, result, or Make target was modified,
except that `Makefile` gained two targets. Verified: `make figures` → **ALL RESULTS REPRODUCED** on `main` (and
re-checked on `revision2`; see PROGRESS.md); `make test` → ALL TESTS PASSED.

## Added
| Path | Purpose |
|---|---|
| `REVISION2_PLAN.md` | audit, per-task design, **Task 4 design freeze (§4, commit 48304f1)**, deviation log |
| `ihc/revision2/common2.py` | loaders with explicit whitelists, failure categories, fast cluster bootstrap (`GroupBoot`, unit-tested to reproduce `difficulty.boot` exactly), Holm, bootstrap p |
| `ihc/revision2/failures.py` | Task 1 |
| `ihc/revision2/paired_quantizers.py` | Task 6 |
| `ihc/revision2/effective_bits.py`, `rtn_zero_points.py` | Task 2 (the latter needs the public native weights; output JSON committed) |
| `ihc/revision2/controls.py`, `swap_table.py`, `score_controls.py`, `controls_analysis.py` | Task 4 construction, swap inversions, scoring, frozen analysis |
| `ihc/revision2/modal_gen.py` | isolated Modal generation app `ihc-revision2-generate` (volumes `ihc-revision2-responses`, `ihc-revision2-hf-cache`; mounts `ihc-checkpoints` read-only only with `IHC_R2_CKPTS=1`) |
| `ihc/revision2/run_all.py` | `make revision2` driver: saved inputs only, lists missing inputs |
| `ihc/revision2/tests/test_revision2.py` | `make test-revision2` |
| `results/revision2/` | all new outputs; `scored/` subfolder for new per-prompt scores (uid-level, no prompt text) |

## New Make targets
- `make revision2`: every revision-2 analysis from saved inputs (no GPU, no API).
- `make test-revision2`: revision-2 unit tests (needs `make data`).

## .gitignore additions
`data/revision2/` (IHEval-derived prompts, CC BY-NC-ND, never committed), `responses_revision2/`, `results/revision2/private/`.

## Environment notes for the README
- `scipy` is imported by `revision_analysis.py` and `table_heldout_loss.py` but is not in `requirements.txt` (1.17.1 used here).
- Revision-2 extras (dev only): `safetensors` (Task 2 weight decoding), `tiktoken` (prompt-length table),
  `transformers==4.56.2` + `jinja2` (render-parity check), `modal==1.6.4`.
- `make data` reproduces `eval_test_d0.jsonl` byte for byte, but **not** `eval_test.jsonl` (depths 4/8),
  `eval_train.jsonl`, `eval_val.jsonl` or `split_manifest.json`: filler selection calls IFEval checkers that use the
  unseeded `langdetect` (two local rebuilds disagree on 18 depth-4/8 uids), and the manifest stores an absolute path.
  The paper uses depth 0 only, so reported results are unaffected; Task 9 (depths 4/8) and the IHEval-train calibration
  arm are affected. Suggested README fix: state this, and seed langdetect (`DetectorFactory.seed = 0`) in a future rebuild
  (not done here, as it would change the committed hashes).
- `scripts/fetch_responses.sh` points at `sanjanataware/182project` release `v1.1`, which returns 404 (as does the
  current origin `sanjanataware/lost-in-quantization`); the README's level-2 instructions cannot currently be followed
  from a fresh clone.
- `make score` rewrites `scored/` in place; never run it with extra response files in `responses/`.
- Table naming: README / `table_gaps_latex.py` say "Table S3"; the manuscript numbers this table S4.
