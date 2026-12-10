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
| (none yet) | | | 0 | $0 | |
Running total, Phase 1: **0 H100-min**.

## Log
- 2026-12-10: audit done; REVISION2_PLAN.md written. `make test`: ALL TESTS PASSED. Baseline `make figures`: running in a detached worktree of main.

## Awaiting user
- Access to the Modal volumes `ihc-checkpoints` and `ihc-responses` (teammate's workspace), or approval to rebuild the checkpoints here.
- Location of the responses release (`scripts/fetch_responses.sh` REPO/TAG), or a fixed `gh auth login`.
- `docs/kariyappa_suh_stages.md` (Task 5).

## Next steps
1. Task 1 `python ihc/revision2/failures.py`
2. Task 6 `python ihc/revision2/paired_quantizers.py`
3. Task 2 `python ihc/revision2/effective_bits.py`
4. Task 4 construction, then freeze, then smoke test
