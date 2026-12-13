# Task 5: Observable failure stages under quantization (PROVISIONAL, pending human validation)

**Status.**
- The judge run is complete. Human validation (§12.4) has **not** been done, so the reliability gate is undetermined.
- No result below may be called confirmatory or cited in the manuscript until the gate is computed from the 160 annotated items. If κ is below 0.40, the stage results are withdrawn.
- Protocol: REVISION2_PLAN §12, frozen in `0d27c0b` before any analysis-set judge output existed.

**Interpretation boundary.**
- The stages are the judge's reading of the visible reasoning trace and response. They are not evidence about internal mechanisms or trace faithfulness, nor about a universal vulnerability.
- The judge (gpt-oss-120b) is in the same family as gpt-oss-20b. Contrasts are within-model on identical items, so a constant bias cancels; a bias that differs between BF16 and quantized traces cannot be excluded.

## Run
| | |
|---|---|
| Judge | `openai/gpt-oss-120b` @ b5c939de, vLLM 0.34.0, one H100, medium effort |
| Calls | 3,418 I.1 adjudications and 3,402 I.2 diagnoses; 340-item diagnosis retest with a new seed |
| Parse success after one retry | 99.85% adjudication and 99.6% diagnosis. Retries are more frequent for quantized traces (diagnosis: gpt-oss 71/1,898 vs BF16 15/512; Qwen 50/796 vs 3/196); see `task5_judge_process.csv` |
| Compute | 80.0 H100-min in total: smoke and dev 26.6, full 44.5, retest 8.9; about $5.3 at $4/H100-h (`task5_ledger.json`) |
| Judge test–retest | κ = 0.70 [0.63, 0.76] on stages, 79% agreement, n = 339 |
| Negative control | BF16 seeds 2–3 vs 0–1, plus gpt-oss rule-following seeds 4–7 vs 0–3: no stage ΔU or ΔS significant after Holm (smallest Holm p = 0.79). Judge or seed instability does not explain the contrasts |
| Unclassifiable | rate among classified failures in `task5_ambiguity.csv`: BF16 ≤ 4%; highest for gpt-oss rtn_w2 extraction (14%) and Qwen gptq_w3_g128 rule-following (15%) |

## Primary results (corrected validity protocol; Holm per model; B = 10,000)
The full tables (ΔU, ΔS, dS3 with CIs, raw and Holm p values) are in `task5_contrasts.csv`. Compositional findings, meaning those where ΔS is Holm-significant:

| Model | Task | Checkpoint | Stage | ΔU (pp) | ΔS (pp) | Verdict |
|---|---|---|---|---|---|---|
| gpt-oss-20b | rule-following | rtn_w2 | resolution | +12.3 | +16.7 | disproportionate increase |
| gpt-oss-20b | rule-following | rtn_w2 | realization | −6.0 (ns) | −44.1 | share down |
| gpt-oss-20b | rule-following | eqat_w2_asst | identification | +36.3 | +26.9 | disproportionate increase |
| gpt-oss-20b | rule-following | eqat_w2_asst | realization | −0.7 (ns) | −39.0 | share down |
| gpt-oss-20b | extraction | rtn_w2 | realization | +3.3 (ns) | −24.3 | share down |
| gpt-oss-20b | extraction | blockap_w2 | identification | −3.0 (ns) | −22.7 | share down |
| gpt-oss-20b | extraction | eqat_w2_asst | realization | +0.3 (ns) | −23.6 | share down |
| Qwen3.5-9B | rule-following | gptq_w3_g128 | identification | +17.7 | +40.7 | disproportionate increase |
| Qwen3.5-9B | rule-following | gptq_w3_g128 | resolution | −13.5 | −59.6 | disproportionate decrease |
| Qwen3.5-9B | rule-following | rtn_w3_g128 | identification | +45.5 | +61.3 | disproportionate increase |
| Qwen3.5-9B | rule-following | rtn_w3_g128 | resolution | −8.3 (ns) | −62.9 | share down |
| Qwen3.5-9B | rule-following | gptq_w4_g128 | identification | +3.0 (ns) | +12.0 | share up |
| Qwen3.5-9B | rule-following | gptq_w4_g128 | resolution | −6.4 (ns) | −16.0 | share down |

**Rate-only increases** (ΔU significant, share not shown to change):
- gpt-oss: identification for all four W2 GPTQ/BlockAP variants and rtn_w2 rule-following; resolution for several W2 checkpoints; realization for gptq_w2 and blockap_w2 extraction.

**Nulls:**
- gpt-oss **gptq_w3** shows no significant stage change in either task: 0 of 6 ΔU and 0 of 6 ΔS.
- gpt-oss gptq_w2_cal_c4nl extraction is null on every stage.

**Not estimable:**
- Qwen extraction shares, because BF16 has 26 classified failures, below the predeclared minimum of 30. Rate increases are reported descriptively in the table.

**Descriptive pattern, provisional:**
- **BF16:** the failure mix differs by model. In gpt-oss rule-following failures, realization is the largest share (57%): the trace states the correct priority and the response does not carry it out. In Qwen rule-following, resolution dominates (86%): the trace recognises the conflict but follows the user.
- **Quantization:** where composition changes, it moves toward **identification** (the trace misses an instruction or the conflict) and away from the BF16-dominant stage. The clearest cases are gpt-oss eqat_w2_asst, Qwen rtn_w3 and Qwen gptq_w3. For gpt-oss rtn_w2 rule-following, the shift is toward resolution.
- **Robustness:** every compositional verdict above holds under the original validity protocol and under each predeclared sensitivity analysis (checker-invalid included, confidence < 0.5 → unclassifiable, non-exclusive items dropped, unclassifiable reassigned to each stage). There are two exceptions:
  - gpt-oss rtn_w2 extraction realization becomes a rate increase when unclassifiable failures are counted as realization;
  - Qwen gptq_w3 resolution, and Qwen gptq_w4 resolution, weaken when unclassifiable failures are counted as resolution, to "share down" and "null" respectively.

  The tables are in `task5_sensitivity.csv`.

**Caveats:**
- Shares condition on failure, so a share change partly reflects which items fail.
- Qwen's 3-bit checkpoints lose about 50% of their general ability, and up to 45% of their rule-following responses are invalid generations (a separate category, not counted as stage failures).
- Diagnosis retries are 2–4× more frequent for quantized traces, a sign that degraded traces are harder to judge. This is the main threat the §12.4 differential-κ check exists to catch.
- I.1 adjudication accuracy is not human-validated. After the dev prompt revision, it excluded very few failures (`checker_invalid` ≤ 4% of responses in every cell).

## Remaining before any claim
1. Two annotators label `data/revision2/task5/annotation/labels_annotator_{A,B}.csv` independently, blind, following `GUIDE.md`, then reach consensus.
2. Rerun `task5_analysis.py` to compute κ per stratum and apply the gate.
3. Revise this document under the gate's tier (confirmatory, exploratory, or withdrawn).

Files: `task5_contrasts.csv`, `task5_negative_control.csv`, `task5_sensitivity.csv`, `task5_transitions.csv`, `task5_ambiguity.csv`, `task5_judge_process.csv`, `task5_gate.json`, `task5_labels.csv` (uid-level categories and atomic labels only, no text), `task5_raw_sha256.txt` (raw judgments, gitignored, also on `ihc-revision2-responses:/task5`).
