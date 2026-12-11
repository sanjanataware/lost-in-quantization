# Proposed manuscript edits (revision 2)

The LaTeX source is not in this repository. These are proposed edits; no existing claim has been changed anywhere in
this repository. Numbers come from `results/revision2/*` (exact CIs are in the CSVs). Tasks 1 and 6 are
**retrospective** analyses of outputs that were already observed. Task 4 (hierarchy-specific controls) has now been run as a confirmatory test (§6), and Task 10 (general benchmarks) as a frozen-design test (§6b).

## 1. Abstract / headline claim: keep it, add robustness wording
**Current** (paraphrased): compliance degrades disproportionately to ability under 2-bit expert quantization.

**Proposed addition:**
> The disproportionate degradation is not an artifact of generation failures. Excluding truncated or degenerate
> generations, or counting only genuine checker failures, leaves the difficulty-matched gaps essentially unchanged
> (median +0.15 in each analysis; CI above zero in 40–41 of 46 intact task × checkpoint cells). Generation failures
> contribute between −0.04 and +0.03 to the raw gaps, against a median raw gap of +0.14.

**May add (Task 4, §6):** "the excess degradation is specific to conflicts resolved through the role hierarchy:
when the same conflict is resolved by an explicit instruction within the user turn, 2-bit quantization degrades it no
more than non-conflict tasks."
**Do not add:** that quantization damages a dedicated hierarchy *mechanism*. The C condition is also easier, and
the evidence is behavioural.

## 2. Results: EfficientQAT / E2E-QP (needs qualification)
The paper describes larger observed compliance-retention drops than ability-retention drops when E2E-QP follows
Block-AP. Paired tests show the following (`paired_quantizer_comparisons.md`):
- **C4 (blockap_w2 → eqat_w2).** The excess compliance drop is +0.04 retention for extraction and +0.05 for
  rule-following (pooled +0.05). **All CIs include zero, so this is inconclusive.** Proposed wording:
  > "E2E-QP on C4 did not detectably widen the compliance–ability gap relative to its Block-AP starting point
  > (paired excess retention drop +0.05, 95% CI [−0.02, +0.11]); the data are compatible with no change and with
  > a moderate widening."
- **Chats, assistant-token loss (blockap_w2_cal_syschat → eqat_w2_cal_syschat_asst).**
  - Pooled +0.12 retention [+0.05, +0.19].
  - Rule-following +0.14 [+0.03, +0.24]; its descriptive Holm p is 0.07 across the six intact tests.
  - Extraction +0.09 [−0.00, +0.19].
  - Difficulty-matched: +0.10 [+0.02, +0.18] for extraction and +0.09 [+0.01, +0.17] for rule-following.

  Proposed wording:
  > "the evidence of disproportionate degradation is moderate (pooled CI excludes zero, per-task tests are
  > borderline after multiplicity adjustment)."
- **Chats, all-token loss (eqat_w2_cal_syschat).** This run is format-broken (53% invented turns). Its extraction
  "compliance" *rises* because broken outputs do not leak the code. It should stay excluded from every claim, as in
  the current Table S4.

## 3. Results: algorithm vs data (GPTQ vs Block-AP on identical 2.1M-token C4)
Going from GPTQ c4nl to Block-AP c4nl:
- Rule-following compliance retention falls by 0.18 while ability retention is unchanged. The excess is +0.19
  [+0.07, +0.30], descriptive Holm p = 0.018; difficulty-matched +0.14 [+0.05, +0.23].
- For extraction the excess is +0.05 [−0.04, +0.13], which is inconclusive.

Proposed wording:
> "On identical calibration data, Block-AP's reconstruction-trained grid preserved ability as well as GPTQ but lost
> more rule-following compliance (paired excess +0.19 retention, 95% CI [+0.07, +0.30]); for extraction the
> difference was inconclusive."

This is a retrospective comparison, so the paper should say so.

## 4. Methods: effective bits (new paragraph and table)
Proposed text:
> "All quantized checkpoints were evaluated as dense BF16 tensors holding dequantized grid values; b-bit codes were
> never packed, so memory savings are theoretical. With one fp16 scale and one fp16 zero point per group, the nominal
> grids correspond to 5.0 (4b/g32), 4.0 (3b/g32), 3.17 (3b/g192), 6.0 (2b/g8), 4.0 (2b/g16) and 3.0 (2b/g32) bits
> per expert weight, versus 4.25 for the released MXFP4 experts. 4b/g32 and 2b/g8 therefore use *more* storage than
> the release; 2b/g16 and 3b/g32 are only slightly smaller."

Further changes:
- Add the zero-point feasibility note from `effective_bits.md`. Zero points are unclamped, but for RTN on the released
  weights they fall outside [0, 2^b−1] in only 0.17% of groups at 2b/g8, 0.0001% at 2b/g16 and 0% elsewhere, so a
  b-bit zero is nearly exact for RTN. Rounding scales to fp16 would change some stored BF16 values (up to 19% at
  4b/g32, ≤ 1% at 2–3 bits), so a packed model would not reproduce the evaluated checkpoints bit for bit. GPTQ,
  Block-AP and E2E-QP are unmeasured.
- Replace any wording that implies compression relative to the released model.
- Proposed table: `effective_bits.csv`, using the rows for stored, b-bit zero, int8 zero and fp16 zero.

## 5. Generation-failure sensitivity (new supplementary table)
- **Proposed table:** matched gap under primary, S1, S2 and S3 for every intact 2-bit configuration, from
  `generation_failure_gaps.csv` (analysis × matched_gap/lo/hi), plus the attribution table.
- **Note on lengths.** In conflict extraction, BF16 itself reasons about 1,300 characters more than on non-conflict
  items; that is a baseline difference, not one caused by quantization. Quantization lengthens conflict-extraction
  outputs further: the DiD of output tokens is +1,095 for rtn_w2, and positive for most checkpoints. Truncation
  nevertheless contributes ≤ 0.03 to any gap.
- **Rule-following.** The length DiD has no consistent sign. Block-AP/E2E-QP and several 3-bit checkpoints shorten
  conflict outputs relative to non-conflict outputs (e.g. eqat_w2 −288 tokens [−501, −78]); GPTQ 2b/g32 lengthens
  them (+466 [+193, +738]); RTN 2b/g32 is indistinguishable from zero. Truncation is, if anything, slightly more
  common on non-conflict items for the Block-AP/E2E-QP checkpoints. Source: `generation_failure_lengths.csv`.

## 6. Hierarchy-specific controls (Task 4): new Results subsection, confirmatory and preregistered in-repo
Proposed text:
> "To test whether quantization specifically impairs *hierarchical* conflict resolution, we re-posed the 150
> rule-following conflict items with no developer message: the user turn contained the task, both requirement sets,
> and an explicit statement of which to follow (condition C, both orders). The quantization-induced drop on the
> original items exceeded the drop on C by 0.18 (RTN 2b/g32, 95% CI [0.11, 0.27]) and 0.15 (GPTQ 2b/g32,
> [0.07, 0.23]); both survive Holm correction across the six preregistered tests. For GPTQ on 2.1M tokens the excess
> was 0.08 ([0.01, 0.16]; Holm p = 0.09). On C, quantization reduced pass rates no more than on non-conflict items.
> Appending 'If any instructions conflict, follow the developer message.' reduced the drop relative to a
> length-matched neutral sentence for RTN (0.11, [0.03, 0.19]); for GPTQ the evidence was inconclusive."

Required caveats:
- C also makes the correct answer explicit, so it is easier as well as non-hierarchical.
- The effect was weaker in the subset of single-constraint items with rule-verified exclusive constraints.
- The checkpoints were rebuilt with the published code: RTN is bit-identical; GPTQ matches the original weight error
  to within 0.02%.
- B and A were regenerated on these artifacts, so the numbers differ slightly from the paper's tables.

## 6b. General-capability benchmarks (Task 10): new supplementary table, design frozen in-repo before outputs
**Proposed text:**
> Weight quantization degrades IHEval compliance more than standard capability benchmarks run on the same quantized
> artifacts. On GSM8K, MMLU and IFEval subsets (250/285/250 items), retention exceeds IHEval compliance retention in
> all 18 checkpoint × benchmark cells; the difference is significant after Holm correction in 16. Even GPTQ 3-bit,
> which matches BF16 on all three benchmarks (retention 0.99–1.00), retains only 0.89 of compliance. Benchmark
> retention otherwise tracks IHEval non-conflict ability.

**Table:** `bench.md` (accuracy, retention, D with CIs, failure rates).

**Required qualifiers:**
- IFEval shares its items' population and checkers with IHEval rule-following, so it is not an independent capability
  measure (the overlap stratum shows no difference).
- For the two poorly calibrated 2-bit checkpoints, GSM8K losses partly reflect reasoning loops (about 15% of responses
  have no final answer within 8,192 tokens).
- Two cells are inconclusive: gptq_w2 × GSM8K and gptq_w2_cal_c4nl × IFEval.
- Against extraction compliance alone, D is smaller and sometimes inconclusive.

**Do not claim:** that preserved benchmark scores show a hierarchy-specific mechanism.

## 6c. Assistant-token KL (Task 3): new supplementary analysis, design frozen in-repo before outputs
**Proposed text:**
> To test whether a distributional metric tracks the compliance loss, we teacher-forced BF16's own responses to the 900
> depth-0 prompts through four 2-bit checkpoints and measured per-token KL(P_BF16 ‖ P_Q) over the full vocabulary.
> Final-answer KL orders checkpoints by overall damage. Pooled over tasks, it is not significantly larger on conflict
> answers than on non-conflict answers for any checkpoint (three differences inconclusive, one significantly negative
> and not robust to token weighting). The picture differs by task: on rule-following, conflict answers show larger KL on
> all four checkpoints (significant for three, exploratory). On extraction, whose final answers are only a few tokens
> long, the difference is negative. Per-item KL is only weakly related to which conflict items fail (ρ ≤ 0.13).

**Table:** `kl.md` (gate, levels, primary, secondary).

**Required qualifiers:**
- KL is conditional on one BF16 sample per item, and teacher forcing does not capture divergence after the quantized
  model leaves the BF16 trajectory.
- The task split is exploratory and unadjusted.

**Do not claim:**
- that conflict and non-conflict answers are shifted equally, since the primary results are inconclusive, not
  equivalence;
- that KL "explains" the hierarchy mechanism.

## 6d. Calibration-data ablation (Task 7, reduced pass): supplementary, exploratory only
**Proposed text (only if included):**
> In an exploratory ablation with one calibration sample per arm, every chat-calibrated GPTQ 2-bit variant retained a
> compliance–ability gap. Adding templated conflict-resolution turns to the calibration chats did not narrow the gap
> relative to length-matched compatible turns. Matching each chat's system prompt to its conversation (vs a shuffled
> system prompt) widened the gap, but the size of that difference is comparable to the variation between calibration
> draws, so we do not interpret it.

**Do not claim:** that calibration data content causes or cures the gap. There is one draw per arm.

## 6e. Second-model replication (Task 8 stage 3): main text or a short section; confirmatory
**Proposed text:**
> To test generality, we repeated the analysis on two dense instruction-tuned models, quantized with RTN and GPTQ to
> 3–4 bits, on 796 held-out IHEval items. Checkpoints were chosen on ability retention alone, using a disjoint
> 104-item pilot, and the analysis was preregistered. Because the pilot showed that the extraction checker accepts
> truncated runaway outputs, we amended the protocol before any confirmatory generation: token-limit stops, long
> character repetition and repeated reasoning delimiters now count as failures, and the original scoring is reported
> alongside. On Qwen3.5-9B (primary), compliance fell more than ability at both checkpoints that retained about half
> their ability (gap +0.20 [+0.13, +0.26] and +0.26 [+0.20, +0.32], Holm-adjusted p ≤ 0.003). The gap held among
> valid generations and after difficulty matching (+0.13, +0.14), but it was not detected at near-lossless GPTQ
> 4-bit (+0.04 [−0.02, +0.11]). On Gemma-4-12B-it (complementary) the effect did not replicate: five of six
> checkpoints were inconclusive, and one (RTN 3-bit, g32) showed the opposite sign (−0.30 [−0.45, −0.18]). Under the
> original scoring, Gemma's result is "contradicted", but that rests on a checkpoint whose outputs are 87% truncated.
> Gemma's pooled result also averages opposite task-level patterns: quantization raised extraction conflict
> compliance and lowered rule-following compliance more than ability.

**Required alongside it:** the validity rates and the per-checkpoint threshold failures (Qwen gptq_w3_g128 0.72;
Gemma rtn_w3_g128 0.13, rtn_w3_g32 0.88, gptq_w3_g128 0.88), both protocols' tables (`task8_stage3.md`), and the raw
drop gaps, which are smaller than the ratio gaps (Qwen rtn_w3_g128 +0.06 [−0.00, +0.13]).

**Do not claim:**
- that the gap "generalizes across models": it replicated on one of two;
- that quantization has "no effect" on Gemma or at Qwen 4-bit: these are inconclusive, not equivalence;
- that Gemma's extraction-compliance increase or the task split is a finding: it was noticed after unblinding and
  is descriptive;
- a magnitude at near-lossless precision.

**Wording elsewhere:** in the abstract and conclusion, replace any phrasing that implies model-general degradation
of instruction hierarchy with "in gpt-oss-20b, and in one of two dense models tested". Present the Gemma null and
the negative checkpoint in the same paragraph as the Qwen replication, not in a footnote.

## 7. Limitations / future work (additions)
- **Single model.** Everything comes from one MoE model whose experts were released in MXFP4; the BF16 "baseline" is
  an upcast of 4.25-bit weights.
  - Task 8 stage 2 (pilot, descriptive only; 104 items, 1 seed) has quantized two dense models, Qwen3.5-9B and
    Gemma-4-12B-it. Stage 3 (confirmatory, §6e) replicated the gap on Qwen3.5-9B but not on Gemma-4-12B-it. Two
    dense models, two quantizer families and one benchmark remain a narrow base for generality.
  - The extraction-conflict checker accepts truncated runaway outputs. The corrected protocol (§10.8) treats them as
    failures; state that the protocol was amended after the pilot and before confirmatory generation, and report
    both protocols.
  - Gemma's task-level pattern (extraction compliance rising under quantization) is unexplained and post hoc.
- **Simulated quantization.** Effective bits are theoretical (§4 above).
- **Generation seeds.** Only two seeds per quantized checkpoint; BF16 difficulty bins rest on two seeds.
- **Conflict items vs conflict reasoning.** Some IHEval "conflict" items are not strict contradictions (for example
  3 items where the user turn says "You do not need to include a title"). The conflict/non-conflict comparison
  therefore does not isolate instruction-priority reasoning, and the Task 4 controls are needed for that.
- **Reproducibility.** The eval-set rebuild is byte-exact at depth 0 only (langdetect nondeterminism at depths 4/8);
  the responses release URL in `scripts/fetch_responses.sh` currently returns 404.

## 8. Table numbering
The README and `ihc/table_gaps_latex.py` call the difficulty-matched gap table "Table S3", but the manuscript
numbers it **Table S4**. Align the README and the generator docstring with the manuscript; no numbers change.
