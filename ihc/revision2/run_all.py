"""`make revision2`: regenerate every revision-2 analysis from SAVED inputs only (no GPU, no external API).

Steps that lack inputs are reported as MISSING, never replaced by placeholders. The RTN zero-point statistics come from
the committed results/revision2/rtn_zero_point_stats.json (regenerating them needs the 13.8 GB native weights:
`python ihc/revision2/rtn_zero_points.py --weights <dir>`).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STEPS = [
    ("Task 1 generation failures", "failures.py", [ROOT / "scored"]),
    ("Task 6 paired quantizer comparisons", "paired_quantizers.py", [ROOT / "scored"]),
    ("Task 2 effective bits", "effective_bits.py", []),
    ("Task 4 control-prompt construction", "controls.py", [ROOT / "data/eval_test_d0.jsonl", ROOT / "third_party/IHEval"]),
    ("Task 4 analysis", "controls_analysis.py", [ROOT / "scored"]),
    ("Task 10 benchmark analysis", "bench_analysis.py", [ROOT / "results/revision2/scored_bench"]),
    ("Task 3 assistant-token KL", "kl_analysis.py", [ROOT / "results/revision2/kl_raw"]),
    ("Task 7 calibration arms (exploratory)", "calib7_analysis.py", [ROOT / "results/revision2/scored_t7"]),
    ("Task 7 absolute rates and draw uncertainty", "calib7_decomp.py", [ROOT / "results/revision2/scored_t7", ROOT / "scored"]),
    ("Task 8 stage-1 screening", "screen8.py", [ROOT / "results/revision2/scored_t8"]),
    ("Task 8 stage-2 pilot quantization", "pilot8_analysis.py", [ROOT / "results/revision2/scored_t8", ROOT / "results/revision2/scored_t8_stage2"]),
    ("Task 8 corrected pilot + stage 3 (§10.8)", "stage3_8.py", [ROOT / "results/revision2/flags_t8", ROOT / "results/revision2/flags_t8_stage2"]),
]


def main():
    missing, failed = [], []
    for name, script, needs in STEPS:
        lack = [str(p.relative_to(ROOT)) for p in needs if not p.exists()]
        if lack:
            missing.append(f"{name}: missing {lack} (run `make data` for data/ and third_party/)"); continue
        print(f"\n=== {name} ({script})", flush=True)
        r = subprocess.run([sys.executable, str(HERE / script)], cwd=ROOT)
        if r.returncode:
            failed.append(name)
    if not (ROOT / "results/revision2/rtn_zero_point_stats.json").exists():
        missing.append("Task 2: rtn_zero_point_stats.json absent -> RTN zero-point rows reported as UNMEASURED")
    if not (ROOT / "responses").exists():
        missing.append("Task 1: responses/ absent -> invented turns, final-answer length, extraction subtypes not computed")
    print("\n=== missing inputs"); print("\n".join(f"  - {m}" for m in missing) or "  none")
    print("\nREVISION 2 ANALYSES DONE" if not failed else f"\nFAILED: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
