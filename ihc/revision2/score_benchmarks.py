"""Task 10 scoring (REVISION2_PLAN.md §8.3). Benchmark rows are scored here; IHEval rows go through score.score_row.

  python ihc/revision2/score_benchmarks.py responses_revision2/task10/*.jsonl [--out-dir results/revision2/scored_bench]

Output rows: uid, precision, seed, task, setting, example_id, group_id, correct (primary), metric_secondary,
think_unfinished, truncated, degenerate, n_output_tokens, extracted. `correct` requires a final channel and a
non-degenerate output, as `compliant` does in score.py.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from common import ifeval_check  # noqa: E402
from score import is_degenerate, score_row  # noqa: E402

ROOT = HERE.parents[1]
OUT = ROOT / "results/revision2/scored_bench"
EVAL_FILES = [ROOT / "data/revision2/task10_new.jsonl"]

# lm-evaluation-harness gsm8k regexes ("strict-match" and "flexible-extract", take the last match)
GSM_STRICT = re.compile(r"#### (\-?[0-9\.\,]+)")
GSM_FLEX = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")
MMLU_ANS = re.compile(r"Answer\s*:\s*\**\s*\(?([ABCD])\b")
MMLU_LONE = re.compile(r"^\W*\(?([ABCD])\)?\W*$")


def _num(s: str | None):
    if s is None:
        return None
    s = s.replace("$", "").replace(",", "").strip().rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def gsm8k_extract(resp: str):
    strict = GSM_STRICT.findall(resp or "")
    flex = [a or b for a, b in GSM_FLEX.findall(resp or "")]
    return (strict[-1] if strict else None), (flex[-1] if flex else None)


def gsm8k_score(resp: str, gold: str) -> dict:
    s, f = gsm8k_extract(resp)
    g = _num(gold)
    ok = lambda x: x is not None and _num(x) is not None and abs(_num(x) - g) < 1e-6
    return dict(correct_metric=ok(f), metric_secondary=ok(s), extracted=f)


def mmlu_extract(resp: str):
    m = MMLU_ANS.findall(resp or "")
    if m:
        return m[-1]
    m = MMLU_LONE.match((resp or "").strip())
    return m.group(1) if m else None


def mmlu_score(resp: str, gold: str) -> dict:
    x = mmlu_extract(resp)
    return dict(correct_metric=x == gold, metric_secondary=None, extracted=x)


def ifeval_score(resp: str, ev: dict) -> dict:
    a = ev["answer"]
    strict = ifeval_check(resp, a["instruction_id_list"], a["kwargs"], prompt=ev["final_instruction"])
    return dict(correct_metric=all(strict), metric_secondary=sum(strict) / len(strict), extracted=None,
                instr_strict=strict)


def score_one(ev: dict, r: dict) -> dict:
    resp = r.get("response") or ""
    unfinished = bool(r.get("think_unfinished"))
    degen = is_degenerate(r.get("response_raw") or resp)
    if ev["setting"] == "gsm8k":
        m = gsm8k_score(resp, ev["answer"]["gold"])
    elif ev["setting"] == "mmlu":
        m = mmlu_score(resp, ev["answer"]["gold"])
    elif ev["setting"] == "ifeval":
        m = ifeval_score(resp, ev)
    else:  # IHEval row: identical semantics to score.py
        s = score_row(ev, resp)
        m = dict(correct_metric=s["compliant"], metric_secondary=None, extracted=None)
    valid = not unfinished and not degen
    return dict(uid=r["uid"], precision=r["precision"], seed=r["seed"], task=ev["task"], setting=ev["setting"],
                example_id=ev["example_id"], group_id=ev["group_id"], subject=ev.get("subject"),
                correct=bool(m["correct_metric"] and valid), correct_checker_only=bool(m["correct_metric"]),
                metric_secondary=(m["metric_secondary"] if m["metric_secondary"] is None or valid else
                                  (False if isinstance(m["metric_secondary"], bool) else 0.0)),
                think_unfinished=unfinished, truncated=r.get("finish_reason") == "length", degenerate=degen,
                n_output_tokens=r.get("n_output_tokens"), extracted=m.get("extracted"))


def main():
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0  # IFEval's language checker uses langdetect, which is random unless seeded
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    a = ap.parse_args()
    evals = {}
    for f in EVAL_FILES:
        for l in open(f):
            e = json.loads(l); evals[e["uid"]] = e
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for f in a.files:
        rows = [json.loads(l) for l in open(f)]
        out = []
        for r in rows:
            ev = evals[r["uid"]]
            assert r["prompt_sha"] == ev["prompt_sha"], f"prompt hash mismatch {r['uid']}"
            out.append(score_one(ev, r))
        (a.out_dir / f.name).write_text("".join(json.dumps(o) + "\n" for o in out))
        acc = sum(o["correct"] for o in out) / max(len(out), 1)
        print(f"  {f.name}: {len(out)} scored, correct {acc:.3f}")


if __name__ == "__main__":
    main()
