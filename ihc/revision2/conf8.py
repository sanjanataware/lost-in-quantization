"""Task 8 stage 3: build and check the confirmatory input file (REVISION2_PLAN.md §10.8). Run only AFTER the §10.8
amendment commit; this is the first time confirmatory prompts are materialised for generation.

  python ihc/revision2/conf8.py   # -> data/revision2/task8_confirmatory.jsonl (gitignored: IHEval prompt text)

CPU checks (in place of a GPU smoke test, which would generate on confirmatory items): the uids equal the committed
confirmatory set exactly (796), are disjoint from the pilot, every row is the unchanged eval_test_d0.jsonl row, and
every prompt_sha equals messages_sha(messages). Prints a sha256 of the file; no prompt text is printed.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ihc"))
from common import messages_sha  # noqa: E402

D0 = ROOT / "data/eval_test_d0.jsonl"
SPLIT = ROOT / "results/revision2/task8_split.json"
OUT = ROOT / "data/revision2/task8_confirmatory.jsonl"


def main():
    split = json.loads(SPLIT.read_text())
    conf, pilot = set(split["confirmatory_uids"]), set(split["pilot_uids"])
    lines = [l for l in open(D0, encoding="utf-8")]
    keep = [l for l in lines if json.loads(l)["uid"] in conf]
    rows = [json.loads(l) for l in keep]
    uids = [r["uid"] for r in rows]
    assert len(uids) == len(set(uids)) == len(conf) == 796, len(uids)
    assert set(uids) == conf and not set(uids) & pilot
    assert all(r["prompt_sha"] == messages_sha(r["messages"]) for r in rows)
    OUT.write_text("".join(keep), encoding="utf-8")  # the d0 lines byte-for-byte, in d0 order
    from collections import Counter
    c = Counter((r["task"], r["setting"]) for r in rows)
    print(f"confirmatory {len(rows)} items; cells {dict(sorted(c.items()))}; "
          f"sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
