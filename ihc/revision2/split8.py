"""Task 8: deterministic pilot / confirmatory split of the IHEval depth-0 test set, at the example-group level.

  python ihc/revision2/split8.py   # -> results/revision2/task8_split.json (uids only), data/revision2/task8_pilot.jsonl

Committed BEFORE any Task 8 evaluation (REVISION2_PLAN.md §10). Groups never straddle the split, so pilot-based choices
(model screening, grid selection) cannot leak into the confirmatory items.

The 300 depth-0 groups come in three shapes:
  rule_following  150 groups x (aligned, conflict, reference)
  extraction       50 groups x (3 aligned, 1 conflict, 3 reference)
  extraction      100 groups x (1 conflict)
Pilot (seeded draw, default_rng(0) over sorted group ids, per shape): 17 rule_following groups (51 items),
6 full extraction groups (42 items) and 11 conflict-only extraction groups (11 items) = 104 items, with 34 conflict and
70 non-conflict items and every task x setting cell represented. Everything else is confirmatory (796 items).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D0 = ROOT / "data/eval_test_d0.jsonl"
OUT_JSON = ROOT / "results/revision2/task8_split.json"
PILOT_JSONL = ROOT / "data/revision2/task8_pilot.jsonl"  # gitignored: IHEval prompt text
N_PILOT = {"rule_following": 17, "extraction_full": 6, "extraction_conflict_only": 11}


def shape(task, settings):
    if task == "rule_following":
        return "rule_following"
    return "extraction_conflict_only" if set(settings) == {"conflict"} else "extraction_full"


def make_split(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["task"], r["group_id"])].append(r)
    by_shape = defaultdict(list)
    for (task, gid), rs in groups.items():
        by_shape[shape(task, [r["setting"] for r in rs])].append((task, gid))
    rng = np.random.default_rng(0)
    pilot_groups = set()
    for sh in sorted(N_PILOT):
        keys = sorted(by_shape[sh])
        pick = rng.choice(len(keys), N_PILOT[sh], replace=False)
        pilot_groups |= {keys[i] for i in sorted(pick)}
    pilot = sorted(r["uid"] for k in pilot_groups for r in groups[k])
    conf = sorted(r["uid"] for k, rs in groups.items() if k not in pilot_groups for r in rs)
    return pilot, conf, sorted(f"{t}|{g}" for t, g in pilot_groups)


def main():
    rows = [json.loads(l) for l in open(D0)]
    pilot, conf, pg = make_split(rows)
    assert not set(pilot) & set(conf) and len(pilot) + len(conf) == len(rows) == 900
    OUT_JSON.write_text(json.dumps(dict(seed=0, n_pilot=len(pilot), n_confirmatory=len(conf), pilot_groups=pg,
                                        pilot_uids=pilot, confirmatory_uids=conf), indent=1) + "\n")
    PILOT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    keep = set(pilot)
    with open(PILOT_JSONL, "w") as f:
        for r in rows:
            if r["uid"] in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    c = Counter((r["task"], r["setting"]) for r in rows if r["uid"] in keep)
    print(f"pilot {len(pilot)} items / confirmatory {len(conf)}; pilot cells: {dict(sorted(c.items()))}")


if __name__ == "__main__":
    main()
