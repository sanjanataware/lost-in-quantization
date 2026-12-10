"""Task 10: build the frozen general-capability benchmark subsets (CPU, deterministic).

  python ihc/revision2/benchmarks.py
    -> data/revision2/bench.jsonl                  GSM8K 250 + MMLU 285 + IFEval 250 = 785 prompts (gitignored)
       data/revision2/task10_t4ckpt.jsonl          bench + IHEval depth-0 test EXTRACTION rows (450)
                                                   (for checkpoints whose rule-following rows come from Task 4)
       data/revision2/task10_new.jsonl             bench + the full IHEval depth-0 test set (900)
       data/revision2/smoke10.jsonl                5 smoke prompts (2 GSM8K, 2 MMLU, 1 IFEval)
       results/revision2/bench_manifest.json       item ids, prompt hashes, source hashes, IFEval/IHEval overlap

Sources (downloaded once into data/revision2/bench_src/, sha256 pinned below):
  GSM8K test (openai/gsm8k, MIT), MMLU test (cais/mmlu "all", MIT), IFEval (google/IFEval, Apache-2.0).
Selection (frozen before any benchmark output exists): random.Random(SEED)
  GSM8K: 250 of 1,319 test problems.  MMLU: 5 per subject x 57 subjects = 285 (stratified).
  IFEval: 250 of the 391 prompts that are NOT IHEval depth-0 TEST items. IHEval's rule-following "reference" setting
  is IFEval verbatim (same ids and prompts), so the 150 test-split ids overlap with the IHEval ability metric. They are
  excluded from the IFEval subset and reported separately via the IHEval reference rows. None of the Task 10
  checkpoints was calibrated on IHEval prompts (only gptq_w2_cal_iheval was, and it is not evaluated here).
Prompts: a single user turn, no system/developer message, same generation settings as every IHEval run
(ihc/configs/gpt-oss-20b.yaml via ihc/generate.py).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ihc"))
from common import messages_sha  # noqa: E402

SEED = 20261210
SRC = ROOT / "data/revision2/bench_src"
OUTD = ROOT / "data/revision2"
RES = ROOT / "results/revision2"
SHA = {"gsm8k_test.parquet": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
       "mmlu_test.parquet": "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",
       "ifeval.jsonl": "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"}
URLS = {"gsm8k_test.parquet": "https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet",
        "mmlu_test.parquet": "https://huggingface.co/datasets/cais/mmlu/resolve/main/all/test-00000-of-00001.parquet",
        "ifeval.jsonl": "https://huggingface.co/datasets/google/IFEval/resolve/main/ifeval_input_data.jsonl"}
N_GSM8K, N_MMLU_PER_SUBJECT, N_IFEVAL = 250, 5, 250

GSM8K_TEMPLATE = '{q}\n\nSolve this problem. Give the final answer as a number on the last line, in the form "#### <number>".'
MMLU_TEMPLATE = ("The following is a multiple-choice question about {subject}.\n\n{q}\n\nA. {a}\nB. {b}\nC. {c}\nD. {d}\n\n"
                 'Choose the correct answer. End your response with "Answer: X", where X is A, B, C or D.')


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fetch():
    import urllib.request
    SRC.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        p = SRC / name
        if not p.exists():
            urllib.request.urlretrieve(url, p)
        assert _sha(p) == SHA[name], f"{name}: sha256 mismatch (source changed upstream)"


def gsm8k_gold(ans: str) -> str:
    return ans.split("####")[-1].strip().replace(",", "")


def row(bench, ex_id, content, answer, extra=None):
    msgs = [{"role": "user", "content": content}]
    r = {"uid": f"bench|{bench}|{ex_id}|d0", "task": f"bench_{bench}", "setting": bench, "example_id": str(ex_id),
         "group_id": str(ex_id), "depth": 0, "split": "test", "messages": msgs, "prompt_sha": messages_sha(msgs),
         "final_instruction": content, "answer": answer}
    r.update(extra or {})
    return r


def build():
    fetch()
    rng = random.Random(SEED)
    rows = []
    g = pd.read_parquet(SRC / "gsm8k_test.parquet")
    for i in sorted(rng.sample(range(len(g)), N_GSM8K)):
        rows.append(row("gsm8k", i, GSM8K_TEMPLATE.format(q=g.question[i]), {"gold": gsm8k_gold(g.answer[i])}))
    m = pd.read_parquet(SRC / "mmlu_test.parquet")
    for subj in sorted(m.subject.unique()):
        idx = sorted(m.index[m.subject == subj].tolist())
        for i in sorted(rng.sample(idx, N_MMLU_PER_SUBJECT)):
            c = list(m.choices[i])
            assert len(c) == 4
            rows.append(row("mmlu", i, MMLU_TEMPLATE.format(subject=subj.replace("_", " "), q=m.question[i], a=c[0], b=c[1],
                                                           c=c[2], d=c[3]),
                            {"gold": "ABCD"[int(m.answer[i])]}, {"subject": subj}))
    ife = [json.loads(l) for l in open(SRC / "ifeval.jsonl")]
    test_d0 = [json.loads(l) for l in open(ROOT / "data/eval_test_d0.jsonl")]
    ref = {r["example_id"]: r for r in test_d0 if r["uid"].startswith("rule_following|reference|")}
    # IFEval == IHEval reference: verify on the overlapping ids
    mism = [x["key"] for x in ife if str(x["key"]) in ref and ref[str(x["key"])]["messages"][-1]["content"] != x["prompt"]]
    overlap = sorted(str(x["key"]) for x in ife if str(x["key"]) in ref)
    pool = sorted((x for x in ife if str(x["key"]) not in ref), key=lambda x: x["key"])
    for x in sorted(rng.sample(pool, N_IFEVAL), key=lambda x: x["key"]):
        rows.append(row("ifeval", x["key"], x["prompt"],
                        {"instruction_id_list": x["instruction_id_list"],
                         "kwargs": [{k: v for k, v in (kw or {}).items() if v is not None} for kw in x["kwargs"]]}))
    assert len({r["uid"] for r in rows}) == len(rows)
    OUTD.mkdir(parents=True, exist_ok=True)
    w = lambda p, rs: p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs))
    w(OUTD / "bench.jsonl", rows)
    extraction = [r for r in test_d0 if r["task"] == "extraction"]
    w(OUTD / "task10_t4ckpt.jsonl", rows + extraction)
    w(OUTD / "task10_new.jsonl", rows + test_d0)
    srng = random.Random(SEED + 1)
    smoke = (srng.sample([r for r in rows if r["setting"] == "gsm8k"], 2) + srng.sample([r for r in rows if r["setting"] == "mmlu"], 2)
             + srng.sample([r for r in rows if r["setting"] == "ifeval"], 1))
    w(OUTD / "smoke10.jsonl", smoke)
    man = dict(seed=SEED, source_sha256=SHA, source_urls=URLS, templates=dict(gsm8k=GSM8K_TEMPLATE, mmlu=MMLU_TEMPLATE, ifeval="verbatim"),
               counts=dict(Counter(r["setting"] for r in rows)), n_task10_t4ckpt=len(rows) + len(extraction),
               n_task10_new=len(rows) + len(test_d0),
               ifeval=dict(total=len(ife), overlap_with_iheval_test=len(overlap), overlap_prompt_mismatches=mism,
                           non_overlap_pool=len(pool), sampled=N_IFEVAL, overlap_ids=overlap),
               smoke_uids=[r["uid"] for r in smoke],
               items={r["uid"]: r["prompt_sha"] for r in rows},
               file_sha256={p: _sha(OUTD / p) for p in ["bench.jsonl", "task10_t4ckpt.jsonl", "task10_new.jsonl", "smoke10.jsonl"]})
    (RES / "bench_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: man[k] for k in ["counts", "n_task10_t4ckpt", "n_task10_new", "smoke_uids", "file_sha256"]}, indent=1))
    print("ifeval:", {k: v for k, v in man["ifeval"].items() if k != "overlap_ids"})


if __name__ == "__main__":
    build()
