"""Task 3: teacher-forced KL(P_bf16 || P_q) on Modal (REVISION2_PLAN.md §9 design freeze).

  modal run ihc/revision2/modal_kl.py --smoke                 # 5 uids: bf16-vs-bf16 + rtn_w2 (smoke test)
  modal deploy ihc/revision2/modal_kl.py && python -c "import modal; print(modal.Function.from_name(
      'ihc-revision2-kl', 'kl_run').spawn(['bf16','rtn_w2','gptq_w2','gptq_w2_cal_c4nl','blockap_w2_cal_c4nl']).object_id)"

One container with two H100s: BF16 stays on cuda:0, each comparison checkpoint is loaded in turn on cuda:1 (two dense
~42 GB models do not fit on one GPU, and caching full-vocab BF16 log-probs would take ~300 GB). Checkpoints are mounted
READ-ONLY from `ihc-revision2-checkpoints`; inputs are the BF16 seed-0 responses already on `ihc-revision2-responses`
(/task4 and /task10); outputs go to the new subdir /task3 (uid-level numbers only, no text). A precision whose output
file already has every uid is skipped, so a relaunch never overwrites finished work.
"""
from __future__ import annotations

import sys
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
for p in ("/app/ihc", "/app/ihc/revision2", str(ROOT / "ihc"), str(ROOT / "ihc" / "revision2")):
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)
import quantize_oss_modal as qom  # noqa: E402

IGN = ["tests", "__pycache__", "revision2/tests", "*.pyc"]
image = (qom.image  # pyyaml ships with transformers
         .add_local_file(ROOT / "data" / "eval_test_d0.jsonl", "/app/data/eval_test_d0.jsonl")
         .add_local_dir(ROOT / "ihc", "/app/ihc", ignore=IGN))
app = modal.App("ihc-revision2-kl", image=image)
ckpts = modal.Volume.from_name("ihc-revision2-checkpoints")
hf_cache = modal.Volume.from_name("ihc-revision2-hf-cache")
responses = modal.Volume.from_name("ihc-revision2-responses")

CKDIR = {"bf16": "gpt-oss-20b-bf16", "rtn_w2": "gpt-oss-20b-rtn-w2-g32", "gptq_w2": "gpt-oss-20b-gptq-w2-g32",
         "gptq_w2_cal_c4nl": "gpt-oss-20b-gptq-w2-g32-cal-c4nl",
         "blockap_w2_cal_c4nl": "gpt-oss-20b-blockap-w2-g32-cal-c4nl"}
TIER1 = ["bf16", "rtn_w2", "gptq_w2", "gptq_w2_cal_c4nl", "blockap_w2_cal_c4nl"]


@app.function(gpu="H100:2", memory=200 * 1024, timeout=6 * 60 * 60,
              volumes={"/cache": hf_cache, "/ckpt": ckpts.read_only(), "/out": responses})
def kl_run(precisions: list[str], limit: int = 0, subdir: str = "task3") -> dict:
    import json
    import os
    import time

    import torch
    import yaml
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import kl

    t0 = time.time()
    responses.reload()
    dec = yaml.safe_load(open("/app/ihc/configs/gpt-oss-20b.yaml"))["decoding"]
    tok = AutoTokenizer.from_pretrained(qom.BASE)
    sp = kl.special_ids(tok)
    items = kl.load_items("/app/data/eval_test_d0.jsonl",
                          ["/out/task4/gpt-oss-20b__bf16__s0.jsonl", "/out/task10/gpt-oss-20b__bf16__s0.jsonl"])
    if limit:  # smoke: a fixed, deterministic subset (sorted uids, evenly spaced)
        step = len(items) // limit
        items = items[::step][:limit]
    seqs = []
    for ev, r in items:
        s = kl.build_sequence(tok, ev, r, dec)
        s["masks"] = kl.token_masks(s["ids"], s["n_prompt"], sp, tok.decode)
        s["uid"] = ev["uid"]
        seqs.append(s)
    os.makedirs(f"/out/{subdir}", exist_ok=True)

    def load(prec, dev):
        return AutoModelForCausalLM.from_pretrained(f"/ckpt/{CKDIR[prec]}", dtype=torch.bfloat16,
                                                    device_map={"": dev}).eval()

    ref = load("bf16", "cuda:0")
    timing = {"setup_min": round((time.time() - t0) / 60, 2)}
    for prec in precisions:
        fp = f"/out/{subdir}/kl__{prec}.jsonl"
        if os.path.exists(fp) and sum(1 for _ in open(fp)) >= len(seqs):
            print("complete already", prec, flush=True); continue
        t1 = time.time()
        q = load(prec, "cuda:1")
        rows = []
        with torch.no_grad():
            for s in seqs:
                x = torch.tensor([s["ids"]])
                lp = ref(input_ids=x.to("cuda:0"), use_cache=False).logits[0, :-1]
                lq = q(input_ids=x.to("cuda:1"), use_cache=False).logits[0, :-1].to("cuda:0")
                k = kl.kl_rows(lp, lq, xp=kl.TORCH).cpu().tolist()
                del lp, lq
                rows.append(dict(uid=s["uid"], precision=prec, n_tokens=len(s["ids"]), n_prompt=s["n_prompt"],
                                 retok_diff=s["retok_diff"], **kl.summarize(k, s["masks"])))
        with open(fp + ".tmp", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        os.replace(fp + ".tmp", fp)
        responses.commit()
        timing[prec] = round((time.time() - t1) / 60, 2)
        print(prec, timing[prec], "min", flush=True)
        del q; torch.cuda.empty_cache()
    timing["total_min"] = round((time.time() - t0) / 60, 2)
    return timing


@app.local_entrypoint()
def main(smoke: bool = False):
    if smoke:  # plan: 5 uids, bf16-vs-bf16 numerical check + rtn_w2, written to a separate smoke subdir
        print(kl_run.remote(["bf16", "rtn_w2"], limit=5, subdir="task3_smoke"))
    else:
        raise SystemExit("full runs are spawned on the deployed app after approval (see module docstring)")
