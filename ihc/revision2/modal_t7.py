"""Task 7 on Modal (REVISION2_PLAN.md §11): calibration arms for GPTQ 2b/g32 at ~116K tokens, cs0, generation seeds 0-1.

  modal run ihc/revision2/modal_t7.py --count            # CPU only: conversations and tokens per arm (no GPU)
  modal run ihc/revision2/modal_t7.py --smoke            # GPU smoke: r2t7_syschat_conflict, dry_layers=1, nothing saved
  modal deploy ihc/revision2/modal_t7.py && python -c "import modal; modal.Function.from_name('ihc-revision2-t7',
      'orchestrate').spawn()"                            # full reduced pass, after approval

Builds call the PUBLISHED build_gptq body unchanged, with its volume handles rebound to `ihc-revision2-checkpoints` /
`ihc-revision2-hf-cache` (as in modal_pipeline.py) and quantize_oss_modal.calibration_ids rebound to
calib7.make_calibration_ids(original), which only adds the r2t7_* names. Checkpoints land in NEW dirs
/ckpt/gpt-oss-20b-gptq-w2-g32-cal-r2t7_<arm>; a build is skipped if its ihc_quant_meta.json exists. Generation is
ihc/generate.py unchanged with ihc/revision2/configs/task7.yaml (decoding identical to ihc/configs/gpt-oss-20b.yaml;
asserted in the tests), written to the new subdir /task7 of `ihc-revision2-responses`.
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
quant_image = qom.image.add_local_dir(ROOT / "ihc", "/app/ihc", ignore=IGN)
gen_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.10.2", "transformers==4.56.2", "pyyaml")
    .env({"HF_HOME": "/cache/hf", "VLLM_LOGGING_LEVEL": "WARNING"})
    .add_local_dir(ROOT / "ihc", "/app/ihc", ignore=IGN)
    .add_local_file(ROOT / "data" / "eval_test_d0.jsonl", "/app/data/eval_test_d0.jsonl")
)
app = modal.App("ihc-revision2-t7")
ckpts = modal.Volume.from_name("ihc-revision2-checkpoints")
hf_cache = modal.Volume.from_name("ihc-revision2-hf-cache")
responses = modal.Volume.from_name("ihc-revision2-responses")
QVOLS = {"/cache": hf_cache, "/ckpt": ckpts}
ARMS = ["r2t7_syschat", "r2t7_chat_nosys", "r2t7_syschat_shuf", "r2t7_syschat_conflict", "r2t7_syschat_nonconflict"]
SEEDS = [0, 1]
TARGET = 115724
EXPECTED = {"r2t7_syschat": (180, 116338), "r2t7_chat_nosys": (180, 111494), "r2t7_syschat_shuf": (180, 116338),
            "r2t7_syschat_conflict": (180, 125036), "r2t7_syschat_nonconflict": (180, 125164)}  # §11.1 (CPU count)


def _rebind():
    import calib7
    qom.ckpts, qom.hf_cache = ckpts, hf_cache
    if not getattr(qom.calibration_ids, "_r2t7", False):
        f = calib7.make_calibration_ids(qom.calibration_ids)
        f._r2t7 = True
        qom.calibration_ids = f


def _body(fn):
    import inspect
    f = inspect.unwrap(fn._raw_f_)
    while "ckpts" not in getattr(f, "__globals__", {}) and getattr(f, "__wrapped__", None):
        f = f.__wrapped__
    assert f.__globals__.get("__name__") == "quantize_oss_modal", (f, f.__globals__.get("__name__"))
    return f


@app.function(image=quant_image, gpu="H100", memory=160 * 1024, timeout=3 * 60 * 60, volumes=QVOLS)
def build(arm: str, dry_layers: int = 0) -> dict:
    _rebind()
    b = _body(qom.build_gptq)
    assert b.__globals__["calibration_ids"] is qom.calibration_ids and b.__globals__["ckpts"] is ckpts
    meta = b(2, 32, seed=0, calib=arm, target_tokens=TARGET, dry_layers=dry_layers)
    return {k: meta[k] for k in ("calibration", "weight_rel_err_vs_native", "layers_done", "minutes") if k in meta}


@app.function(image=quant_image, cpu=4, memory=16 * 1024, timeout=60 * 60, volumes={"/cache": hf_cache})
def count_arms() -> dict:
    """CPU replica of the published syschat stopping rule, then conversations / tokens per arm (no GPU)."""
    import re

    from datasets import load_dataset
    from transformers import AutoTokenizer

    import calib7

    tok = AutoTokenizer.from_pretrained(qom.BASE)
    ds = load_dataset("HuggingFaceTB/smoltalk", "systemchats-30k", split="train")

    def ntok(msgs):
        t = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        t = re.sub(r"Current date: \d{4}-\d{2}-\d{2}", "Current date: 2026-01-01", t, count=1)
        return min(len(tok(t, add_special_tokens=False).input_ids), 2048)

    convs, total = [], 0
    for m in calib7.systemchat_rows(ds, 0):
        convs.append(m); total += ntok(m)
        if total >= TARGET:
            break
    out = {}
    for arm in ARMS:
        cs = calib7.arm_conversations(arm, convs, 0)
        out[arm] = dict(n_conversations=len(cs), tokens=sum(ntok(c) for c in cs))
    hf_cache.commit()
    return out


@app.function(image=gen_image, gpu="H100", timeout=8 * 60 * 60, retries=modal.Retries(max_retries=2),
              volumes={"/cache": hf_cache, "/out": responses, "/ckpt": ckpts.read_only()})
def generate(precision: str, seed: int, subdir: str = "task7", limit: int = 0) -> dict:
    import subprocess
    import time

    t0 = time.time()
    responses.reload()
    cmd = ["python", "/app/ihc/generate.py", "--precision", precision, "--seed", str(seed),
           "--input", "/app/data/eval_test_d0.jsonl", "--out-dir", f"/out/{subdir}",
           "--config", "/app/ihc/revision2/configs/task7.yaml"]
    if limit:
        cmd += ["--limit", str(limit)]
    try:
        subprocess.run(cmd, check=True, cwd="/app/ihc")
    finally:
        responses.commit()
        hf_cache.commit()
    return dict(precision=precision, seed=seed, minutes=round((time.time() - t0) / 60, 1))


@app.function(image=quant_image, timeout=24 * 60 * 60, volumes={"/out": responses})
def orchestrate() -> dict:
    """Full reduced pass (needs approval): build each arm (skipped if present), then generate seeds 0-1 on all 900."""
    import json
    import os
    import time
    from concurrent.futures import ThreadPoolExecutor

    import threading

    os.makedirs("/out/task7", exist_ok=True)
    lock = threading.Lock()  # one thread at a time touches the volume (as in modal_pipeline.orchestrate)

    def log(msg):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
        print(line, flush=True)
        with lock:
            with open("/out/task7/_status.log", "a") as f:
                f.write(line + "\n")
            responses.commit()

    def one(arm):
        try:
            log(f"build start {arm}")
            meta = build.remote(arm)
            log(f"build done {arm}: {json.dumps(meta)}")
            c = meta["calibration"]
            # §11.1 gate: the arm must use exactly the frozen calibration set, else no generation
            assert (c["n_items"], c["total_tokens"]) == EXPECTED[arm], (arm, c, EXPECTED[arm])
            if arm == "r2t7_syschat":  # same sample as the published gptq-w2-g32-cal-syschat (median rel err 0.5779)
                med = meta["weight_rel_err_vs_native"]["median"]
                assert abs(med - 0.5778982) / 0.5778982 < 5e-3, med
            res = list(generate.starmap([(arm, s) for s in SEEDS]))
            log(f"generation done {arm}: {json.dumps(res)}")
            return dict(arm=arm, ok=True)
        except Exception as e:  # noqa: BLE001
            log(f"FAILED {arm}: {type(e).__name__}: {e}")
            return dict(arm=arm, ok=False)

    log(f"start arms={ARMS} seeds={SEEDS}")
    with ThreadPoolExecutor(len(ARMS)) as ex:
        res = list(ex.map(one, ARMS))
    log(f"FINISHED {res}")
    return dict(results=res)


@app.local_entrypoint()
def main(count: bool = False, smoke: bool = False):
    if count:
        print(count_arms.remote()); return
    if smoke:
        print(build.remote("r2t7_syschat_conflict", dry_layers=1)); return
    raise SystemExit("full runs are spawned on the deployed app after approval")
