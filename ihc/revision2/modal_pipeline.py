"""Revision-2 detached pipeline: rebuild checkpoints, then generate, orchestrated entirely on Modal.

  modal run ihc/revision2/modal_pipeline.py --selftest-only         # CPU only: imports + volume wiring
  modal run --detach ihc/revision2/modal_pipeline.py --stage task4  # safe to close the laptop afterwards

The orchestrator runs in a Modal container, so once launched with --detach nothing depends on this machine.
Progress is appended to /task4/_status.log on the volume `ihc-revision2-responses`:
  modal volume get ihc-revision2-responses /task4/_status.log -

Checkpoints are rebuilt with the PUBLISHED build functions in ihc/quantize_oss_modal.py, called unmodified
(through their undecorated bodies). Only their two module-level volume handles are rebound, inside the container, to
the new volumes `ihc-revision2-checkpoints` and `ihc-revision2-hf-cache`. Paths stay /ckpt/gpt-oss-20b-..., so
ihc/configs/gpt-oss-20b.yaml resolves unchanged. Generation is ihc/generate.py, unchanged (as in modal_gen.py).
Every step is idempotent: builds skip checkpoints that already have ihc_quant_meta.json, and generate.py resumes or
refuses to mix runs. A relaunch therefore continues where a failed run stopped.
"""
from __future__ import annotations

import sys
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
for p in ("/app/ihc", str(ROOT / "ihc")):
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)
import quantize_oss_modal as qom  # noqa: E402  (module import is side-effect free: lazy image/volume handles)

IGN = ["tests", "__pycache__", "revision2/tests", "*.pyc"]
quant_image = qom.image.add_local_dir(ROOT / "ihc", "/app/ihc", ignore=IGN)
gen_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.10.2", "transformers==4.56.2", "pyyaml")
    .env({"HF_HOME": "/cache/hf", "VLLM_LOGGING_LEVEL": "WARNING"})
    .add_local_dir(ROOT / "ihc", "/app/ihc", ignore=IGN)
    .add_local_dir(ROOT / "data" / "revision2", "/app/data/revision2", ignore=["*.md", "bench_src"])
)
orch_image = modal.Image.debian_slim(python_version="3.11").add_local_dir(ROOT / "ihc", "/app/ihc", ignore=IGN)

app = modal.App("ihc-revision2-pipeline")
ckpts = modal.Volume.from_name("ihc-revision2-checkpoints", create_if_missing=True)
hf_cache = modal.Volume.from_name("ihc-revision2-hf-cache", create_if_missing=True)
responses = modal.Volume.from_name("ihc-revision2-responses", create_if_missing=True)
QVOLS = {"/cache": hf_cache, "/ckpt": ckpts}

# Task 4 (REVISION2_PLAN.md §4.3; §4.7 reuse gate FAILED because the checkpoints are rebuilt, so A and B are
# regenerated together with the new conditions: input = controls_all.jsonl for every precision and seed)
TASK4 = dict(input="controls_all.jsonl", subdir="task4",
             runs={"bf16": list(range(8)), "rtn_w2": [0, 1], "gptq_w2": [0, 1], "gptq_w2_cal_c4nl": [0, 1]})
BUILDS = {"bf16": ("rtn", dict(bits_list=[0])), "rtn_w2": ("rtn", dict(bits_list=[2])),
          "gptq_w2": ("gptq", dict(bits=2, calib="c4")), "gptq_w2_cal_c4nl": ("gptq", dict(bits=2, calib="c4nl"))}


def _rebind():
    qom.ckpts, qom.hf_cache = ckpts, hf_cache


def _body(fn):
    """The undecorated published function (inside containers Modal wraps _raw_f_ once more)."""
    import inspect
    f = inspect.unwrap(fn._raw_f_)
    while "ckpts" not in getattr(f, "__globals__", {}) and getattr(f, "__wrapped__", None):
        f = f.__wrapped__
    assert f.__globals__.get("__name__") == "quantize_oss_modal", (f, f.__globals__.get("__name__"))
    return f


@app.function(image=quant_image, gpu="H100", memory=160 * 1024, timeout=4 * 60 * 60, volumes=QVOLS)
def build_rtn(bits_list: list[int]) -> list[dict]:
    _rebind()
    return _body(qom.build)(bits_list, 32)


@app.function(image=quant_image, gpu="H100", memory=160 * 1024, timeout=6 * 60 * 60, volumes=QVOLS)
def build_gptq(bits: int, calib: str) -> dict:
    _rebind()
    return _body(qom.build_gptq)(bits, 32, calib=calib)


@app.function(image=gen_image, gpu="H100", timeout=12 * 60 * 60, retries=modal.Retries(max_retries=2),
              volumes={"/cache": hf_cache, "/out": responses, "/ckpt": ckpts.read_only()})
def generate(precision: str, seed: int, input: str, subdir: str) -> dict:
    import subprocess
    import time

    t0 = time.time()
    responses.reload()
    cmd = ["python", "/app/ihc/generate.py", "--precision", precision, "--seed", str(seed),
           "--input", f"/app/data/revision2/{input}", "--out-dir", f"/out/{subdir}",
           "--config", "/app/ihc/configs/gpt-oss-20b.yaml"]
    try:
        subprocess.run(cmd, check=True, cwd="/app/ihc")
    finally:
        responses.commit()
        hf_cache.commit()
    return dict(precision=precision, seed=seed, minutes=round((time.time() - t0) / 60, 1))


@app.function(image=orch_image, timeout=24 * 60 * 60, volumes={"/out": responses})
def orchestrate(stage: str = "task4") -> dict:
    import json
    import os
    import time

    assert stage == "task4", stage
    cfg = TASK4
    os.makedirs(f"/out/{cfg['subdir']}", exist_ok=True)
    status_path = f"/out/{cfg['subdir']}/_status.log"

    def log(msg):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
        print(line, flush=True)
        with open(status_path, "a") as f:
            f.write(line + "\n")
        responses.commit()

    log(f"start stage={stage} runs={cfg['runs']}")
    builds = {}
    for prec, (kind, kw) in BUILDS.items():
        builds[prec] = build_rtn.spawn(**kw) if kind == "rtn" else build_gptq.spawn(**kw)
        log(f"build spawned {prec} ({kind} {kw})")
    gens, failed = [], []
    for prec, call in builds.items():  # expected finish order: bf16, rtn_w2, gptq_w2, gptq_w2_cal_c4nl
        try:
            meta = call.get()
            meta = meta[0] if isinstance(meta, list) else meta
            log(f"build done {prec}: rel_err_median={meta.get('weight_rel_err_vs_native', {}).get('median')} "
                f"minutes={meta.get('minutes')}")
        except Exception as e:  # noqa: BLE001
            log(f"BUILD FAILED {prec}: {type(e).__name__}: {e}"); failed.append(f"build {prec}"); continue
        for s in cfg["runs"][prec]:
            gens.append((prec, s, generate.spawn(prec, s, cfg["input"], cfg["subdir"])))
        log(f"generation spawned {prec} seeds {cfg['runs'][prec]}")
    for prec, s, call in gens:
        try:
            log(f"generation done {json.dumps(call.get())}")
        except Exception as e:  # noqa: BLE001
            log(f"GENERATION FAILED {prec} s{s}: {type(e).__name__}: {e}"); failed.append(f"gen {prec} s{s}")
    log(f"FINISHED stage={stage} failed={failed}")
    return dict(failed=failed)


@app.function(image=quant_image, timeout=600, volumes=QVOLS)
def selftest() -> dict:
    import os
    _rebind()
    f, g = _body(qom.build), _body(qom.build_gptq)
    assert f.__globals__["ckpts"] is ckpts and g.__globals__["hf_cache"] is hf_cache  # published bodies commit to NEW volumes
    os.makedirs("/ckpt/_selftest", exist_ok=True)
    open("/ckpt/_selftest/ok", "w").write("ok"); ckpts.commit()
    import torch, transformers  # noqa: E401
    return dict(ok=True, torch=str(torch.__version__), transformers=str(transformers.__version__),
                ckpt_listing=sorted(os.listdir("/ckpt")))


@app.local_entrypoint()
def main(stage: str = "task4", selftest_only: bool = False, smoke10: bool = False):
    if selftest_only:
        print(selftest.remote()); return
    if smoke10:  # Task 10 smoke test (plan §8.6): bf16, seed 0, 5 prompts
        print(generate.remote("bf16", 0, "smoke10.jsonl", "smoke10")); return
    print(orchestrate.remote(stage))  # blocking; with --detach it keeps running if this client disconnects
