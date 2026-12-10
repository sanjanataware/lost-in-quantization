"""Revision-2 detached pipeline: rebuild checkpoints, then generate, orchestrated entirely on Modal.

  modal run ihc/revision2/modal_pipeline.py --selftest-only         # CPU only: imports + volume wiring
  modal deploy ihc/revision2/modal_pipeline.py && python ihc/revision2/launch_deployed.py task4 task10

The orchestrator is SPAWNED on the deployed app, so nothing depends on this machine afterwards. (`modal run --detach`
is NOT enough: a detached local entrypoint keeps only the last triggered function alive when the client disconnects,
which cancelled the first launch.)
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
orch_image = (modal.Image.debian_slim(python_version="3.11").add_local_dir(ROOT / "ihc", "/app/ihc", ignore=IGN)
              .add_local_dir(ROOT / "data" / "revision2", "/app/data/revision2", ignore=["*.md", "bench_src"]))

app = modal.App("ihc-revision2-pipeline")
ckpts = modal.Volume.from_name("ihc-revision2-checkpoints", create_if_missing=True)
hf_cache = modal.Volume.from_name("ihc-revision2-hf-cache", create_if_missing=True)
responses = modal.Volume.from_name("ihc-revision2-responses", create_if_missing=True)
QVOLS = {"/cache": hf_cache, "/ckpt": ckpts}

# Stage definitions. runs: precision -> (seeds, input file). builds: precision -> (checkpoint dir, build spec);
# a build is skipped when /ckpt/<dir>/ihc_quant_meta.json already exists.
# Task 4 (REVISION2_PLAN.md §4.3; §4.7 reuse gate FAILED because the checkpoints were rebuilt, so A and B are
# regenerated together with the new conditions: controls_all.jsonl for every precision and seed).
# Task 10 (§8.2): benchmarks + IHEval extraction for the Task 4 checkpoints, benchmarks + full IHEval d0 for the rest.
CK = {"bf16": ("gpt-oss-20b-bf16", ("rtn", dict(bits_list=[0]))),
      "rtn_w2": ("gpt-oss-20b-rtn-w2-g32", ("rtn", dict(bits_list=[2]))),
      "gptq_w2": ("gpt-oss-20b-gptq-w2-g32", ("gptq", dict(bits=2, calib="c4"))),
      "gptq_w2_cal_c4nl": ("gpt-oss-20b-gptq-w2-g32-cal-c4nl", ("gptq", dict(bits=2, calib="c4nl"))),
      "gptq_w3": ("gpt-oss-20b-gptq-w3-g32", ("gptq", dict(bits=3, calib="c4"))),
      "blockap_w2_cal_c4nl": ("gpt-oss-20b-blockap-w2-g32-cal-c4nl", ("blockap", dict(calib="c4nl"))),
      "eqat_w2_cal_syschat_asst": ("gpt-oss-20b-eqat-w2-g32-cal-syschat-asst",
                                   ("eqat", dict(calib="syschat", loss_mask="assistant", tag_suffix="-asst")))}
STAGES = {
    "task4": dict(subdir="task4", runs={"bf16": (list(range(8)), "controls_all.jsonl"),
                                        **{q: ([0, 1], "controls_all.jsonl") for q in ["rtn_w2", "gptq_w2", "gptq_w2_cal_c4nl"]}}),
    "task10": dict(subdir="task10", runs={"bf16": ([0, 1, 2, 3], "task10_t4ckpt.jsonl"),
                                          **{q: ([0, 1], "task10_t4ckpt.jsonl") for q in ["rtn_w2", "gptq_w2", "gptq_w2_cal_c4nl"]},
                                          **{q: ([0, 1], "task10_new.jsonl") for q in
                                             ["blockap_w2_cal_c4nl", "eqat_w2_cal_syschat_asst", "gptq_w3"]}}),
}
TASK4 = STAGES["task4"]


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


@app.function(image=quant_image, gpu="H100", memory=200 * 1024, timeout=20 * 60 * 60, volumes=QVOLS)
def build_eqat(calib: str, **kw) -> dict:
    _rebind()
    return _body(qom.build_eqat)(2, 32, calib=calib, **kw)


@app.function(image=quant_image, memory=200 * 1024, cpu=8, timeout=2 * 60 * 60, volumes=QVOLS)
def save_blockap(calib: str) -> dict:
    _rebind()
    return _body(qom.save_blockap_only)(2, 32, calib=calib)


def _build(kind: str, kw: dict) -> dict:
    """Runs inside the orchestrator: one (possibly two-step) build, blocking."""
    if kind == "rtn":
        return build_rtn.remote(**kw)[0]
    if kind == "gptq":
        return build_gptq.remote(**kw)
    if kind == "blockap":
        build_eqat.remote(kw["calib"], blockap_only=True)
        return save_blockap.remote(kw["calib"])
    if kind == "eqat":
        return build_eqat.remote(**kw)
    raise ValueError(kind)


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


@app.function(image=orch_image, timeout=24 * 60 * 60, volumes={"/out": responses, "/ckpt": ckpts.read_only()})
def orchestrate(stage: str = "task4") -> dict:
    import json
    import os
    import time
    from concurrent.futures import ThreadPoolExecutor

    cfg = STAGES[stage]
    os.makedirs(f"/out/{cfg['subdir']}", exist_ok=True)
    status_path = f"/out/{cfg['subdir']}/_status.log"

    import threading
    lock = threading.Lock()  # one thread at a time touches the volume (reload/commit fail while files are open)
    responses.reload()

    def log(msg):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
        print(line, flush=True)
        with lock:
            with open(status_path, "a") as f:
                f.write(line + "\n")
            responses.commit()

    log(f"start stage={stage} runs={cfg['runs']}")
    failed, gens = [], []

    def ensure_and_generate(prec):
        ckdir, (kind, kw) = CK[prec]
        with lock:
            ckpts.reload()
        if os.path.exists(f"/ckpt/{ckdir}/ihc_quant_meta.json"):
            log(f"checkpoint present {prec}")
        else:
            log(f"build start {prec} ({kind} {kw})")
            try:
                meta = _build(kind, kw)
                log(f"build done {prec}: rel_err_median={meta.get('weight_rel_err_vs_native', {}).get('median')} "
                    f"minutes={meta.get('minutes')}")
            except Exception as e:  # noqa: BLE001
                log(f"BUILD FAILED {prec}: {type(e).__name__}: {e}"); failed.append(f"build {prec}"); return []
        seeds, inp = cfg["runs"][prec]
        with open(f"/app/data/revision2/{inp}") as fh:
            n_in = sum(1 for _ in fh)
        todo = []
        for s in seeds:
            fp = f"/out/{cfg['subdir']}/gpt-oss-20b__{prec}__s{s}.jsonl"
            with lock:
                if os.path.exists(fp):
                    with open(fp) as fh:
                        n_have = sum(1 for _ in fh)
                else:
                    n_have = 0
            if n_have >= n_in:
                log(f"generation complete already {prec} s{s} ({n_have}/{n_in})")
            else:
                todo.append(s)
        calls = [(prec, s, generate.spawn(prec, s, inp, cfg["subdir"])) for s in todo]
        if todo:
            log(f"generation spawned {prec} seeds {todo} input {inp}")
        return calls

    def safe(prec):
        try:
            return ensure_and_generate(prec)
        except Exception as e:  # noqa: BLE001
            log(f"ORCHESTRATION ERROR {prec}: {type(e).__name__}: {e}"); failed.append(f"orchestrate {prec}"); return []

    with ThreadPoolExecutor(len(cfg["runs"])) as ex:
        for calls in ex.map(safe, list(cfg["runs"])):
            gens += calls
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
    for fn in (qom.build, qom.build_gptq, qom.build_eqat, qom.save_blockap_only):
        b = _body(fn)  # published bodies commit to the NEW volumes
        assert b.__globals__["ckpts"] is ckpts and b.__globals__["hf_cache"] is hf_cache, fn
    os.makedirs("/ckpt/_selftest", exist_ok=True)
    open("/ckpt/_selftest/ok", "w").write("ok"); ckpts.commit()
    import torch, transformers  # noqa: E401
    return dict(ok=True, torch=str(torch.__version__), transformers=str(transformers.__version__),
                ckpt_listing=sorted(os.listdir("/ckpt")))


@app.local_entrypoint()
def main(stage: str = "task4", selftest_only: bool = False, smoke10: bool = False, gen_only: str = ""):
    if gen_only:  # e.g. --gen-only gptq_w2_cal_c4nl (stage's seeds and input; checkpoint must already exist)
        seeds, inp = STAGES[stage]["runs"][gen_only]
        for r in generate.starmap([(gen_only, s, inp, STAGES[stage]["subdir"]) for s in seeds]):
            print(r)
        return
    if selftest_only:
        print(selftest.remote()); return
    if smoke10:  # Task 10 smoke test (plan §8.6): bf16, seed 0, 5 prompts
        print(generate.remote("bf16", 0, "smoke10.jsonl", "smoke10")); return
    print(orchestrate.remote(stage))  # blocking; with --detach it keeps running if this client disconnects
