"""Revision-2 generation on Modal: isolated from the published pipeline.

  # smoke test (native weights from HF; no project volumes needed)
  modal run ihc/revision2/modal_gen.py --precision native --seeds 0 --input smoke.jsonl --subdir smoke
  # full Task 4 runs (need the ORIGINAL checkpoints; mounts ihc-checkpoints READ-ONLY):
  IHC_R2_CKPTS=1 modal run --detach ihc/revision2/modal_gen.py --precision bf16 --seeds 0,1,2,3,4,5,6,7 --input controls_new.jsonl --subdir task4

App `ihc-revision2-generate`; responses go to volume `ihc-revision2-responses` (created if missing); HF cache
`ihc-revision2-hf-cache`. The published app `ihc-generate` and volumes `ihc-responses` / `ihc-checkpoints` are never
written. Reuses ihc/generate.py unchanged (same template rendering, date pin, per-request seed = hash(run seed, uid),
resumable, refuses to mix runs). Only data/revision2/<input> is shipped into the image.
Fetch:  modal volume get ihc-revision2-responses /<subdir> responses_revision2/
"""
from __future__ import annotations

import os
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
# in the container this module sits at /root/modal_gen.py (no parents[2]); local paths are only used locally
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
USE_CKPTS = os.environ.get("IHC_R2_CKPTS") == "1"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.10.2", "transformers==4.56.2", "pyyaml")
    .env({"HF_HOME": "/cache/hf", "VLLM_LOGGING_LEVEL": "WARNING"})
    .add_local_dir(ROOT / "ihc", "/app/ihc", ignore=["tests", "__pycache__", "revision2/tests"])
    .add_local_dir(ROOT / "data" / "revision2", "/app/data/revision2", ignore=["*.md"])
)
app = modal.App("ihc-revision2-generate", image=image)
hf_cache = modal.Volume.from_name("ihc-revision2-hf-cache", create_if_missing=True)
responses = modal.Volume.from_name("ihc-revision2-responses", create_if_missing=True)
VOLS = {"/cache": hf_cache, "/out": responses}
if USE_CKPTS:
    VOLS["/ckpt"] = modal.Volume.from_name("ihc-checkpoints").read_only()


@app.function(gpu="H100", timeout=12 * 60 * 60, volumes=VOLS)
def generate(precision: str, seed: int, input: str, subdir: str, config: str = "gpt-oss-20b.yaml") -> dict:
    import subprocess
    import time

    t0 = time.time()
    responses.reload()
    out = f"/out/{subdir}"
    cmd = ["python", "/app/ihc/generate.py", "--precision", precision, "--seed", str(seed),
           "--input", f"/app/data/revision2/{input}", "--out-dir", out, "--config", f"/app/ihc/configs/{config}"]
    print(" ".join(cmd), flush=True)
    try:
        subprocess.run(cmd, check=True, cwd="/app/ihc")
    finally:
        responses.commit(); hf_cache.commit()
    return dict(precision=precision, seed=seed, subdir=subdir, seconds_in_function=round(time.time() - t0, 1))


@app.local_entrypoint()
def main(precision: str, seeds: str, input: str, subdir: str):
    import json
    for r in generate.starmap([(precision, int(s), input, subdir) for s in seeds.split(",")]):
        print(json.dumps(r))
