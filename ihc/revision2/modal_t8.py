"""Task 8 generation on Modal (REVISION2_PLAN.md §10): candidate models, native BF16 from Hugging Face.

  modal run ihc/revision2/modal_t8.py --smoke                       # 5 pilot prompts x seed 0 x each candidate
  modal run --detach ... is NOT used for full runs: deploy, then spawn `screen` (see launch line in PROGRESS.md)

Generation is ihc/generate.py, unchanged, with the per-model configs in ihc/revision2/configs/. The existing Modal secret
`huggingface` is attached (read only; no credentials are created) because Llama-3.1 is gated. Outputs go to NEW subdirs
of `ihc-revision2-responses` (/task8_smoke, /task8_screen); generate.py resumes by uid and refuses to mix runs.
"""
from __future__ import annotations

from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
IGN = ["tests", "__pycache__", "revision2/tests", "*.pyc"]
gen_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.10.2", "transformers==4.56.2", "pyyaml")
    .env({"HF_HOME": "/cache/hf", "VLLM_LOGGING_LEVEL": "WARNING"})
    .add_local_dir(ROOT / "ihc", "/app/ihc", ignore=IGN)
    .add_local_dir(ROOT / "data" / "revision2", "/app/data/revision2", ignore=["*.md", "bench_src"])
)
app = modal.App("ihc-revision2-t8", image=gen_image)
hf_cache = modal.Volume.from_name("ihc-revision2-hf-cache")
responses = modal.Volume.from_name("ihc-revision2-responses")
CANDIDATES = ["qwen3-8b", "llama-3.1-8b-instruct"]  # gemma-2-9b-it excluded: no system role (§10.1)


@app.function(gpu="H100", timeout=4 * 60 * 60, secrets=[modal.Secret.from_name("huggingface")],
              volumes={"/cache": hf_cache, "/out": responses})
def generate(config: str, precision: str, seeds: list[int], input: str, subdir: str, limit: int = 0) -> dict:
    import subprocess
    import time

    t0 = time.time()
    responses.reload()
    try:
        for s in seeds:
            cmd = ["python", "/app/ihc/generate.py", "--precision", precision, "--seed", str(s),
                   "--input", f"/app/data/revision2/{input}", "--out-dir", f"/out/{subdir}",
                   "--config", f"/app/ihc/revision2/configs/{config}.yaml"]
            if limit:
                cmd += ["--limit", str(limit)]
            subprocess.run(cmd, check=True, cwd="/app/ihc")
            responses.commit()
    finally:
        responses.commit()
        hf_cache.commit()
    return dict(config=config, precision=precision, seeds=seeds, minutes=round((time.time() - t0) / 60, 1))


@app.function(timeout=8 * 60 * 60)
def screen(seeds: list[int] = [0, 1]) -> list:  # noqa: B006
    """Stage 1 (needs approval): every candidate, native BF16, the 104-item pilot, seeds 0-1, in parallel."""
    calls = [generate.spawn(c, "bf16", seeds, "task8_pilot.jsonl", "task8_screen") for c in CANDIDATES]
    out = []
    for c in calls:
        try:
            out.append(c.get())
        except Exception as e:  # noqa: BLE001
            out.append(dict(error=f"{type(e).__name__}: {e}"))
    return out


@app.local_entrypoint()
def main(smoke: bool = False):
    if not smoke:
        raise SystemExit("full runs are spawned on the deployed app after approval")
    for r in generate.starmap([(c, "bf16", [0], "task8_pilot.jsonl", "task8_smoke", 5) for c in CANDIDATES],
                              return_exceptions=True):
        print(r)
