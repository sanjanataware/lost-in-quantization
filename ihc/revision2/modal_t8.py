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
# §10.6: the added candidates (Gemma-4, Qwen3.5) need newer libraries; separate image, gpt-oss stack untouched
gen_image_new = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.34.0", "pyyaml")
    # no CUDA toolchain in the slim image: FlashInfer's sampler JIT build fails, so use vLLM's PyTorch-native sampler
    # (the same fallback the gpt-oss image uses because FlashInfer is absent there)
    .env({"HF_HOME": "/cache/hf", "VLLM_LOGGING_LEVEL": "WARNING", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_dir(ROOT / "ihc", "/app/ihc", ignore=IGN)
    .add_local_dir(ROOT / "data" / "revision2", "/app/data/revision2", ignore=["*.md", "bench_src"])
)
import sys  # noqa: E402

for _p in ("/app/ihc", str(ROOT / "ihc")):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)
import quantize_oss_modal as qom  # noqa: E402  (side-effect free; provides the torch/transformers/datasets image)

quant_image = qom.image.add_local_dir(ROOT / "ihc", "/app/ihc", ignore=IGN)
test_image = qom.image.add_local_dir(ROOT / "ihc", "/app/ihc", ignore=["__pycache__", "*.pyc"])
app = modal.App("ihc-revision2-t8", image=gen_image)
ckpts = modal.Volume.from_name("ihc-revision2-checkpoints")
hf_cache = modal.Volume.from_name("ihc-revision2-hf-cache")
responses = modal.Volume.from_name("ihc-revision2-responses")
CANDIDATES = ["qwen3-8b", "llama-3.1-8b-instruct"]  # gemma-2-9b-it excluded: no system role (§10.1)
NEW_CANDIDATES = ["gemma-4-12b-it", "qwen3.5-9b"]    # §10.6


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


@app.function(image=gen_image_new, gpu="H100", timeout=4 * 60 * 60, secrets=[modal.Secret.from_name("huggingface")],
              volumes={"/cache": hf_cache, "/out": responses})
def generate_new(config: str, precision: str, seeds: list[int], input: str, subdir: str, limit: int = 0) -> dict:
    """As `generate`, on the vLLM 0.34.0 image (§10.6); also records the library versions used."""
    import importlib.metadata as md
    r = generate.local(config, precision, seeds, input, subdir, limit)
    r["versions"] = {p: md.version(p) for p in ("vllm", "transformers", "torch")}
    return r


@app.function(timeout=8 * 60 * 60)
def screen_new(seeds: list[int] = [0, 1]) -> list:  # noqa: B006
    """§10.6 screen: the added candidates, native BF16, the 104-item pilot, seeds 0-1, in parallel."""
    calls = [generate_new.spawn(c, "bf16", seeds, "task8_pilot.jsonl", "task8_screen") for c in NEW_CANDIDATES]
    out = []
    for c in calls:
        try:
            out.append(c.get())
        except Exception as e:  # noqa: BLE001
            out.append(dict(error=f"{type(e).__name__}: {e}"))
    return out


@app.function(cpu=2, memory=4 * 1024, timeout=20 * 60, secrets=[modal.Secret.from_name("huggingface")],
              volumes={"/cache": hf_cache})
def render_check() -> dict:
    """CPU: render one pilot prompt per candidate twice and report whether the template stamps a dynamic date."""
    import json
    import sys

    import yaml
    from transformers import AutoTokenizer
    sys.path.insert(0, "/app/ihc")
    from generate import render

    rows = [json.loads(l) for l in open("/app/data/revision2/task8_pilot.jsonl")]
    row = next(r for r in rows if r["task"] == "rule_following")
    out = {}
    for c in CANDIDATES:
        cfg = yaml.safe_load(open(f"/app/ihc/revision2/configs/{c}.yaml"))
        tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
        a = render(tok, row["messages"], cfg["decoding"]["enable_thinking"], cfg["decoding"])
        b = render(tok, row["messages"], cfg["decoding"]["enable_thinking"], cfg["decoding"])
        out[c] = dict(identical=a == b, template_uses_strftime="strftime_now" in (tok.chat_template or ""),
                      head=a[:220])
    hf_cache.commit()
    return out


@app.function(image=test_image, cpu=4, memory=8 * 1024, timeout=30 * 60)
def test_quant() -> str:
    """Dense-quantizer unit tests (tiny random Llama, CPU, no downloads)."""
    import subprocess
    r = subprocess.run(["python", "/app/ihc/revision2/tests/test_quant_dense.py"], capture_output=True, text=True)
    return r.stdout[-3000:] + r.stderr[-3000:]


@app.function(image=quant_image, gpu="H100", memory=128 * 1024, timeout=4 * 60 * 60,
              secrets=[modal.Secret.from_name("huggingface")], volumes={"/cache": hf_cache, "/ckpt": ckpts})
def build_dense(config: str, method: str, bits: int, group: int, dry_layers: int = 0) -> dict:
    """Stage 2 (needs approval): quantize a candidate's native BF16 weights; NEW dir /ckpt/r2t8-<model>-<method>-w<b>-g<g>.
    GPTQ calibration = the published C4 source (qom.calibration_texts(256, seed 0), <= 2048 tokens each)."""
    import json
    import os
    import time

    import torch
    import yaml
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import quant_dense as qd

    cfg = yaml.safe_load(open(f"/app/ihc/revision2/configs/{config}.yaml"))
    base = cfg["precisions"]["bf16"]["path"]
    out = f"/ckpt/r2t8-{cfg['model_name']}-{method}-w{bits}-g{group}"
    if not dry_layers and os.path.exists(f"{out}/ihc_quant_meta.json"):
        return json.load(open(f"{out}/ihc_quant_meta.json"))
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="cuda").eval()
    calib = None
    if method == "rtn":
        stats = qd.quantize_rtn(model, bits, group)
    elif method == "gptq":
        ids = [tok(t, return_tensors="pt", truncation=True, max_length=2048).input_ids
               for t in qom.calibration_texts(256, 0)]
        calib = dict(source="c4", n_items=len(ids), total_tokens=int(sum(x.shape[1] for x in ids)), seed=0)
        stats = qd.quantize_gptq(model, ids, bits, group, dry_layers=dry_layers)
    else:
        raise ValueError(method)
    rel = sorted(s["rel_err"] for s in stats)
    meta = dict(base=base, method=method, bits=bits, group_size=group, calibration=calib,
                quantized="every nn.Linear in model.model.layers; embeddings, norms, lm_head kept BF16",
                weight_rel_err=dict(median=rel[len(rel) // 2], max=rel[-1], min=rel[0]),
                layers_done=len({s["layer"] for s in stats}), minutes=round((time.time() - t0) / 60, 1))
    if dry_layers:
        return dict(meta, dry_run=True, per_linear=stats)
    model.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(out)
    json.dump(dict(meta, per_linear=stats), open(f"{out}/ihc_quant_meta.json", "w"), indent=1)
    ckpts.commit(); hf_cache.commit()
    return meta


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
def main(smoke: bool = False, test_quant_only: bool = False, render_only: bool = False, smoke_new: bool = False):
    if smoke_new:  # §10.6 smoke: 5 pilot prompts (every task x setting incl. both conflict cells) x seed 0 x each added candidate
        for r in generate_new.starmap([(c, "bf16", [0], "task8_smoke_new.jsonl", "task8_smoke_new") for c in NEW_CANDIDATES],
                                      return_exceptions=True):
            print(r)
        return
    if render_only:
        import json
        print(json.dumps(render_check.remote(), indent=1)); return
    if test_quant_only:
        print(test_quant.remote()); return
    if not smoke:
        raise SystemExit("full runs are spawned on the deployed app after approval")
    for r in generate.starmap([(c, "bf16", [0], "task8_pilot.jsonl", "task8_smoke", 5) for c in CANDIDATES],
                              return_exceptions=True):
        print(r)
