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
test_image_new = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.34.0", "pyyaml")
    .env({"HF_HOME": "/cache/hf"})
    .add_local_dir(ROOT / "ihc", "/app/ihc", ignore=["__pycache__", "*.pyc"])
)
# Stage 2 (§10.7): build images for the added candidates. Same library stack as generation (vLLM 0.34.0 brings
# torch 2.14 / transformers 5.22.2); `datasets` for the published C4 calibration draw; flash-linear-attention so the
# Gated-DeltaNet layers do not use the slow reference kernel during GPTQ calibration forwards.
quant_image_new = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.34.0", "pyyaml", "datasets", "flash-linear-attention", "accelerate")
    .env({"HF_HOME": "/cache/hf", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_dir(ROOT / "ihc", "/app/ihc", ignore=IGN)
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
              volumes={"/cache": hf_cache, "/out": responses, "/ckpt": ckpts.read_only()})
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


@app.function(image=gen_image_new, cpu=4, memory=16 * 1024, timeout=30 * 60, volumes={"/cache": hf_cache})
def inspect_arch(config: str) -> dict:
    """CPU, meta device (config only, no weights): every parameter of the model, grouped by where it lives and whether
    quant_dense would quantize it, plus group-size divisibility of every quantized Linear."""
    import sys
    from collections import Counter

    import torch
    import transformers
    import yaml
    sys.path.insert(0, "/app/ihc/revision2"); sys.path.insert(0, "/app/ihc")
    import quant_dense as qd

    cfg = yaml.safe_load(open(f"/app/ihc/revision2/configs/{config}.yaml"))
    hc = transformers.AutoConfig.from_pretrained(cfg["precisions"]["bf16"]["path"])
    cls = getattr(transformers, hc.architectures[0])
    with torch.device("meta"):
        model = cls(hc)
    layers, path = qd.decoder_layers(model)
    q_names = set()
    lin_shapes = Counter()
    bad = []
    for li, layer in enumerate(layers):
        for n, m in qd.decoder_linears(layer).items():
            full = f"{path}.{li}.{n}.weight"
            q_names.add(full)
            lin_shapes[(n, tuple(m.weight.shape))] += 1
            if m.in_features % 128 or m.in_features % 32:
                bad.append((full, m.in_features))
    kept = Counter()
    n_q = n_keep = 0
    for n, p in model.named_parameters():
        if n in q_names:
            n_q += p.numel()
        else:
            n_keep += p.numel()
            key = n.split(".")
            key = ".".join(k if not k.isdigit() else "N" for k in key)
            kept[key] += p.numel()
    return dict(arch=hc.architectures[0], layers_path=path, n_layers=len(layers),
                quantized_params=n_q, native_params=n_keep,
                quantized_linears={f"{k[0]} {list(k[1])}": v for k, v in sorted(lin_shapes.items())},
                native_param_groups=dict(sorted(kept.items(), key=lambda x: -x[1])[:40]),
                not_divisible=bad, transformers=transformers.__version__)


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


@app.function(image=test_image_new, cpu=8, memory=16 * 1024, timeout=60 * 60, volumes={"/cache": hf_cache})
def test_arch() -> str:
    """Quantizer correctness on tiny random Qwen3.5 / Gemma-4 text models (CPU; downloads configs only)."""
    import subprocess
    r = subprocess.run(["python", "/app/ihc/revision2/tests/test_quant_dense_arch.py"], capture_output=True, text=True)
    hf_cache.commit()
    return r.stdout[-4000:] + r.stderr[-4000:]


@app.function(image=test_image, cpu=4, memory=8 * 1024, timeout=30 * 60)
def test_quant() -> str:
    """Dense-quantizer unit tests (tiny random Llama, CPU, no downloads)."""
    import subprocess
    r = subprocess.run(["python", "/app/ihc/revision2/tests/test_quant_dense.py"], capture_output=True, text=True)
    return r.stdout[-3000:] + r.stderr[-3000:]


GRID8 = [(m, b, g) for m in ("rtn", "gptq") for (b, g) in ((4, 128), (3, 128), (3, 32), (2, 128), (2, 32))]  # §10.4


SMOKE_ATTEMPT = {"gemma-4-12b-it": 2, "qwen3.5-9b": 4}  # failed smoke dirs are never overwritten: new attempt, new dir


def ckpt_dir(model_name: str, method: str, bits: int, group: int, dry_layers: int = 0) -> str:
    stem = f"r2t8-{model_name}-{method}-w{bits}-g{group}"
    return f"/ckpt/_smoke{SMOKE_ATTEMPT[model_name]}-{stem}-dry{dry_layers}" if dry_layers else f"/ckpt/{stem}"


def restore_native_dtypes(model, base_repo: str) -> dict:
    """Loading with dtype=bfloat16 casts tensors stored at higher precision (Qwen3.5 Gated-DeltaNet A_log etc. are
    float32 on disk). Put every such parameter/buffer back at its exact native value and dtype, before calibration."""
    import glob

    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    src = snapshot_download(base_repo, allow_patterns=["*.safetensors", "*.json"])
    tensors = dict(model.named_parameters())
    tensors.update(dict(model.named_buffers()))
    fixed = {}
    for f in sorted(glob.glob(f"{src}/*.safetensors")):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                t = tensors.get(k)
                if t is None:
                    continue
                x = h.get_tensor(k)
                if t.dtype != x.dtype:
                    with torch.no_grad():
                        t.data = x.to(t.device)
                    fixed[k] = str(x.dtype)
    return fixed


def passthrough_native(base_repo: str, out: str) -> list[str]:
    """Native tensors that transformers does not instantiate (Qwen3.5's multi-token-prediction head `mtp.*`, unused
    without speculative decoding) are dropped by save_pretrained. Copy them bit-identically into one extra shard listed
    in the index, so the checkpoint holds every native tensor."""
    import glob
    import json
    import os

    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file
    src = snapshot_download(base_repo, allow_patterns=["*.safetensors", "*.json"])
    ix = f"{out}/model.safetensors.index.json"
    if os.path.exists(ix):
        index = json.load(open(ix))
    else:
        f, = glob.glob(f"{out}/*.safetensors")
        with safe_open(f, "pt") as h:
            index = {"metadata": {}, "weight_map": {k: os.path.basename(f) for k in h.keys()}}
    have = set(index["weight_map"])
    missing = {}
    for f in sorted(glob.glob(f"{src}/*.safetensors")):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                if k not in have:
                    missing[k] = h.get_tensor(k).contiguous()
    if missing:
        name = "model-native-passthrough.safetensors"
        save_file(missing, f"{out}/{name}", metadata={"format": "pt"})
        index["weight_map"].update({k: name for k in missing})
        json.dump(index, open(ix, "w"), indent=2)
    return sorted(missing)


def verify_saved(base_repo: str, out: str, quantized: set[str]) -> dict:
    """Compare every tensor of the saved checkpoint with the native one on disk: identical key sets, every
    non-quantized tensor bit-identical, every quantized tensor changed (catches renamed keys, tied/re-initialised
    embeddings, vision towers touched)."""
    import glob

    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    src = snapshot_download(base_repo, allow_patterns=["*.safetensors", "*.json"])

    def index(d):
        """key -> file, following model.safetensors.index.json when present; every weight file on disk must be
        referenced (a stray copy would be read by loaders that glob *.safetensors) and no key may appear twice."""
        import json
        import os
        files = sorted(glob.glob(f"{d}/*.safetensors"))
        ix = f"{d}/model.safetensors.index.json"
        if os.path.exists(ix):
            wm = json.load(open(ix))["weight_map"]
            ref = {f"{d}/{v}" for v in wm.values()}
            assert set(files) == ref, ("weight files not matching the index", sorted(set(files) ^ ref))
        else:
            assert len(files) == 1, files
        m = {}
        for f in files:
            with safe_open(f, "pt") as h:
                for k in h.keys():
                    assert k not in m, ("duplicate key", k)
                    m[k] = f
        return m
    a, b = index(src), index(out)
    assert set(a) == set(b), dict(only_native=sorted(set(a) - set(b))[:10], only_saved=sorted(set(b) - set(a))[:10])
    changed, same_q = [], []
    for k in a:
        with safe_open(a[k], "pt") as h1, safe_open(b[k], "pt") as h2:
            x, y = h1.get_tensor(k), h2.get_tensor(k)
        assert x.dtype == y.dtype and x.shape == y.shape, k
        if not torch.equal(x, y):
            changed.append(k)
        elif k in quantized:
            same_q.append(k)
    unexpected = sorted(set(changed) - quantized)
    assert not unexpected, ("non-quantized tensors changed", unexpected[:10])
    return dict(tensors=len(a), changed=len(changed), expected_quantized=len(quantized),
                quantized_unchanged=same_q)


def _build(config: str, points: list, dry_layers: int = 0, device: str = "cuda", max_minutes: float = 1e9,
           first_point_est: float = 0.0) -> list:
    """Stage 2 (§10.7): quantize a candidate's native BF16 text decoder for each (method, bits, group) in `points`,
    one model load per container. Each checkpoint goes to a NEW dir (ckpt_dir); existing dirs are never overwritten
    (a finished one is skipped). The full model is saved (vision/audio towers untouched) so vLLM serves it like the
    native repo; non-weight files (chat template, processor, generation config) are copied from the native snapshot.
    GPTQ calibration = the published C4 draw (qom.calibration_texts(256, seed 0), <= 2048 tokens each, as in
    quantize_oss_modal.quantize for calib='c4'). dry_layers=N (smoke): GPTQ only the first N layers, saved under
    /ckpt/_smoke-..."""
    import json
    import os
    import shutil
    import time

    import torch
    import transformers
    import yaml
    from huggingface_hub import snapshot_download

    sys.path.insert(0, "/app/ihc/revision2")
    import quant_dense as qd

    cfg = yaml.safe_load(open(f"/app/ihc/revision2/configs/{config}.yaml"))
    base = cfg["precisions"]["bf16"]["path"]
    done = [ckpt_dir(cfg["model_name"], *p, dry_layers) for p in points]
    if all(os.path.exists(f"{d}/ihc_quant_meta.json") for d in done):  # nothing to build: skip the model load
        return [dict(json.load(open(f"{d}/ihc_quant_meta.json")), skipped_existing=True) for d in done]
    hc = transformers.AutoConfig.from_pretrained(base)
    cls = getattr(transformers, hc.architectures[0])
    tok = transformers.AutoTokenizer.from_pretrained(base)
    t0 = time.time()
    model = cls.from_pretrained(base, dtype=torch.bfloat16, device_map=device).eval()
    layers, path = qd.decoder_layers(model)
    qnames = {f"{path}.{li}.{n}.weight" for li, l in enumerate(layers) for n in qd.decoder_linears(l)}
    native_dtype = restore_native_dtypes(model, base)
    orig = {n: m.weight.data.to("cpu", copy=True) for li, l in enumerate(layers)
            for n, m in ((f"{li}.{k}", v) for k, v in qd.decoder_linears(l).items())}
    load_min = (time.time() - t0) / 60
    ids = calib = None
    results = []
    last = first_point_est
    for method, bits, group in points:
        out = ckpt_dir(cfg["model_name"], method, bits, group, dry_layers)
        if os.path.exists(f"{out}/ihc_quant_meta.json"):
            results.append(dict(json.load(open(f"{out}/ihc_quant_meta.json")), skipped_existing=True)); continue
        elapsed = (time.time() - t0) / 60
        if elapsed + 1.15 * last > max_minutes:  # budget guard: never START a point that would not fit
            results.append(dict(method=method, bits=bits, group_size=group, skipped_budget=True,
                                elapsed=round(elapsed, 1), est=round(last, 1), max_minutes=max_minutes)); continue
        tp = time.time()
        assert not os.path.exists(out), f"{out} exists without meta: refusing to overwrite"
        t1 = time.time()
        with torch.no_grad():  # restore native weights before every grid point
            for li, l in enumerate(layers):
                for k, m in qd.decoder_linears(l).items():
                    m.weight.data.copy_(orig[f"{li}.{k}"].to(m.weight.device))
        if method == "rtn":
            stats = qd.quantize_rtn(model, bits, group)
        elif method == "gptq":
            if ids is None:
                texts = qom.calibration_texts(256, 0)
                ids = [tok(t, return_tensors="pt", truncation=True, max_length=2048).input_ids for t in texts]
                import hashlib
                calib = dict(source="c4 (qom.calibration_texts(256, seed 0))", n_items=len(ids),
                             total_tokens=int(sum(x.shape[1] for x in ids)),
                             texts_sha256=hashlib.sha256("\x00".join(texts).encode()).hexdigest())
            stats = qd.quantize_gptq(model, ids, bits, group, dry_layers=dry_layers)
        else:
            raise ValueError(method)
        rel = sorted(x["rel_err"] for x in stats)
        meta = dict(base=base, arch=hc.architectures[0], method=method, bits=bits, group_size=group,
                    calibration=calib if method == "gptq" else None, dry_layers=dry_layers,
                    quantized=f"every nn.Linear weight in {path}.<0..{len(layers) - 1}> ({len(qnames)} matrices); "
                              "all other tensors native BF16 (see results/revision2/task8_quantized_matrices.txt)",
                    weight_rel_err=dict(median=rel[len(rel) // 2], max=rel[-1], min=rel[0]),
                    layers_done=len({x["layer"] for x in stats}), quant_minutes=round((time.time() - t1) / 60, 1))
        model.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
        tok.save_pretrained(out)
        snap = snapshot_download(base, allow_patterns=["*.json", "*.jinja", "*.txt", "*.model"])
        for f in os.listdir(snap):  # the snapshot dir also holds cached WEIGHTS: copy only whitelisted non-weight files
            if not (f.endswith((".json", ".jinja", ".txt", ".model")) and "safetensors" not in f) \
                    or os.path.exists(f"{out}/{f}"):
                continue
            shutil.copy(f"{snap}/{f}", f"{out}/{f}")
        meta["native_passthrough"] = passthrough_native(base, out)
        meta["native_dtype_restored"] = native_dtype
        exp = qnames if not dry_layers else {n for n in qnames if int(n[len(path) + 1:].split(".")[0]) < dry_layers}
        meta["verify"] = verify_saved(base, out, exp)
        assert not meta["verify"]["quantized_unchanged"], meta["verify"]["quantized_unchanged"][:5]
        meta["minutes_total"] = round((time.time() - t1) / 60 + load_min, 1)
        json.dump(dict(meta, per_linear=stats), open(f"{out}/ihc_quant_meta.json", "w"), indent=1)
        ckpts.commit()
        results.append(meta)
        last = max(last if method == "rtn" else 0, (time.time() - tp) / 60)
    hf_cache.commit()
    return results


@app.function(image=quant_image_new, gpu="H100", memory=128 * 1024, timeout=8 * 60 * 60,
              secrets=[modal.Secret.from_name("huggingface")], volumes={"/cache": hf_cache, "/ckpt": ckpts})
def build_dense(config: str, points: list, dry_layers: int = 0, max_minutes: float = 1e9,
                first_point_est: float = 0.0) -> list:
    return _build(config, points, dry_layers, "cuda", max_minutes, first_point_est)


@app.function(image=quant_image_new, cpu=16, memory=160 * 1024, timeout=8 * 60 * 60,
              secrets=[modal.Secret.from_name("huggingface")], volumes={"/cache": hf_cache, "/ckpt": ckpts})
def build_dense_cpu(config: str, points: list, dry_layers: int = 0) -> list:
    """CPU twin of build_dense for the smoke round trip (no GPU budget): same code path, device='cpu'."""
    return _build(config, points, dry_layers, "cpu")


@app.function(image=test_image, cpu=4, memory=16 * 1024, timeout=30 * 60)
def calib_hash_published() -> dict:
    """sha256 of the published C4 calibration texts on the PUBLISHED quantization image (datasets==3.6.0), to show the
    stage-2 image draws the same 256 documents."""
    import hashlib
    t = qom.calibration_texts(256, 0)
    return dict(n=len(t), texts_sha256=hashlib.sha256("\x00".join(t).encode()).hexdigest())


@app.function(image=gen_image_new, gpu="H100", timeout=8 * 60 * 60, secrets=[modal.Secret.from_name("huggingface")],
              volumes={"/cache": hf_cache, "/out": responses, "/ckpt": ckpts.read_only()})
def generate_many(config: str, precisions: list, seeds: list, input: str, subdir: str, limit: int = 0,
                  max_minutes: float = 1e9, first_est: float = 0.0) -> list:
    """generate.py for several precisions in one container (one image pull; vLLM is re-initialised per precision).
    Budget guard: a precision is not STARTED if elapsed + 1.15 x (longest so far, or first_est) > max_minutes."""
    import importlib.metadata as md
    import time
    t0, last, out = time.time(), first_est, []
    for p in precisions:
        el = (time.time() - t0) / 60
        if el + 1.15 * last > max_minutes:
            out.append(dict(config=config, precision=p, skipped_budget=True, elapsed=round(el, 1))); continue
        tp = time.time()
        ckpts.reload()
        r = generate.local(config, p, seeds, input, subdir, limit)
        last = max(last, (time.time() - tp) / 60)
        r["versions"] = {k: md.version(k) for k in ("vllm", "transformers", "torch")}
        out.append(r)
    return out


def prec_tag(method: str, bits: int, group: int) -> str:
    return f"{method}_w{bits}_g{group}"


# Stage-2 budget (user, 2026-12-10): 7.5 H100-h = 450 H100-min for the pilot runs (smoke budget separate).
STAGE2_CAP_MIN = 450.0
# per-unit estimates (H100-min, incl. load/save/verify) used only to size reservations; actuals are measured
EST = {("qwen3.5-9b", "rtn"): 4, ("qwen3.5-9b", "gptq"): 20, ("gemma-4-12b-it", "rtn"): 5,
       ("gemma-4-12b-it", "gptq"): 25, ("qwen3.5-9b", "gen"): 10, ("gemma-4-12b-it", "gen"): 6}


@app.function(timeout=20 * 60 * 60, volumes={"/out": responses})
def stage2(models: list = ["qwen3.5-9b", "gemma-4-12b-it"], cap_min: float = STAGE2_CAP_MIN) -> dict:  # noqa: B006
    """Stage 2 (§10.4/§10.7). Models run IN ORDER (Qwen = primary first; Gemma only from what is left). Within a model
    the RTN and GPTQ chains run in parallel: build the 5 points (one container), then generate the 104 pilot items,
    seed 0, for every built point (one container) -> /out/task8_stage2. Every GPU call gets a minute limit from a shared
    ledger (wall time around .remote(), i.e. incl. container start), and never starts a unit that would not fit, so the
    total stays <= cap_min. Ledger and progress -> /out/task8_stage2/_ledger.json."""
    import json
    import os
    import threading
    import time
    lock = threading.Lock()
    led = dict(cap_min=cap_min, spent_min=0.0, reserved_min=0.0, calls=[], skipped=[])
    os.makedirs("/out/task8_stage2", exist_ok=True)

    def save():
        json.dump(led, open("/out/task8_stage2/_ledger.json", "w"), indent=1); responses.commit()

    def reserve(want):
        with lock:
            got = max(0.0, min(want, cap_min - led["spent_min"] - led["reserved_min"]))
            led["reserved_min"] += got
            return got

    def settle(name, got, t0, res):
        used = (time.time() - t0) / 60
        with lock:
            led["reserved_min"] -= got; led["spent_min"] += used
            led["calls"].append(dict(call=name, minutes=round(used, 2), limit=round(got, 1), result=res))
            save()

    def chain(model, method):
        pts = [p for p in GRID8 if p[0] == method]
        e = EST[(model, method)]
        got = reserve(1.5 * e * len(pts) + 5)
        if got < e + 3:
            led["skipped"].append(f"{model}/{method}: build not started (budget)"); return
        t0 = time.time()
        b = build_dense.remote(model, pts, max_minutes=got - 3, first_point_est=e)
        b = [{k: v for k, v in r.items() if k not in ("per_linear", "native_dtype_restored")} for r in b]
        settle(f"build {model}/{method}", got, t0, b)
        built = [prec_tag(r["method"], r["bits"], r["group_size"]) for r in b if not r.get("skipped_budget")]
        if not built:
            return
        g_e = EST[(model, "gen")]
        got = reserve(1.5 * g_e * len(built) + 5)
        if got < g_e + 3:
            led["skipped"].append(f"{model}/{method}: generation not started (budget)"); return
        t0 = time.time()
        g = generate_many.remote(model, built, [0], "task8_pilot.jsonl", "task8_stage2", 0, got - 3, g_e)
        settle(f"generate {model}/{method}", got, t0, g)

    for model in models:
        th = [threading.Thread(target=chain, args=(model, m)) for m in ("rtn", "gptq")]
        [t.start() for t in th]
        [t.join() for t in th]
    save()
    return led


# Stage 3 (§10.8; user approval 2026-12-10: combined cap $44 / 11 H100-h = 660 H100-min). Units in PRIORITY order:
# Qwen (primary) first, then Gemma; within a model BF16 first (the reference every checkpoint needs), the most expensive
# checkpoint last. Each unit = one container, one precision, its seeds. est = H100-min incl. load, scaled from stage 2.
STAGE3_CAP_MIN = 660.0
S3_UNITS = [
    ("qwen3.5-9b", "bf16", [0, 1], 25), ("qwen3.5-9b", "bf16", [2, 3], 25),
    ("qwen3.5-9b", "gptq_w4_g128", [0, 1], 34), ("qwen3.5-9b", "gptq_w3_g128", [0, 1], 25),
    ("qwen3.5-9b", "rtn_w3_g128", [0, 1], 33),
    ("gemma-4-12b-it", "bf16", [0, 1], 28), ("gemma-4-12b-it", "bf16", [2, 3], 28),
    ("gemma-4-12b-it", "gptq_w4_g128", [0, 1], 28), ("gemma-4-12b-it", "gptq_w3_g32", [0, 1], 43),
    ("gemma-4-12b-it", "gptq_w3_g128", [0, 1], 43), ("gemma-4-12b-it", "rtn_w4_g128", [0, 1], 63),
    ("gemma-4-12b-it", "rtn_w3_g32", [0, 1], 63), ("gemma-4-12b-it", "rtn_w3_g128", [0, 1], 92),
]
S3_PARALLEL = 6


@app.function(timeout=24 * 60 * 60, volumes={"/out": responses})
def stage3(cap_min: float = STAGE3_CAP_MIN) -> dict:
    """Stage 3 (§10.8): the nine selected checkpoints x seeds 0-1 and BF16 x seeds 0-3 on the 796 confirmatory items
    -> /out/task8_stage3. Ledger as in stage2: a unit reserves min(1.4 x est, what is left) H100-min and runs with that
    as a hard Modal timeout; the reservation is settled with the measured wall time (incl. container start). A unit is
    started only if its reservation is >= est; otherwise it waits for running units to settle, and if nothing is running
    and it still does not fit it is NOT started and recorded as `not run (budget)`. A unit that hits its timeout keeps
    the seeds it finished (generate.py commits per seed) and is recorded as `incomplete (timeout)`. Ledger ->
    /out/task8_stage3/_ledger.json."""
    import json
    import os
    import threading
    import time
    cond = threading.Condition()
    led = dict(cap_min=cap_min, spent_min=0.0, reserved_min=0.0, running=0, calls=[], not_run=[])
    os.makedirs("/out/task8_stage3", exist_ok=True)

    def save():
        json.dump(led, open("/out/task8_stage3/_ledger.json", "w"), indent=1); responses.commit()

    def run(unit):
        model, prec, seeds, est = unit
        with cond:
            while True:
                left = cap_min - led["spent_min"] - led["reserved_min"]
                if left >= est:
                    got = min(1.4 * est, left); led["reserved_min"] += got; led["running"] += 1; break
                if led["running"] == 0:
                    led["not_run"].append(dict(model=model, precision=prec, seeds=seeds, est=est,
                                               left=round(left, 1))); save(); return
                cond.wait()
        t0, status, res = time.time(), "ok", None
        try:
            res = generate_many.with_options(timeout=int(got * 60)).remote(
                model, [prec], seeds, "task8_confirmatory.jsonl", "task8_stage3")
        except Exception as e:  # noqa: BLE001
            status, res = "incomplete (timeout or error)", f"{type(e).__name__}: {e}"
        used = (time.time() - t0) / 60
        with cond:
            led["reserved_min"] -= got; led["spent_min"] += used; led["running"] -= 1
            led["calls"].append(dict(model=model, precision=prec, seeds=seeds, est=est, limit=round(got, 1),
                                     minutes=round(used, 2), status=status, result=res))
            save(); cond.notify_all()

    queue = list(S3_UNITS)
    qlock = threading.Lock()

    def worker():
        while True:
            with qlock:
                if not queue:
                    return
                unit = queue.pop(0)
            run(unit)

    th = [threading.Thread(target=worker) for _ in range(S3_PARALLEL)]
    [t.start() for t in th]
    [t.join() for t in th]
    save()
    return led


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
def main(smoke: bool = False, test_quant_only: bool = False, render_only: bool = False, smoke_new: bool = False,
         inspect: str = "", test_arch_only: bool = False, smoke_stage2: bool = False,
         smoke_stage2_cpu_only: bool = False, debug: str = ""):
    if debug == "calib":  # sha256 of the published C4 calibration draw
        print(calib_hash_published.remote()); return
    if smoke_stage2 or smoke_stage2_cpu_only:  # §10.7 smoke: CPU GPTQ dry_layers=1 build + save + verify (no GPU), then 5 prompts on H100 via vLLM
        raise SystemExit("stage-2 smoke retired (§10.8): its /ckpt/_smoke* dirs and config entries were deleted; the "
                         "metadata is kept in results/revision2/task8_smoke_meta/")
        import json
        import time
        for c in NEW_CANDIDATES:
            t0 = time.time()
            r = (build_dense_cpu if smoke_stage2_cpu_only else build_dense).remote(c, [("gptq", 2, 32)], dry_layers=1)
            print(c, "build wall min", round((time.time() - t0) / 60, 1))
            print(json.dumps([{k: v for k, v in x.items() if k != "per_linear"} for x in r], indent=1))
        if smoke_stage2_cpu_only:
            print(calib_hash_published.remote()); return
        t0 = time.time()
        for r in generate_many.starmap([(c, ["smoke_gptq_w2_g32_dry1"], [0], "task8_smoke_new.jsonl", "task8_smoke_stage2")
                                        for c in NEW_CANDIDATES], return_exceptions=True):
            print(r)
        print("generation wall min (parallel)", round((time.time() - t0) / 60, 1))
        return
    if test_arch_only:
        print(test_arch.remote()); return
    if inspect:
        import json
        for c in inspect.split(","):
            print(json.dumps(inspect_arch.remote(c), indent=1))
        return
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

