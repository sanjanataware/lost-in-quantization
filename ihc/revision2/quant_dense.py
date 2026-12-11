"""Task 8 stage 2: RTN and GPTQ for DENSE decoder LMs (Qwen3 / Llama), per nn.Linear (REVISION2_PLAN.md §10.4).

The quantization arithmetic is NOT re-implemented: every weight goes through the published gpt-oss kernels in
ihc/quantize_oss_modal.py with a batch of one, so the grid (asymmetric min-max per `group` input columns, fp scale and
zero) and the GPTQ update (Cholesky inverse Hessian, damp 0.01, lazy blocks, no act-order) are identical to the gpt-oss
sweep:
  rtn_linear(W[out, in])       = qom.rtn(W.T[None], bits, group)[0].T
  gptq_linear(W[out, in], H)   = qom.gptq_batched(W[None], H[None], bits, group)[0]
Quantized: every nn.Linear inside the TEXT decoder layers (decoder_layers(): attention / linear-attention projections and
MLP gate/up/down). Kept at native BF16: token embeddings, lm_head, all norms, non-Linear parameters inside layers (e.g.
Gated-DeltaNet conv1d, A_log, dt_bias), and every vision / audio tower. GPTQ is sequential: layer l is calibrated on
activations of the model with layers 0..l-1 already quantized, taken from a full forward stopped after layer l (exact
for architectures that pass different masks / position embeddings to different layer types); within a layer all
linears share one calibration pass (H = sum x x^T over every calibration token of the linear's input).
"""
from __future__ import annotations

import sys
from pathlib import Path

for p in ("/app/ihc", str(Path(__file__).resolve().parents[1])):
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)


def rtn_linear(W, bits: int, group: int):
    import quantize_oss_modal as qom
    return qom.rtn(W.T[None].contiguous(), bits, group)[0].T.contiguous()


def gptq_linear(W, H, bits: int, group: int):
    import quantize_oss_modal as qom
    return qom.gptq_batched(W[None], H[None], bits, group)[0].to(W.dtype)


def decoder_layers(model):
    """-> (ModuleList of the TEXT decoder layers, dotted path). Handles plain causal LMs (model.model.layers) and
    multimodal wrappers (e.g. model.model.language_model.layers); vision/audio towers are never returned."""
    import torch.nn as nn
    cands = []
    for name, mod in model.named_modules():
        if name.endswith("layers") and isinstance(mod, nn.ModuleList) and len(mod) > 0:
            if any(t in name for t in ("vision", "visual", "audio", "image", "mm_", "multi_modal")):
                continue
            cands.append((name, mod))
    assert cands, "no decoder layer list found"
    name, mod = max(cands, key=lambda x: len(x[1]))  # the text tower is the longest remaining stack
    return mod, name


def decoder_linears(layer):
    import torch.nn as nn
    return {n: m for n, m in layer.named_modules() if isinstance(m, nn.Linear)}


def quantize_rtn(model, bits: int, group: int) -> list[dict]:
    import torch
    layers, _ = decoder_layers(model)
    stats = []
    with torch.no_grad():
        for li, layer in enumerate(layers):
            for name, lin in decoder_linears(layer).items():
                W = lin.weight.data
                Q = rtn_linear(W, bits, group).to(W.dtype)
                stats.append(dict(layer=li, linear=name, rel_err=float((Q.float() - W.float()).norm() / W.float().norm())))
                lin.weight.data.copy_(Q)
    return stats


class _Stop(Exception):
    pass


def collect_hessians(model, layer_idx: int, ids_list):
    """Run the FULL model on each calibration sequence, stopping right after decoder layer `layer_idx`; accumulate
    H = sum x x^T over every token for each nn.Linear in that layer. Inputs therefore come from the model as it is
    (earlier layers already quantized) with whatever per-layer masks / position embeddings the architecture passes
    (sliding vs full attention, linear vs full attention): no argument capture or replay."""
    import torch
    layers, _ = decoder_layers(model)
    layer = layers[layer_idx]
    dev = next(model.parameters()).device
    lins = decoder_linears(layer)
    H = {n: torch.zeros(m.in_features, m.in_features, device=dev, dtype=torch.float32) for n, m in lins.items()}
    ntok = {n: 0 for n in lins}

    def hook(name):
        def f(mod, inp, out):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            H[name].addmm_(x.T, x); ntok[name] += x.shape[0]
        return f

    def stop(mod, inp, out):
        raise _Stop

    hs = [m.register_forward_hook(hook(n)) for n, m in lins.items()] + [layer.register_forward_hook(stop)]
    try:
        with torch.no_grad():
            for ids in ids_list:
                try:
                    model(input_ids=ids.to(dev), use_cache=False)
                except _Stop:
                    pass
    finally:
        for h in hs:
            h.remove()
    return lins, H, ntok


def quantize_gptq(model, ids_list, bits: int, group: int, dry_layers: int = 0) -> list[dict]:
    """Sequential GPTQ over the text decoder layers on calibration sequences ids_list ([1, T] tensors): layer l is
    calibrated on activations produced by the already-quantized layers 0..l-1 (one truncated forward per sequence)."""
    import torch
    layers, _ = decoder_layers(model)
    stats = []
    n_layers = dry_layers or len(layers)
    for li in range(n_layers):
        lins, H, ntok = collect_hessians(model, li, ids_list)
        with torch.no_grad():
            for name, lin in lins.items():
                W = lin.weight.data
                Wf = W.float()
                R = rtn_linear(W, bits, group).float()
                Q = gptq_linear(W, H[name], bits, group)
                err = lambda A: float(torch.einsum("oi,ij,oj->", Wf - A, H[name], Wf - A).clamp(min=0).sqrt())  # noqa: E731
                stats.append(dict(layer=li, linear=name, tokens=ntok[name],
                                  rel_err=float((Q.float() - Wf).norm() / Wf.norm()),
                                  gptq_vs_rtn_out_err=err(Q.float()) / max(err(R), 1e-12)))
                lin.weight.data.copy_(Q.to(W.dtype))
        del H
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return stats
