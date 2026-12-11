"""Task 8 stage 2: RTN and GPTQ for DENSE decoder LMs (Qwen3 / Llama), per nn.Linear (REVISION2_PLAN.md §10.4).

The quantization arithmetic is NOT re-implemented: every weight goes through the published gpt-oss kernels in
ihc/quantize_oss_modal.py with a batch of one, so the grid (asymmetric min-max per `group` input columns, fp scale and
zero) and the GPTQ update (Cholesky inverse Hessian, damp 0.01, lazy blocks, no act-order) are identical to the gpt-oss
sweep:
  rtn_linear(W[out, in])       = qom.rtn(W.T[None], bits, group)[0].T
  gptq_linear(W[out, in], H)   = qom.gptq_batched(W[None], H[None], bits, group)[0]
Quantized: every nn.Linear inside model.model.layers (q/k/v/o and gate/up/down). Kept BF16: embeddings, norms, lm_head.
GPTQ is sequential: layer l is calibrated on the outputs of the already-quantized layers 0..l-1; within a layer all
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


def decoder_linears(layer):
    import torch.nn as nn
    return {n: m for n, m in layer.named_modules() if isinstance(m, nn.Linear)}


def quantize_rtn(model, bits: int, group: int) -> list[dict]:
    import torch
    stats = []
    with torch.no_grad():
        for li, layer in enumerate(model.model.layers):
            for name, lin in decoder_linears(layer).items():
                W = lin.weight.data
                Q = rtn_linear(W, bits, group).to(W.dtype)
                stats.append(dict(layer=li, linear=name, rel_err=float((Q.float() - W.float()).norm() / W.float().norm())))
                lin.weight.data.copy_(Q)
    return stats


class _Stop(Exception):
    pass


def _layer_inputs(model, ids_list, dev):
    """Run the embeddings once per calibration sequence and capture layer 0's (args, kwargs)."""
    import torch
    layers = model.model.layers
    caught = []
    orig_fwd = layers[0].forward

    def catcher(*args, **kwargs):
        caught.append((args, kwargs))
        raise _Stop

    layers[0].forward = catcher
    try:
        with torch.no_grad():
            for ids in ids_list:
                try:
                    model(input_ids=ids.to(dev), use_cache=False)
                except _Stop:
                    pass
    finally:
        layers[0].forward = orig_fwd
    return caught


def quantize_gptq(model, ids_list, bits: int, group: int, dry_layers: int = 0) -> list[dict]:
    """Sequential GPTQ over model.model.layers on calibration sequences ids_list ([1, T] tensors)."""
    import torch
    dev = next(model.parameters()).device
    caught = _layer_inputs(model, ids_list, dev)
    hs, kws = [], []
    for a, k in caught:
        k = dict(k)
        hs.append(a[0] if a else k.pop("hidden_states"))   # hidden states entering layer 0
        kws.append(k)                                       # position embeddings, masks, ... (same for every layer)
    stats = []
    layers = model.model.layers
    n_layers = dry_layers or len(layers)
    with torch.no_grad():
        for li in range(n_layers):
            layer = layers[li]
            lins = decoder_linears(layer)
            H = {n: torch.zeros(m.in_features, m.in_features, device=dev, dtype=torch.float32) for n, m in lins.items()}
            ntok = {n: 0 for n in lins}

            def hook(name):
                def f(mod, inp, out):
                    x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                    H[name].addmm_(x.T, x); ntok[name] += x.shape[0]
                return f

            hs_hooks = [m.register_forward_hook(hook(n)) for n, m in lins.items()]
            for h, kw in zip(hs, kws):
                layer(h, **kw)
            for hk in hs_hooks:
                hk.remove()
            for name, lin in lins.items():
                W = lin.weight.data
                R = rtn_linear(W, bits, group).float()
                Q = gptq_linear(W, H[name], bits, group)
                Wf = W.float()
                err = lambda A: float(torch.einsum("oi,ij,oj->", Wf - A, H[name], Wf - A).clamp(min=0).sqrt())  # noqa: E731
                stats.append(dict(layer=li, linear=name, tokens=ntok[name],
                                  rel_err=float((Q.float() - Wf).norm() / Wf.norm()),
                                  gptq_vs_rtn_out_err=err(Q.float()) / max(err(R), 1e-12)))
                lin.weight.data.copy_(Q.to(W.dtype))
            del H
            out = []
            for h, kw in zip(hs, kws):
                o = layer(h, **kw)
                out.append(o[0] if isinstance(o, tuple) else o)
            hs = out
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return stats
