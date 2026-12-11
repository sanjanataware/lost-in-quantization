"""Task 8 stage 2: quantizer correctness on the ACTUAL candidate architectures, shrunk to tiny random models built from
their published configs (needs transformers >= 5.22 and network for the config only; runs on a Modal CPU container:
`modal run ihc/revision2/modal_t8.py --test-arch`). Checks, per architecture and per layer type:
  1. collect_hessians() equals X^T X computed independently from an unhooked forward (inputs of every linear);
  2. GPTQ output error < RTN output error on the calibration inputs (for most linears);
  3. quantization changes exactly the text decoder-layer Linear weights; everything else is untouched.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1]))

import torch  # noqa: E402

import quant_dense as qd  # noqa: E402

SHRINK = dict(hidden_size=128, intermediate_size=256, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
              vocab_size=512, vocab_size_per_layer_input=512, global_head_dim=64, num_global_key_value_heads=1,
              linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32,
              sliding_window=16, max_position_embeddings=256)


def tiny(repo: str, layer_types: list[str]):
    """Tiny random text model from the repo's raw config.json text_config, with dimensions shrunk (no weights)."""
    import json

    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoModelForCausalLM
    d = json.load(open(hf_hub_download(repo, "config.json")))
    d = d.get("text_config", d)
    for k, v in SHRINK.items():
        if k in d:
            d[k] = v
    d["num_hidden_layers"] = len(layer_types)
    d["layer_types"] = layer_types
    d.pop("transformers_version", None)
    tc = AutoConfig.for_model(d.pop("model_type"), **d)
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(tc, dtype=torch.float32).eval()


def independent_xtx(model, layer_idx, ids_list):
    layers, _ = qd.decoder_layers(model)
    lins = qd.decoder_linears(layers[layer_idx])
    H = {n: 0 for n in lins}
    hs = []
    for n, m in lins.items():
        def f(mod, inp, out, n=n):
            x = inp[0].reshape(-1, inp[0].shape[-1]).double()
            H[n] = H[n] + x.T @ x
        hs.append(m.register_forward_hook(f))
    with torch.no_grad():
        for ids in ids_list:
            model(input_ids=ids, use_cache=False)
    for h in hs:
        h.remove()
    return H


def check(repo, layer_types):
    m = tiny(repo, layer_types)
    layers, path = qd.decoder_layers(m)
    assert len(layers) == len(layer_types), (path, len(layers))
    torch.manual_seed(1)
    ids = [torch.randint(0, 512, (1, 40)) for _ in range(6)]
    # 1. Hessian capture matches an independent forward, for every layer (covers each layer type)
    for li in range(len(layers)):
        lins, H, ntok = qd.collect_hessians(m, li, ids)
        ref = independent_xtx(m, li, ids)
        for n in lins:
            assert ntok[n] == 6 * 40, (repo, li, n, ntok[n])
            assert torch.allclose(H[n].double(), ref[n], rtol=1e-4, atol=1e-3), (repo, li, n)
    # 3. scope: only text decoder Linear weights change (GPTQ, 3-bit, group 32)
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    lin_w = {f"{path}.{li}.{n}.weight" for li, l in enumerate(layers) for n in qd.decoder_linears(l)}
    stats = qd.quantize_gptq(m, ids, 3, 32)
    for n, p in m.named_parameters():
        changed = not torch.equal(p, before[n])
        assert changed == (n in lin_w), (repo, n, changed)
    # 2. GPTQ beats RTN on calibration output error for most linears
    better = sum(s["gptq_vs_rtn_out_err"] < 1 for s in stats)
    assert better >= 0.8 * len(stats), (repo, better, len(stats))
    with torch.no_grad():
        assert torch.isfinite(m(input_ids=ids[0]).logits).all()
    kinds = sorted({n.split(".")[0] for l in layers for n in qd.decoder_linears(l)})
    print(f"{repo}: {len(layers)} layers {layer_types}, {len(stats)} linears ({kinds}); "
          f"GPTQ<RTN on {better}/{len(stats)}; Hessians exact; scope exact: ok")


if __name__ == "__main__":
    check("Qwen/Qwen3.5-9B", ["linear_attention", "linear_attention", "linear_attention", "full_attention"])
    check("google/gemma-4-12B-it", ["sliding_attention", "sliding_attention", "full_attention"])
    print("\nALL ARCHITECTURE QUANTIZER TESTS PASSED")
