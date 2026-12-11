"""Task 8 dense-quantizer tests (need torch + transformers; run on a Modal CPU container:
`modal run ihc/revision2/modal_t8.py --test-quant-only`). Tiny random Llama-style model, no downloads."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1]))

import torch  # noqa: E402

import quant_dense as qd  # noqa: E402


def test_rtn_grid():
    torch.manual_seed(0)
    W = torch.randn(16, 64)
    for bits in (2, 3, 4):
        Q = qd.rtn_linear(W, bits, 32)
        assert Q.shape == W.shape
        for r in range(16):
            for g in range(2):
                assert len(torch.unique(Q[r, g * 32:(g + 1) * 32])) <= 2 ** bits   # at most 2^b levels per group
    errs = [float((qd.rtn_linear(W, b, 32) - W).norm()) for b in (2, 3, 4)]
    assert errs[0] > errs[1] > errs[2]
    assert float((qd.rtn_linear(W, 2, 8) - W).norm()) < errs[0]                    # smaller groups -> smaller error
    print("rtn grid: ok")


def test_gptq_beats_rtn_on_output_error():
    torch.manual_seed(0)
    W = torch.randn(32, 128)
    X = torch.randn(4096, 8) @ torch.randn(8, 128) + 0.1 * torch.randn(4096, 128)   # correlated inputs
    H = X.T @ X
    for bits in (2, 3):
        Q, R = qd.gptq_linear(W, H, bits, 32), qd.rtn_linear(W, bits, 32)
        assert float(((W - Q) @ X.T).norm()) < float(((W - R) @ X.T).norm())
    print("gptq < rtn output error: ok")


def _tiny():
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    torch.manual_seed(0)
    return LlamaForCausalLM(cfg).eval()


def test_model_level():
    m0 = _tiny()
    ids = [torch.randint(0, 128, (1, 32)) for _ in range(4)]
    keep = {n: p.detach().clone() for n, p in m0.named_parameters()}
    for method in ("rtn", "gptq"):
        m = _tiny()
        stats = qd.quantize_rtn(m, 3, 32) if method == "rtn" else qd.quantize_gptq(m, ids, 3, 32)
        assert len(stats) == 2 * 7                                                    # 7 linears x 2 layers
        for n, p in m.named_parameters():
            changed = not torch.equal(p, keep[n])
            if ".layers." in n and n.endswith("proj.weight"):
                assert changed, n
            else:
                assert not changed, n                                                 # embeddings, norms, lm_head
        with torch.no_grad():
            assert torch.isfinite(m(input_ids=ids[0]).logits).all()
        if method == "gptq":
            assert all(s["tokens"] == 4 * 32 for s in stats)
            assert sum(s["gptq_vs_rtn_out_err"] < 1 for s in stats) >= 12, stats
    d = _tiny(); s = qd.quantize_gptq(d, ids, 2, 32, dry_layers=1)
    assert {x["layer"] for x in s} == {0}
    print("model-level rtn/gptq: ok")


if __name__ == "__main__":
    test_rtn_grid()
    test_gptq_beats_rtn_on_output_error()
    test_model_level()
    print("\nALL DENSE-QUANTIZER TESTS PASSED")
