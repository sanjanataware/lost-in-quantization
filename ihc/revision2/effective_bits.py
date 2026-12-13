"""Task 2: effective bits per expert weight, actual vs. hypothetical packed storage.

  python ihc/revision2/effective_bits.py     # -> results/revision2/effective_bits.{csv,md}

Every checkpoint in this study stores the DEQUANTIZED expert weights as dense BF16 (16 bits/weight; see
quantize_oss_modal.build / build_gptq / build_eqat: `p.data.copy_(deq)` then save_pretrained). Packed b-bit storage
was never implemented or benchmarked, so every packed figure below is THEORETICAL.
Packed representation (per group of g input-dimension weights): b-bit integer codes + one scale + one zero point:
  effective bits/weight = b + (scale bits + zero bits) / g
Zero points are UNCLAMPED in all methods (zero = round(-lo/scale); Block-AP additionally learns z), so a b-bit zero
point is only feasible if every zero lies in [0, 2^b - 1]. For min-max grids (RTN, GPTQ), this holds iff each group
straddles 0. Measured for RTN on the native weights (rtn_zero_point_stats.json); unmeasured for GPTQ / Block-AP / E2E-QP.
Reference: MXFP4 (gpt-oss release) = 4-bit E2M1 values + one 8-bit E8M0 scale per 32 = 4.25 bits/weight.
Parameter counts from the HF config (verified: MXFP4 checkpoint size reproduces the index's total_size).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common2 import OUT  # noqa: E402

MXFP4_BITS = 4 + 8 / 32
CFG = dict(layers=24, experts=32, hidden=2880, inter=2880, heads=64, kv_heads=8, head_dim=64, vocab=201088, tied=False)
HF_INDEX_TOTAL_SIZE = 13761264768  # model.safetensors.index.json metadata.total_size (bytes)

# (method, bits, group, precision tags, status)
CONFIGS = [
    ("RTN", 4, 32, "rtn_w4", "run"), ("RTN", 3, 32, "rtn_w3", "run"), ("RTN", 3, 192, "rtn_w3_g192", "run"),
    ("RTN", 2, 8, "rtn_w2_g8", "run"), ("RTN", 2, 16, "rtn_w2_g16", "run"), ("RTN", 2, 32, "rtn_w2", "run"),
    ("RTN", 2, 192, "-", "hypothetical (never run)"),
    ("GPTQ", 3, 32, "gptq_w3", "run"), ("GPTQ", 3, 192, "gptq_w3_g192", "run"), ("GPTQ", 2, 16, "gptq_w2_g16", "run"),
    ("GPTQ", 2, 32, "gptq_w2, gptq_w2_cal_*", "run"),
    ("Block-AP", 2, 32, "blockap_w2*", "run"), ("E2E-QP (EfficientQAT)", 2, 32, "eqat_w2*", "run"),
]


def param_counts(c=CFG):
    L, E, H, I = c["layers"], c["experts"], c["hidden"], c["inter"]
    expert_w = L * E * (H * 2 * I + I * H)
    expert_b = L * E * (2 * I + H)
    q, kv = c["heads"] * c["head_dim"], c["kv_heads"] * c["head_dim"]
    attn = L * (H * q + q + 2 * (H * kv + kv) + q * H + H + c["heads"])  # q,k,v,o weights+biases, sinks
    router = L * (H * E + E)
    norms = L * 2 * H + H
    emb = c["vocab"] * H * (1 if c["tied"] else 2)
    other = expert_b + attn + router + norms + emb
    return dict(expert_weights=expert_w, non_expert_bf16=other, total=expert_w + other)


def schemes(b, g):
    return [
        ("as stored: dense BF16 (actual)", 16.0, "actual"),
        ("packed: b-bit codes + fp16 scale + b-bit zero", b + (16 + b) / g, "zero_bbit"),
        ("packed: b-bit codes + fp16 scale + int8 zero", b + 24 / g, "zero_int8"),
        ("packed: b-bit codes + fp16 scale + fp16 zero (paper's figure)", b + 32 / g, "zero_fp16"),
        ("reference only: b-bit codes + fp16 scale, no zero (symmetric; NOT what was run)", b + 16 / g, "symmetric"),
    ]


def feasibility(method, b, g, kind, zstats):
    key = f"{b}b_g{g}"
    if kind == "actual":
        return "realized (what was evaluated)"
    if kind == "symmetric":
        return "not applicable: the study used asymmetric grids"
    if kind == "zero_fp16":
        return "feasible (fp16 holds any rounded zero); scale-precision caveat below"
    measured = method == "RTN" and zstats is not None and key in zstats
    if kind == "zero_bbit":
        if measured:
            z = zstats[key]
            n_out = z["zero_below_0"] + z["zero_above_maxq"]
            return ("feasible (0 out-of-range zeros measured)" if n_out == 0 else
                    f"INFEASIBLE without clamping: {n_out} of {z['n_groups']} groups ({100 * n_out / z['n_groups']:.4f}%) "
                    f"have zeros outside [0, {2 ** b - 1}] (range {z['zero_min']:.0f}..{z['zero_max']:.0f}); clamping changes "
                    f"{100 * z['frac_changed_clamped_zero']:.4f}% of reconstructed weights")
        return "UNMEASURED: unclamped zeros; feasible only if every group straddles 0 (needs checkpoint weights)"
    if kind == "zero_int8":
        if measured:
            z = zstats[key]
            ok = z["zero_min"] >= -128 and z["zero_max"] <= 127
            return f"{'feasible' if ok else 'INFEASIBLE'} (measured zero range {z['zero_min']:.0f}..{z['zero_max']:.0f})"
        return "UNMEASURED (needs checkpoint weights)"
    return ""


def main():
    pc = param_counts()
    zpath = OUT / "rtn_zero_point_stats.json"
    zstats = json.loads(zpath.read_text())["grids"] if zpath.exists() else None
    gb = lambda bits_expert: (pc["expert_weights"] * bits_expert / 8 + pc["non_expert_bf16"] * 2) / 1e9
    mx_bytes = pc["expert_weights"] * MXFP4_BITS / 8 + pc["non_expert_bf16"] * 2
    rows = []
    for method, b, g, tags, status in CONFIGS:
        for name, bits, kind in schemes(b, g):
            rows.append(dict(method=method, bits=b, group=g, precision_tags=tags, status=status, representation=name,
                             bits_per_expert_weight=bits, vs_mxfp4=bits - MXFP4_BITS,
                             at_or_above_mxfp4=bits >= MXFP4_BITS - 1e-12,
                             expert_GB=pc["expert_weights"] * bits / 8 / 1e9, whole_model_GB=gb(bits),
                             feasibility=feasibility(method, b, g, kind, zstats)))
    for name, bits in [("MXFP4 release (native)", MXFP4_BITS), ("BF16 upcast baseline", 16.0)]:
        rows.append(dict(method="reference", bits=None, group=32 if "MXFP4" in name else None, precision_tags="native / bf16",
                         status="released / evaluated", representation=name, bits_per_expert_weight=bits,
                         vs_mxfp4=bits - MXFP4_BITS, at_or_above_mxfp4=bits >= MXFP4_BITS - 1e-12,
                         expert_GB=pc["expert_weights"] * bits / 8 / 1e9, whole_model_GB=gb(bits), feasibility="realized"))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "effective_bits.csv", index=False)
    (OUT / "effective_bits.txt").write_text(report(df, pc, mx_bytes, zstats))
    print("wrote", OUT / "effective_bits.csv", OUT / "effective_bits.txt")


def report(df, pc, mx_bytes, zstats):
    L = ["# Task 2: effective bits per expert weight", "",
         "Generated by `ihc/revision2/effective_bits.py` (+ `rtn_zero_points.py` for the measured RTN rows).", "",
         "**Every evaluated checkpoint stores the dequantized expert weights as dense BF16 (16 bits per weight).** The",
         "bit widths in the paper are *nominal grid precisions*: each expert weight takes one of 2^b values per group, but",
         "no packed format was implemented, so the memory savings below are **theoretical and were neither realized nor",
         "benchmarked**. Only the MoE expert weights (gate_up_proj, down_proj) were quantized; attention, router,",
         "embeddings, LM head, norms and expert biases stay BF16.", "",
         f"Parameter counts (from the HF config): expert weights {pc['expert_weights'] / 1e9:.3f}B, other parameters "
         f"{pc['non_expert_bf16'] / 1e9:.3f}B, total {pc['total'] / 1e9:.3f}B. Check: MXFP4 experts + BF16 rest = "
         f"{mx_bytes / 1e9:.3f} GB vs. the release index total_size {HF_INDEX_TOTAL_SIZE / 1e9:.3f} GB "
         f"(difference {100 * (mx_bytes - HF_INDEX_TOTAL_SIZE) / HF_INDEX_TOTAL_SIZE:+.2f}%).", "",
         "## Bits per expert weight", "",
         "| method | grid | status | stored | b-bit zero | int8 zero | fp16 zero (paper) | symmetric ref. | >= MXFP4 (4.25)? |",
         "|---|---|---|---|---|---|---|---|---|"]
    for (m, b, g), x in df[df.method != "reference"].groupby(["method", "bits", "group"], sort=False):
        v = x.set_index(x.representation.str.split(":").str[0] + ":" + x.representation.str.split(":").str[1].str[:12])
        bpw = x.bits_per_expert_weight.values
        flag = ", ".join(n for n, bb in zip(["b-bit", "int8", "fp16"], bpw[1:4]) if bb >= MXFP4_BITS - 1e-12) or "no"
        L.append(f"| {m} | {int(b)}b/g{int(g)} | {x.status.iloc[0]} | 16 | {bpw[1]:.3f} | {bpw[2]:.3f} | {bpw[3]:.3f} | {bpw[4]:.3f} | {flag} |")
    L += ["", "MXFP4 = 4.250 bits per expert weight. 'b-bit zero' requires every zero point in [0, 2^b - 1] (see feasibility).", "",
          "## Whole-model footprint (theoretical, GB = 1e9 bytes)", "",
          "| method | grid | packed, fp16 scale + fp16 zero | packed, fp16 scale + int8 zero | as stored (BF16) | MXFP4 release |",
          "|---|---|---|---|---|---|"]
    mx = df[df.representation == "MXFP4 release (native)"].whole_model_GB.iloc[0]
    for (m, b, g), x in df[df.method != "reference"].groupby(["method", "bits", "group"], sort=False):
        w = x.whole_model_GB.values
        L.append(f"| {m} | {int(b)}b/g{int(g)} | {w[3]:.2f} | {w[2]:.2f} | {w[0]:.2f} | {mx:.2f} |")
    L += ["", "## Feasibility of the packed representations", ""]
    for (m, b, g), x in df[(df.method != "reference")].groupby(["method", "bits", "group"], sort=False):
        f = x.set_index("representation").feasibility
        L.append(f"- **{m} {int(b)}b/g{int(g)}**: b-bit zero: {f.iloc[1]}; int8 zero: {f.iloc[2]}.")
    L += ["", "## Scale precision", ""]
    if zstats:
        chk = []
        for b in (2, 4):
            mp = OUT.parent / "meta" / f"rtn-w{b}-g32.json"
            if mp.exists() and f"{b}b_g32" in zstats:
                rec = json.loads(mp.read_text())["weight_rel_err_vs_native"]["median"]
                got = zstats[f"{b}b_g32"]["weight_rel_err_vs_native"]["median"]
                chk.append(f"RTN {b}b/g32: recomputed {got:.6f} vs recorded {rec:.6f} (|diff| {abs(got - rec):.1e}, "
                           f"{'MATCH to 4 decimals' if abs(got - rec) < 5e-5 else 'MISMATCH'})")
        L += ["Measured for RTN on the native weights (`rtn_zero_point_stats.json`). Decoding check against the recorded",
              "`weight_rel_err_vs_native` medians in `results/meta/`: " + "; ".join(chk) + ".", "",
              "| grid | weight rel. err (median) | scales < fp16 min normal | max rel. scale error in fp16 | weights changed (fp16 scale) | weights changed (bf16 scale) | zeros out of b-bit range |",
              "|---|---|---|---|---|---|---|"]
        for k, z in zstats.items():
            L.append(f"| {k} | {z['weight_rel_err_vs_native']['median']:.4f} | {100 * z['frac_scale_below_fp16_normal']:.4f}% | "
                     f"{z['max_rel_scale_err_fp16']:.2e} | {100 * z['frac_changed_fp16_scale']:.3f}% | {100 * z['frac_changed_bf16_scale']:.3f}% | "
                     f"{100 * (z['zero_below_0'] + z['zero_above_maxq']) / z['n_groups']:.4f}% |")
        L += ["", "'weights changed' = fraction of expert weights whose stored BF16 value differs if the float32 scale is",
              "rounded to fp16 (or bf16) before dequantization. A non-zero fraction means the packed format would not",
              "reproduce the evaluated checkpoint bit-for-bit; the evaluated behaviour is that of the BF16-stored values.", ""]
    else:
        L += ["`rtn_zero_point_stats.json` not present: RTN zero-point range and scale representability are UNMEASURED.", ""]
    L += ["GPTQ (grids from error-updated weights), Block-AP (learned scales and zero points) and E2E-QP (float32 trained",
          "step sizes, frozen rounded zeros) are **unmeasured**: they need the checkpoint weights on the Modal volume",
          "`ihc-checkpoints`, which is not accessible from this workspace. E2E-QP's trained scales are float32 parameters;",
          "storing them in 16 bits would change reconstructed weights by up to 2^-11 relative (fp16) before the BF16 rounding",
          "that was actually applied.", "",
          "## Configurations at or above MXFP4 precision", ""]
    hi = df[(df.method != "reference") & df.at_or_above_mxfp4 & ~df.representation.str.startswith("as stored")]
    for r in hi.itertuples():
        L.append(f"- {r.method} {int(r.bits)}b/g{int(r.group)}, {r.representation}: {r.bits_per_expert_weight:.3f} bits")
    L += ["", "Every *evaluated* checkpoint (16 bits) exceeds MXFP4 (4.25) as stored.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
