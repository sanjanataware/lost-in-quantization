"""Task 2 (empirical part): RTN zero-point range and scale representability on the NATIVE gpt-oss-20b expert weights.

  python ihc/revision2/rtn_zero_points.py --weights <dir with model-0000{0,1,2}-of-00002.safetensors>
      -> results/revision2/rtn_zero_point_stats.json   (committed, so `make revision2` does not need the 13.8 GB weights)

CPU only. Decodes MXFP4 exactly as transformers' convert_moe_packed_tensors (FP4 E2M1 LUT, E8M0 scale 2**(s-127)),
then re-runs ihc/quantize_oss_modal.rtn() arithmetic in float32 numpy (same IEEE ops, round-half-to-even like torch):
  scale = max((hi - lo) / maxq, 1e-12); zero = round(-lo / scale)   [unclamped]; q = clip(round(w/scale) + zero, 0, maxq)
Per (bits, group) it records:
  * zero points outside [0, 2^b - 1] (a b-bit zero cannot hold them), min/max zero;
  * groups that do not straddle 0 (the analytic condition for an out-of-range min-max zero);
  * scales that underflow fp16 (below the smallest normal 6.1e-5 / smallest subnormal 6.0e-8);
  * bit-exactness: fraction of weights whose stored BF16 value changes if the scale is stored in fp16 or bf16 instead
    of float32, and if zeros are clamped to [0, 2^b - 1];
  * relative weight error vs native (median over the 48 expert tensors): a DECODING CHECK against results/meta/*.json.
Only RTN is measurable from public weights: GPTQ grids come from error-updated weights, and Block-AP / E2E-QP zeros and
scales are trained; those need the checkpoints (Modal volume ihc-checkpoints), so they are reported as unmeasured.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "results" / "revision2" / "rtn_zero_point_stats.json"
FP4 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float32)
GRIDS = [(4, 32), (3, 32), (3, 192), (2, 8), (2, 16), (2, 32), (2, 192)]


def decode_mxfp4(blocks: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """blocks uint8 [E, R, G, 16], scales uint8 [E, R, G] -> float32 [E, R, G*32] (rows = outputs, cols = inputs)."""
    lo, hi = FP4[blocks & 0x0F], FP4[blocks >> 4]
    v = np.empty(blocks.shape[:-1] + (32,), np.float32)
    v[..., 0::2], v[..., 1::2] = lo, hi
    v = np.ldexp(v, (scales.astype(np.int32) - 127)[..., None])
    return v.reshape(*blocks.shape[:2], -1)


def to_bf16(x: np.ndarray) -> np.ndarray:
    """float32 -> bfloat16 (round to nearest even), returned as float32."""
    u = x.astype(np.float32).view(np.uint32)
    r = ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) & np.uint32(0xFFFF0000)).astype(np.uint32)
    return r.view(np.float32)


def rtn_parts(x: np.ndarray, bits: int, group: int):
    """x [R, I] rows = outputs, groups along inputs (same as rtn(): w.transpose(1,2) then groups along `in`)."""
    R, I = x.shape
    g = x.reshape(R, I // group, group)
    lo, hi = g.min(-1, keepdims=True), g.max(-1, keepdims=True)
    maxq = np.float32(2 ** bits - 1)
    scale = np.maximum((hi - lo) / maxq, np.float32(1e-12)).astype(np.float32)
    zero = np.round(-lo / scale).astype(np.float32)
    return g, lo, hi, scale, zero, maxq


def deq(g, scale, zero, maxq):
    q = np.clip(np.round(g / scale) + zero, 0, maxq)
    return ((q - zero) * scale).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--layers", type=int, default=24)
    args = ap.parse_args()
    from safetensors import safe_open

    files = sorted(args.weights.glob("model-0000*-of-00002.safetensors"))
    handles = [safe_open(str(f), "np") for f in files]
    where = {k: h for h in handles for k in h.keys()}
    acc = {f"{b}b_g{g}": dict(n_groups=0, zero_below_0=0, zero_above_maxq=0, zero_min=1e9, zero_max=-1e9,
                              groups_not_straddling_0=0, groups_constant=0, scale_below_fp16_normal=0,
                              scale_below_fp16_subnormal=0, n_weights=0, changed_fp16_scale=0, changed_bf16_scale=0,
                              changed_clamped_zero=0, max_rel_scale_err_fp16=0.0, rel_err=[])
           for b, g in GRIDS}
    t0 = time.time()
    for li in range(args.layers):
        for name in ("gate_up_proj", "down_proj"):
            key = f"model.layers.{li}.mlp.experts.{name}"
            blocks, scales = where[key + "_blocks"].get_tensor(key + "_blocks"), where[key + "_scales"].get_tensor(key + "_scales")
            num = {k: 0.0 for k in acc}; den = 0.0
            for e in range(blocks.shape[0]):
                w = decode_mxfp4(blocks[e:e + 1], scales[e:e + 1])[0]          # [R(out), I(in)]
                den += float((w.astype(np.float64) ** 2).sum())
                for b, gsz in GRIDS:
                    a = acc[f"{b}b_g{gsz}"]
                    g, lo, hi, s, z, maxq = rtn_parts(w, b, gsz)
                    d0 = to_bf16(deq(g, s, z, maxq))                           # what the checkpoint stores
                    num[f"{b}b_g{gsz}"] += float(((d0 - g).astype(np.float64) ** 2).sum())
                    a["n_groups"] += z.size; a["n_weights"] += g.size
                    a["zero_below_0"] += int((z < 0).sum()); a["zero_above_maxq"] += int((z > maxq).sum())
                    a["zero_min"] = min(a["zero_min"], float(z.min())); a["zero_max"] = max(a["zero_max"], float(z.max()))
                    a["groups_not_straddling_0"] += int(((lo > 0) | (hi < 0)).sum())
                    a["groups_constant"] += int((hi == lo).sum())
                    a["scale_below_fp16_normal"] += int((s < 6.103515625e-05).sum())
                    a["scale_below_fp16_subnormal"] += int((s < 5.960464477539063e-08).sum())
                    s16 = s.astype(np.float16).astype(np.float32)
                    a["max_rel_scale_err_fp16"] = max(a["max_rel_scale_err_fp16"], float(np.max(np.abs(s16 - s) / s)))
                    a["changed_fp16_scale"] += int((to_bf16(deq(g, s16, z, maxq)) != d0).sum())
                    a["changed_bf16_scale"] += int((to_bf16(deq(g, to_bf16(s), z, maxq)) != d0).sum())
                    zc = np.clip(z, 0, maxq)
                    if (zc != z).any():
                        a["changed_clamped_zero"] += int((to_bf16(deq(g, s, zc, maxq)) != d0).sum())
            for k in acc:
                acc[k]["rel_err"].append(float(np.sqrt(num[k] / den)))
        print(f"layer {li} done ({time.time() - t0:.0f}s)", flush=True)
    out = {}
    for k, a in acc.items():
        r = sorted(a.pop("rel_err"))
        a["weight_rel_err_vs_native"] = dict(median=r[len(r) // 2], min=r[0], max=r[-1], n_tensors=len(r))
        for c in ["zero_below_0", "zero_above_maxq", "groups_not_straddling_0", "groups_constant",
                  "scale_below_fp16_normal", "scale_below_fp16_subnormal"]:
            a[f"frac_{c}"] = a[c] / a["n_groups"]
        for c in ["changed_fp16_scale", "changed_bf16_scale", "changed_clamped_zero"]:
            a[f"frac_{c}"] = a[c] / a["n_weights"]
        out[k] = a
    meta = dict(source="openai/gpt-oss-20b (MXFP4 release), decoded on CPU", layers=args.layers,
                files={f.name: f.stat().st_size for f in files}, seconds=round(time.time() - t0))
    OUT.write_text(json.dumps(dict(meta=meta, grids=out), indent=1))
    print(json.dumps(out, indent=1)); print("wrote", OUT)


if __name__ == "__main__":
    main()
