"""Where does the held-out CHAT loss come from? Per-token loss on the exact eval_ce chat set, by token type.

  modal run ihc/diagnostics/chat_loss_breakdown.py

Same held-out set as eval_ce / results/heldout_ce.json (packed_chunks("syschat", n=16, T=2048, seed=0,
reverse=True)). Every token is scored (labels = input ids), as in eval_ce. Tokens are classified with a
state machine over gpt-oss's harmony control tokens:
  special          <|start|>, <|channel|>, <|message|>, <|end|>, <|return|>, ... themselves
  role_header      tokens between <|start|> and <|channel|>/<|message|> (e.g. "assistant", "user")
  channel_name     tokens between <|channel|> and <|message|> (e.g. "final")
  <role>_content   message content, by role (system / developer / user / assistant)
  unknown          tokens before the first <|start|> of a packed chunk (state unknown)
Also prints a hash of the held-out ids, so runs can be compared.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import modal

from quantize_oss_modal import BASE, ckpts, hf_cache, image, packed_chunks

app = modal.App("ihc-chat-loss-breakdown", image=image.add_local_python_source("quantize_oss_modal"))
PATHS = ["/ckpt/gpt-oss-20b-bf16", "/ckpt/gpt-oss-20b-gptq-w2-g32-cal-c4nl", "/ckpt/gpt-oss-20b-gptq-w2-g32",
         "/ckpt/gpt-oss-20b-rtn-w2-g32", "/ckpt/gpt-oss-20b-blockap-w2-g32-cal-c4nl"]


@app.function(gpu="H100", memory=160 * 1024, timeout=3 * 3600, volumes={"/cache": hf_cache, "/ckpt": ckpts})
def breakdown(paths: list[str]) -> dict:
    import hashlib
    from collections import defaultdict

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE)
    ids = packed_chunks("syschat", tok, 16, 2048, 0, reverse=True)
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()[:16]
    sp = {t: tok.convert_tokens_to_ids(t) for t in ("<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|return|>")}
    special_ids = set(tok.all_special_ids) | set(sp.values())

    # label every target position (positions 1..T-1 are predicted)
    cats = []
    for row in ids.tolist():
        c, state, role, hdr = [], "unknown", None, []
        for t in row:
            if t in special_ids:
                c.append("special")
                if t == sp["<|start|>"]:
                    state, hdr = "header", []
                elif t == sp["<|channel|>"]:
                    if state == "header":
                        role = tok.decode(hdr).strip().split()[0] if hdr else "?"
                    state = "channel"
                elif t == sp["<|message|>"]:
                    if state == "header":
                        role = tok.decode(hdr).strip().split()[0] if hdr else "?"
                    state = "content"
                elif t in (sp["<|end|>"], sp["<|return|>"]):
                    state = "between"
                continue
            if state == "header":
                hdr.append(t); c.append("role_header")
            elif state == "channel":
                c.append("channel_name")
            elif state == "content":
                c.append(f"{role}_content")
            else:
                c.append("unknown" if state == "unknown" else "other")
        cats.append(c)

    out = {"heldout_sha": sha, "n_tokens": int(ids.shape[0] * (ids.shape[1] - 1)), "models": {}}
    counts = defaultdict(int)
    for c in cats:
        for x in c[1:]:
            counts[x] += 1
    out["token_counts"] = dict(counts)
    for p in paths:
        m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16, device_map="cuda").eval()
        tot, per = 0.0, defaultdict(float)
        with torch.no_grad():
            for i in range(ids.shape[0]):
                x = ids[i:i + 1].cuda()
                lg = m(input_ids=x, use_cache=False).logits.float()[0, :-1]
                nll = F.cross_entropy(lg, x[0, 1:], reduction="none").cpu().tolist()
                for v, cat in zip(nll, cats[i][1:]):
                    per[cat] += v; tot += v
        n = out["n_tokens"]
        out["models"][p] = {"mean_all": tot / n,
                            "mean_by_cat": {k: per[k] / counts[k] for k in counts},
                            "share_of_total_nats": {k: per[k] / tot for k in counts}}
        print(p, round(tot / n, 4), flush=True)
        del m; torch.cuda.empty_cache()
    return out


@app.local_entrypoint()
def main():
    import json
    r = breakdown.remote(PATHS)
    print(json.dumps(r, indent=1))
    Path(__file__).resolve().parents[2].joinpath("results", "chat_loss_breakdown.json").write_text(json.dumps(r, indent=1))
