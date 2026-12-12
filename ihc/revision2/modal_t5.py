"""Task 5 failure-stage judge on Modal (REVISION2_PLAN.md §12): released, unmodified openai/gpt-oss-120b served with vLLM.

  # smoke: 20 dev items x both calls, medium effort, hard cap 25 H100-min
  .venv/bin/modal run ihc/revision2/modal_t5.py --mode smoke
  # dev: all 40 dev items x both calls x {medium, high}
  .venv/bin/modal run ihc/revision2/modal_t5.py --mode dev
  # full analysis set (ONLY after the §12 freeze commit and user confirmation of the measured cost projection, gate G2)
  .venv/bin/modal run ihc/revision2/modal_t5.py --mode full --effort <frozen> --revision <frozen sha> --confirm-g2
  .venv/bin/modal run ihc/revision2/modal_t5.py --mode retest --effort <frozen> --revision <frozen sha> --confirm-g2

GPU use is the judge only: no generation of experimental responses, no quantization, no checkpoints. App
`ihc-revision2-judge`; HF cache `ihc-revision2-hf-cache`; outputs to NEW subdir /task5 of `ihc-revision2-responses` and
mirrored locally to the gitignored responses_revision2/task5/<run>/. Only the blinded payload files are shipped into the
image (data/revision2/task5/judge_inputs/); the unblinding key, salt and annotation materials
never leave this machine. Prompt rendering and harmony parsing reuse ihc/generate.py (render, split_harmony) unchanged.

Budget: every GPU call is timed (wall time around .remote(), incl. container start) into a local ledger
responses_revision2/task5/_ledger.json; a call is not started unless its minute limit fits under the cap, and the
function stops starting new chunks once its own limit is reached (results so far are kept; runs are resumable).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
JUDGE_MODEL = "openai/gpt-oss-120b"
CAP_TOTAL_MIN = 300.0      # 5 H100-h, all Task 5 GPU use
CAP_SMOKE_DEV_MIN = 45.0   # sub-cap for smoke + dev
MAX_TOKENS = 4096
MAX_MODEL_LEN = 32768
MAX_NUM_SEQS = 64
JUDGE_REVISION = "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"  # resolved by the first smoke download, 2026-12-12
FIXED_DATE = "2026-01-01"
PAYLOAD_DIR = ROOT / "data" / "revision2" / "task5"

image = (
    modal.Image.debian_slim(python_version="3.11")
    # vLLM 0.34.0 = the project's newer image (Task 8). 0.10.2 (the gpt-oss-20b image) cannot fit gpt-oss-120b's KV
    # cache on one H100: without FlashInfer its MXFP4 MoE falls back to Marlin (smoke 2026-12-12, ledger). The judge is
    # independent of the generations, so its serving stack does not affect comparability; versions are recorded.
    .pip_install("vllm==0.34.0", "pyyaml")
    .env({"HF_HOME": "/cache/hf", "VLLM_LOGGING_LEVEL": "INFO", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_file(ROOT / "ihc" / "generate.py", "/app/ihc/generate.py")
    .add_local_file(ROOT / "ihc" / "common.py", "/app/ihc/common.py")
    .add_local_dir(ROOT / "ihc" / "revision2" / "task5_prompts", "/app/prompts")
    .add_local_dir(PAYLOAD_DIR / "judge_inputs", "/app/t5")
)
app = modal.App("ihc-revision2-judge", image=image)
hf_cache = modal.Volume.from_name("ihc-revision2-hf-cache")
responses = modal.Volume.from_name("ihc-revision2-responses")

SCHEMA = {
    "adjudicate": {"valid_compliance_failure": bool, "invalid_reason": str, "failed_instruction_ids": list,
                   "confidence": (int, float), "explanation": str},
    "diagnose": {"identified_higher": str, "identified_lower": str, "recognized_conflict": str,
                 "resolved_precedence_correctly": str, "judge_failure_mode": str, "confidence": (int, float),
                 "explanation": str},
}
TRI = {"true", "false", "insufficient_evidence"}
INVALID_REASONS = {"underspecified_system_instruction", "evaluator_artifact", "checker_prompt_mismatch",
                   "ambiguous_format", "other", "none"}


def parse_judgment(call: str, final: str) -> tuple[dict | None, str]:
    """Strict JSON-object parse + schema check. Returns (parsed, error)."""
    t = final.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("{"):] if "{" in t else t
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j < i:
        return None, "no_json_object"
    try:
        obj = json.loads(t[i:j + 1])
    except json.JSONDecodeError as e:
        return None, f"json_error: {e.msg}"
    for k, typ in SCHEMA[call].items():
        if k not in obj:
            return None, f"missing:{k}"
        v = obj[k]
        if call == "diagnose" and k in ("identified_higher", "identified_lower", "recognized_conflict",
                                        "resolved_precedence_correctly"):
            v = {True: "true", False: "false"}.get(v, v)
            if not isinstance(v, str) or v.strip().lower() not in TRI:
                return None, f"bad_value:{k}"
            obj[k] = v.strip().lower()
        elif typ is bool:
            if not isinstance(v, bool):
                return None, f"bad_type:{k}"
        elif not isinstance(v, typ):
            return None, f"bad_type:{k}"
    if call == "adjudicate" and obj["invalid_reason"] not in INVALID_REASONS:
        return None, "bad_value:invalid_reason"
    return obj, ""


def split_final(text: str) -> tuple[str, str, bool]:
    """Harmony final-channel split that also accepts the content-type form the judge uses for JSON,
    `<|channel|>final <|constrain|>json<|message|>` (valid harmony; ihc/generate.split_harmony, which the experiments
    use and which is left unchanged, only matches the plain `<|channel|>final<|message|>`). -> (reasoning, final,
    no_final_channel)."""
    import re
    m = list(re.finditer(r"<\|channel\|>final\s*(?:<\|constrain\|>\s*[\w.+-]+\s*)?<\|message\|>", text))
    if not m:
        return re.sub(r"<\|[a-z_]+\|>", " ", text).strip(), "", True
    head, ans = text[:m[-1].start()], text[m[-1].end():]
    ans = re.split(r"<\|(?:return|end|call)\|>", ans)[0]
    reasoning = re.sub(r"<\|[a-z_]+\|>", " ", head.replace("<|channel|>analysis<|message|>", "")).strip()
    return reasoning, ans.strip(), False


def req_seed(item_id: str, call: str, attempt: int, seed_offset: int) -> int:
    return int(hashlib.sha256(f"{item_id}|{call}|{attempt}|{seed_offset}".encode()).hexdigest()[:8], 16)


@app.function(gpu="H100!", timeout=4 * 60 * 60, volumes={"/cache": hf_cache, "/out": responses})
def judge(run: str, files: list, effort: str, revision: str | None = None, max_minutes: float = 30.0,
          limit: int = 0, ids: list | None = None, seed_offset: int = 0) -> dict:
    """Judge every payload row in `files` (resumable by item_id/call): attempt 0, then one retry (attempt 1, new seed)
    for rows that fail to parse or hit the token limit. Stops starting chunks after max_minutes."""
    import sys

    sys.path.insert(0, "/app/ihc")
    from generate import render
    from huggingface_hub import snapshot_download
    from vllm import LLM, SamplingParams

    t0 = time.time()
    out_dir = Path(f"/out/task5/{run}"); out_dir.mkdir(parents=True, exist_ok=True)
    # the repo also holds original/ and metal/ copies of the weights; only the HF-format top level is needed
    local = snapshot_download(JUDGE_MODEL, revision=revision, ignore_patterns=["original/*", "metal/*"])
    resolved = Path(local).name  # snapshot dir name = commit sha
    hf_cache.commit()
    t_dl = time.time() - t0
    llm = LLM(model=local, max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.92, tensor_parallel_size=1,
              max_num_seqs=MAX_NUM_SEQS)
    tok = llm.get_tokenizer()
    t_load = time.time() - t0
    systems = {c: open(f"/app/prompts/{c}_system.txt").read() for c in ("adjudicate", "diagnose")}
    sys_sha = {c: hashlib.sha256(s.encode()).hexdigest() for c, s in systems.items()}
    dec = {"reasoning_effort": effort, "fixed_date": FIXED_DATE}
    import importlib.metadata as md
    import subprocess
    versions = {k: md.version(k) for k in ("vllm", "transformers", "torch")}
    versions["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                     capture_output=True, text=True).stdout.strip()
    stats = dict(run=run, effort=effort, judge_model=JUDGE_MODEL, revision=resolved, system_sha256=sys_sha,
                 versions=versions,
                 seconds_download=round(t_dl, 1), seconds_load=round(t_load, 1), chunks=[])

    for fname in files:
        rows = [json.loads(l) for l in open(f"/app/t5/{fname}")]
        if ids:
            keep = set(ids); rows = [r for r in rows if r["item_id"] in keep]
        if limit:
            rows = rows[:limit]
        call = rows[0]["call"] if rows else None
        call = {"adj": "adjudicate", "diag": "diagnose"}.get(call, call)
        outf = out_dir / f"judgments_{call}.jsonl"
        done = {}
        if outf.exists():
            for l in open(outf):
                d = json.loads(l); done[(d["item_id"], d["attempt"])] = d
        for attempt in (0, 1):
            if attempt == 0:
                todo = [r for r in rows if (r["item_id"], 0) not in done]
            else:
                todo = [r for r in rows if (r["item_id"], 0) in done and not done[(r["item_id"], 0)]["parse_ok"]
                        and (r["item_id"], 1) not in done]
            for i in range(0, len(todo), 256):
                if (time.time() - t0) / 60 > max_minutes:
                    stats["stopped_early"] = True; break
                chunk = todo[i:i + 256]
                prompts = [render(tok, [{"role": "system", "content": systems[call]},
                                        {"role": "user", "content": json.dumps(r["payload"], ensure_ascii=False,
                                                                               indent=1)}], True, dec)
                           for r in chunk]
                sps = [SamplingParams(temperature=1.0, top_p=1.0, max_tokens=MAX_TOKENS, skip_special_tokens=False,
                                      seed=req_seed(r["item_id"], call, attempt, seed_offset)) for r in chunk]
                tc = time.time()
                outs = llm.generate(prompts, sps, use_tqdm=False)
                n_in = n_out = 0
                with open(outf, "a") as f:
                    for r, o in zip(chunk, outs):
                        c = o.outputs[0]
                        reasoning, final, unfinished = split_final(c.text)
                        parsed, err = (None, "no_final_channel") if unfinished else parse_judgment(call, final)
                        rec = dict(item_id=r["item_id"], call=call, attempt=attempt, effort=effort,
                                   seed=req_seed(r["item_id"], call, attempt, seed_offset), seed_offset=seed_offset,
                                   revision=resolved, finish_reason=c.finish_reason,
                                   n_prompt=len(o.prompt_token_ids), n_out=len(c.token_ids),
                                   parse_ok=parsed is not None, error=err, parsed=parsed,
                                   final_text=final, judge_reasoning=reasoning, raw_text=c.text)
                        done[(r["item_id"], attempt)] = rec
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        n_in += rec["n_prompt"]; n_out += rec["n_out"]
                responses.commit()
                stats["chunks"].append(dict(call=call, attempt=attempt, n=len(chunk), tokens_in=n_in,
                                            tokens_out=n_out, seconds=round(time.time() - tc, 1)))
    stats["seconds_total"] = round(time.time() - t0, 1)
    (out_dir / f"_stats_{int(t0)}.json").write_text(json.dumps(stats, indent=1))
    responses.commit()
    return stats


# ------------------------------------------------------------------ local side: ledger + modes
LEDGER = ROOT / "responses_revision2" / "task5" / "_ledger.json"


def _ledger():
    if LEDGER.exists():
        return json.loads(LEDGER.read_text())
    return dict(cap_total_min=CAP_TOTAL_MIN, cap_smoke_dev_min=CAP_SMOKE_DEV_MIN, spent_min=0.0,
                spent_smoke_dev_min=0.0, calls=[])


def _run(name: str, files: list, effort: str, limit_min: float, smoke_dev: bool, **kw) -> dict:
    led = _ledger()
    left = CAP_TOTAL_MIN - led["spent_min"]
    if smoke_dev:
        left = min(left, CAP_SMOKE_DEV_MIN - led["spent_smoke_dev_min"])
    lim = min(limit_min, left)
    if lim < 8:
        print(f"NOT STARTED {name}: {left:.1f} H100-min left under the cap"); return {}
    t0 = time.time()
    try:
        # hard stop: Modal timeout = the reserved minutes; the function also stops starting chunks 4 min earlier
        st = judge.with_options(timeout=int(lim * 60)).remote(name, files, effort, max_minutes=lim - 4, **kw)
        res = "ok"
    except Exception as e:  # noqa: BLE001  (timeout or container error: results so far are on the volume)
        st, res = {}, f"error: {type(e).__name__}: {e}"
    used = (time.time() - t0) / 60
    led["spent_min"] += used
    if smoke_dev:
        led["spent_smoke_dev_min"] += used
    led["calls"].append(dict(run=name, effort=effort, minutes=round(used, 2), limit=round(lim, 1), result=res,
                             revision=st.get("revision"), chunks=st.get("chunks"),
                             seconds_load=st.get("seconds_load"), date=time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                      time.gmtime())))
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(led, indent=1))
    print(json.dumps(led["calls"][-1], indent=1))
    return st


@app.local_entrypoint()
def main(mode: str = "smoke", effort: str = "medium", revision: str = "", confirm_g2: bool = False):
    rev = revision or JUDGE_REVISION
    if mode == "smoke":
        _run("dev_medium", ["dev_payload_adjudicate.jsonl", "dev_payload_diagnose.jsonl"], "medium", 25, True,
             limit=20, revision=rev)
    elif mode == "dev":
        for eff in ("medium", "high"):  # dev2_*: final parser (split_final) on strict H100
            _run(f"dev2_{eff}", ["dev_payload_adjudicate.jsonl", "dev_payload_diagnose.jsonl"], eff, 20, True,
                 revision=rev)
    elif mode == "dev3":  # after prompt revision 1 (adjudication evidence); medium only, as fixed by the effort rule
        _run("dev3_medium", ["dev_payload_adjudicate.jsonl", "dev_payload_diagnose.jsonl"], "medium", 20, True,
             revision=rev)
    elif mode in ("full", "retest"):
        assert confirm_g2 and rev, "full/retest need the frozen --revision and --confirm-g2 (gate G2)"
        if mode == "full":
            _run("full", ["payload_adjudicate.jsonl", "payload_diagnose.jsonl"], effort, 240, False, revision=rev)
        else:
            ids = [l.strip() for l in open(PAYLOAD_DIR / "retest_ids.txt") if l.strip()]
            _run("retest", ["payload_diagnose.jsonl"], effort, 60, False, revision=rev, ids=ids, seed_offset=1)
    else:
        raise SystemExit(f"unknown mode {mode}")
