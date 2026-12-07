"""Spawn the revision quantization runs on the deployed app (survive laptop sleep). Prints call ids.

  modal deploy ihc/quantize_oss_modal.py
  python ihc/launch_revision_quant.py dry      # 1-layer checks of the new code paths
  python ihc/launch_revision_quant.py run      # the real runs
Then, once Block-AP c4nl has finished:  save_blockap_only(calib="c4nl")  (see README).
"""
import json
import sys

import modal

APP = "ihc-quantize-oss"
gptq = modal.Function.from_name(APP, "build_gptq")
eqat = modal.Function.from_name(APP, "build_eqat")

if sys.argv[1] == "dry":
    jobs = {"gptq_c4nl_dry": gptq.spawn(bits=2, calib="c4nl", dry_layers=1, n_packed=32),
            "gptq_syschat_cs1_dry": gptq.spawn(bits=2, calib="syschat", seed=1, dry_layers=1),
            "blockap_c4nl_dry": eqat.spawn(bits=2, calib="c4nl", dry_layers=1, blockap_only=True)}
else:
    jobs = {"blockap_c4nl": eqat.spawn(bits=2, calib="c4nl", blockap_only=True),   # ~80 min
            "gptq_c4nl": gptq.spawn(bits=2, calib="c4nl")}                          # 2.1M tokens
    for c in ("syschat", "chat_nosys"):
        for s in (1, 2):
            jobs[f"gptq_{c}_cs{s}"] = gptq.spawn(bits=2, calib=c, seed=s)          # ~6 min each
print(json.dumps({k: v.object_id for k, v in jobs.items()}, indent=1))
