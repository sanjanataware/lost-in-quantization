"""Spawn revision-2 orchestrator stages on the DEPLOYED app (independent of this machine once spawned).

  modal deploy ihc/revision2/modal_pipeline.py
  python ihc/revision2/launch_deployed.py task4 task10
"""
import sys

import modal

f = modal.Function.from_name("ihc-revision2-pipeline", "orchestrate")
for stage in sys.argv[1:] or ["task4"]:
    call = f.spawn(stage)
    print(stage, call.object_id, flush=True)
