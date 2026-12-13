PY ?= python
.DEFAULT_GOAL := figures

# Everything the final manuscript reports, from committed scores and recorded GPU outputs (laptop, no GPU).
paper: figures data revision2

# Original-experiment tables and figures, from the committed per-prompt scores (laptop, no GPU).
figures:
	$(PY) ihc/reproduce.py

# Same, plus the supplementary analyze.py tables.
all:
	$(PY) ihc/reproduce.py --all

# Public datasets -> data/ (checked against data/SHA256SUMS).
data:
	bash scripts/fetch_data.sh

# Raw responses (GitHub Release) -> re-run the IHEval checkers -> scored/, then the figures.
score: data
	bash scripts/fetch_responses.sh
	$(PY) ihc/score.py responses/gpt-oss-20b__*.jsonl
	$(PY) ihc/reproduce.py

# Revision 2 analyses from saved inputs only (no GPU, no API; Task 4 needs `make data`); unit tests.
revision2:
	$(PY) ihc/revision2/run_all.py

# Revision 2 raw outputs (GitHub Release v1.2): Task 5 judge outputs and key, raw generations.
revision2-responses:
	bash scripts/fetch_revision2_responses.sh

test-revision2:
	$(PY) ihc/revision2/tests/test_revision2.py

test: data
	$(PY) ihc/tests/test_pipeline.py

.PHONY: paper figures all data score test revision2 revision2-responses test-revision2
