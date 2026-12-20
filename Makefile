.PHONY: prepare dq score report all

PYTHON ?= python
REPO_URL ?= https://github.com/asty-data/ai-analytics-audit

prepare:
	$(PYTHON) src/prepare.py
	$(PYTHON) src/reference_sql.py
	$(PYTHON) src/reference_pandas.py
	$(PYTHON) src/variants.py
	$(PYTHON) src/profile.py data/online_retail_ii.csv > out/passport.md
	$(PYTHON) src/traps_impact.py

dq:
	$(PYTHON) -m pytest -v

eval:
	$(PYTHON) src/eval_harness.py --modes baseline,analyst_skill,pipeline --runs 2

score:
	$(PYTHON) src/score.py
	$(PYTHON) src/figures.py

report:
	$(PYTHON) src/build_report.py $(REPO_URL)

all: prepare dq score report
