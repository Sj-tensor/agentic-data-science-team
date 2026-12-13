---
name: run-ds-team
description: Run the whole multi-agent data science team on a dataset, from raw data to a hold-out score and a report. Use when the user asks to run the team, or to analyse Titanic, Adult income or another registered dataset end to end.
---

# Run the data science team

1. Check the dataset name in `dsteam/datasets.py`. To add one, add a `Dataset` entry with neutral column descriptions.
2. Run:

```bash
.venv/bin/python -m dsteam.orchestrator titanic
```

3. If it stops half way, run the same command with `--resume`. Finished stages are not repeated.
4. Read `runs/<dataset>/artifacts/report.md` and `runs/<dataset>/harness/results.json`.

Do not run a finished dataset again to get a better score. That turns the hold-out into a training signal. The orchestrator refuses unless you pass `--new-run`, and the new run is recorded in `runs/HOLDOUT_LOG.md`.
