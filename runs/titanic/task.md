# Task

**Titanic passenger survival.** Which passengers survive the sinking of the Titanic?

- Target column: `survived` (1 = yes). Positive rate in the training rows: 0.382.
- The prediction is made at this moment: The moment the ship leaves its last port, before any accident.
- Training rows: 1047 in `data/train.csv`. The hold-out rows are not in this workspace.

## Where things are

| Path | What | Who writes it |
| --- | --- | --- |
| `card.json` | Column descriptions and types | orchestrator |
| `data/train.csv` | Training rows | nobody (read-only) |
| `harness/` | Measured results | the `ds` tool only |
| `artifacts/` | Your team's work | agents, each only its own files |

## The `ds` command

`ds` is the only shell command that works. You are already in the workspace root. Run one `ds` command in each Bash call: no `cd`, no `cat`, no pipes, no `>`, no heredocs, no `python`. Other shell commands are refused.

Make and change files with the Write and Edit tools. Read files with the Read tool. You can write only the files that your role owns.

`ds profile` · `ds leakscan` · `ds run <script.py>` · `ds checkfeatures` · `ds train` · `ds gates` · `ds validate <plan|audit|eda|features|model_plan|model_choice|verdict>` · `ds claims`
