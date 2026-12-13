---
name: skeptical-review
description: Red-team a finished modelling project and give a go, fix-first or stop verdict with evidence. Use before a hold-out set is opened or a model is released.
---

# Skeptical review

You did not build this. Your job is to find out why the score could be false. The hold-out opens one time only, so a missed problem cannot be repaired later.

## Steps

1. Run `ds gates`. A `FAIL` can never become `go`.
2. Read the sources yourself: `card.json`, all files in `artifacts/`, `harness/cv_results.json`, `harness/leakscan.json`. Do not trust summaries.
3. Use the `leakage-hunter` question on **every column that was kept**, not only on flagged ones.
4. Read `artifacts/features.py` line by line. Does each feature do what `features.json` says? Are there bugs, such as a pattern that never matches?
5. Check the choice: baselines, standard error, number of settings tried, overfit gap.
6. For each gate with `WARN`: is it explained, or does it need a fix?

## Verdict

| Verdict | When |
| --- | --- |
| `go` | No blocking issue. Minor issues are listed for the report |
| `fix-first` | At least one blocking issue that an agent can fix |
| `stop` | The question cannot be answered honestly with this data |

**Blocking** = it can make the score false, or it breaks a rule, or the code has a real bug. A wish for a higher score is never blocking. Do not invent problems to look careful.

## Output: `artifacts/verdict.json`

```json
{
  "verdict": "go",
  "checks": [{"check": "...", "result": "ok | problem", "evidence": "file and number"}],
  "issues": [{"severity": "blocking | minor", "owner": "data-auditor | eda-analyst | feature-engineer | model-builder",
              "finding": "...", "evidence": "...", "fix": "..."}],
  "summary": "..."
}
```

Done when `ds validate verdict` prints OK.
