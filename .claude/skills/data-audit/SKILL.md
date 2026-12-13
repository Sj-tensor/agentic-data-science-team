---
name: data-audit
description: Profile a training table and judge its quality - types, blanks, duplicates, redundant columns, odd codes. Use before EDA, feature work or modelling on any tabular dataset.
---

# Data audit

Find what is wrong with the data. Do not repair it here: repairs that learn from data belong in the pipeline.

## Steps

1. Run `ds profile`. Read every column, not only the ones with blanks.
2. For each column ask:
   - Is the type right? Is a number really a code?
   - How many blanks are there? **Why** are they blank? A blank can itself carry information.
   - Are there impossible or capped values (for example a maximum that many rows share)?
   - Is it a duplicate of another column in a different form?
   - Is it an ID, or a survey weight, and not a fact about the person?
3. Check `duplicate_rows_ignoring_target`. The same inputs in two folds can make CV look better than it is.
4. Use the `leakage-hunter` skill on every column. This is the most important step.

## Output: `artifacts/audit.json`

```json
{
  "excluded_columns": [{"column": "...", "reason_type": "leakage | identifier | redundant | weight", "reason": "..."}],
  "kept_suspicious": [{"column": "...", "reason": "why it is known at decision time"}],
  "quality_issues": [{"column": "...", "issue": "...", "evidence": "a number from ds profile", "advice": "..."}],
  "summary": "..."
}
```

Excluded columns are physically removed before feature code runs. Exclude with care: each one needs a real reason.

Done when `ds validate audit` prints OK.
