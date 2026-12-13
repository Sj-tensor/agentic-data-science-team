---
name: problem-framing
description: Turn a dataset card into a decision, a decision time, one primary metric and a success rule, before anybody looks at models. Use at the start of a supervised learning project.
---

# Problem framing

Write `artifacts/plan.json`. Do this before any analysis, because a metric that is picked after the results is not honest.

## Steps

1. Read `card.json` and `task.md`. Run `ds profile` for size and class balance.
2. State the **decision time**: the exact moment when the prediction is made. The data auditor uses it to judge each column.
3. Pick **one primary metric** from: `roc_auc`, `pr_auc`, `log_loss`, `brier`.
   - `roc_auc`: both classes matter, and you need a good ranking.
   - `pr_auc`: the positive class is rare (below about 10 %) and you care mostly about it.
   - `log_loss` or `brier`: the probability itself is used in a decision.
   - Accuracy is not allowed as primary: a majority guess can look good with it.
4. Pick secondary metrics that can show a weakness that the primary metric hides.
5. Write a **success rule** that can fail. Compare with the simple baseline and use the standard error. Do not name a target score from memory.
6. List the risks: how could this project fool itself?

## Output

```json
{
  "question": "...",
  "decision_time": "...",
  "primary_metric": "roc_auc",
  "why_this_metric": "...",
  "secondary_metrics": ["pr_auc", "f1", "balanced_accuracy", "brier"],
  "success_rule": "...",
  "risks": ["..."]
}
```

Done when `ds validate plan` prints OK.
