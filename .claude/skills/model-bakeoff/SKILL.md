---
name: model-bakeoff
description: Compare a small set of models fairly against baselines with stratified cross-validation, then pick with the one-standard-error rule. Use for model selection on tabular classification.
---

# Model bake-off

You choose the candidates. The harness does the measuring: the same folds, the same pipeline and the same metrics for all of them.

## Steps

1. Read `artifacts/plan.json` and `artifacts/features.json`.
2. Write `artifacts/model_plan.json` with 2 to 8 candidates. Include at least one `logistic_regression`.

```json
{
  "primary_metric": "the one from plan.json",
  "candidates": [
    {"name": "logit_c1", "estimator": "logistic_regression", "params": {"C": 1.0}, "why": "..."}
  ]
}
```

   Estimators: `logistic_regression`, `random_forest`, `extra_trees`, `hist_gradient_boosting`. `params` are scikit-learn parameters. Seeds are locked.

3. Run `ds train`. It also scores two baselines. You have a small number of runs, and the ledger records each one.
4. Read the table:
   - Look at the gap between `train_auc` and the CV score. A big gap means memorising.
   - Compare with the standard error. A lead that is smaller than one standard error is noise.
5. At most two more rounds. Each round needs a reason from the last table, not "try more".
6. Choose. Start from `recommended` (the simplest model within one standard error of the best). You can pick another model that is within one standard error if you give a reason.

## Output: `artifacts/model_choice.json`

```json
{"chosen": "candidate name", "reason": "...", "runner_up": "...", "what_did_not_help": "..."}
```

The chosen name must be in the **last** `ds train` table. Done when `ds validate model_choice` prints OK.
