---
name: leakage-hunter
description: Adversarial search for target leakage, time-travel columns, missingness leaks, group leaks and preprocessing leaks in tabular data. Use when auditing columns, reviewing features, or when a score looks too good.
---

# Leakage hunter

Assume that the dataset has a leak, and try to prove it.

## The one question

> At the decision time in `plan.json`, would a real person be able to fill in this cell?

If the answer is "only after the result is known", the column is a leak. It does not matter how much it helps.

## Steps

1. Run `ds leakscan`. For each column it shows the AUC of that column alone, and the AUC of "is this cell blank?".
2. **Flagged columns** (0.85 or more) need a decision: exclude them, or put them in `kept_suspicious` with evidence about *time*, not about score.
3. **Do not stop at the flags.** A leak can be weak, sparse, or cover only a few rows. Ask the one question for every column in the card, also for those with a low AUC.
4. Look for these patterns:

| Pattern | Sign |
| --- | --- |
| Result recorded in another column | One column alone almost solves the task |
| Filled in after the event | Blank for nearly all rows of one class |
| Group leak | The same family, customer or ticket is in many rows |
| Statistics from other rows | A feature changes when other rows are removed |
| Target in disguise | A column that is calculated from the target |

5. For a leak, write the mechanism: *who* writes this value, and *when*.

## Strong is not the same as leaky

A column can be strong and legal. Do not exclude it only because of its AUC. Judge the time, then write the reason down.
