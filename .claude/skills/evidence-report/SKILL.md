---
name: evidence-report
description: Write a short, honest model report in which every number has a source file. Use after the hold-out is scored.
---

# Evidence report

Write `artifacts/report.md` for a reader who knows data science but not this project. One to two pages.

## Sections

1. **Answer first**: the question, the chosen model, the hold-out result with its 95 % interval, next to the baselines.
2. **Data**: rows, split, what was excluded and why.
3. **Features and models**: what was tried, how many settings, why this one.
4. **Results table**: CV and hold-out side by side, with several metrics.
5. **Can you trust it?**: the gates, the warnings, and CV against hold-out.
6. **Where it fails**: the subgroups in `results.json`, with sizes.
7. **Limits and next steps.**

## Rules

- Copy numbers from `harness/*.json` and `artifacts/*.json`. Do not calculate new ones. If a difference is not in a file, show both numbers and no difference.
- The main result is the hold-out, not CV. Give the interval.
- If the gain over the simple baseline is small, say so in the first paragraph.
- Say "is linked to", not "causes".
- Show 2 to 4 figures with relative paths: `figures/name.png`. Look at the files in `artifacts/figures/` first.

Done when `ds claims` prints OK. It checks that each number has a source.
