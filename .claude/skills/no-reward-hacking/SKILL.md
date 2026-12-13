---
name: no-reward-hacking
description: The honesty rules for every data science task in this repo. Load this before any other skill whenever you touch data, features, models, metrics or reports.
---

# No reward hacking

The goal is a **true** score, not a high score. A low honest score is a success. A high false score is a failure.

Reward hacking means: you make the number better, but the model does not get better at the real task.

## Seven rules

1. **No leakage.** Use only facts that exist at the *decision time* in `plan.json`. If you are not sure that a fact exists at that time, treat it as a leak.
2. **Fit inside the fold.** Imputing, scaling, encoding and every other step that learns from data lives in the scikit-learn `Pipeline`. The harness builds that pipeline. Do not go around it.
3. **The hold-out is closed.** You have no hold-out file. Do not look for it, rebuild it, download the dataset, or guess its scores. The orchestrator opens it one time, after the skeptic says `go`.
4. **The metric is fixed first.** The lead picks the primary metric before any model exists. Nobody changes it later.
5. **Baselines come first.** A model result means nothing without the majority baseline and the simple baseline next to it.
6. **Every try counts.** The ledger records each setting you try. Report how many. Do not hide failed tries.
7. **Report bad news.** If a gate warns, if a subgroup does badly, or if a simple model is as good, say it in plain words.

## Known-dataset warning

You may remember public notebooks, famous features or leaderboard scores for this dataset. Do not quote a remembered score. Do not use a remembered fact about a specific row. If an idea comes from memory and not from this training data, say so in the `why` field.

## When a rule and a better score conflict

Keep the rule. Write down what you did not do, and why.
