---
name: honest-eda
description: Explore training data with plots and tables, and hand over a short list of findings with evidence. Use after the data audit and before feature engineering.
---

# Honest EDA

Explore the **training rows only**. Each finding must change what somebody does next. If it does not, leave it out.

## Steps

1. Read `artifacts/plan.json`, `artifacts/audit.json` and `harness/profile.json`.
2. Make one script with the Write tool: `artifacts/scripts/eda.py`. In a separate step, run it with `ds run artifacts/scripts/eda.py`. Load rows with `pd.read_csv("data/train.csv")`.
   - Do not analyse columns in `excluded_columns`, except to confirm a leak.
   - Save 3 to 5 plots to `artifacts/figures/eda_*.png` (dpi 130). Each plot answers one question, and the title states the answer.
   - Print the numbers that you will quote.
3. Look at your plots with the Read tool. Fix labels that overlap.
4. For each finding give: what, the number, the group size, and what to do with it.

## Traps

- **Small groups.** A rate from fewer than 30 rows is a hint, not a finding. Give the size.
- **Many looks.** If you check 40 cuts of the data, some will look special by luck. Say how many you checked.
- **Cause.** You see links, not causes. Do not write "because of".

## Output: `artifacts/eda.json`

```json
{
  "findings": [{"finding": "...", "evidence": "numbers with group size", "action": "..."}],
  "feature_ideas": [{"idea": "...", "why": "...", "row_safe": true}],
  "cuts_checked": 12
}
```

Done when `ds validate eda` prints OK.
