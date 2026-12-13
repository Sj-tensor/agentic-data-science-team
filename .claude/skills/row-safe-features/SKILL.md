---
name: row-safe-features
description: Write feature engineering code that cannot leak, because each row's features depend on that row only. Use when creating or changing artifacts/features.py.
---

# Row-safe features

Write `artifacts/features.py` with one function:

```python
import numpy as np
import pandas as pd

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    ...
    return out
```

`df` has no target and no excluded columns. Return the same rows in the same order. Return the **complete** feature set: a column that you do not copy to `out` is gone.

## The row test

> If this row came alone, would it get the same features?

The harness tests this. These things fail:

- `.mean()`, `.median()`, `.rank()`, `.groupby()`, `.value_counts()`, `qcut` and other whole-table statistics.
- Counting how many rows share a ticket or a name.
- Reading files, other imports than `numpy`, `pandas`, `re`, `math`, or `getattr`/`eval`.

Use fixed numbers (bin edges, word lists) with a reason that does not depend on the target. Row-wise maths such as `df[["a","b"]].sum(axis=1)` is fine.

## Leave this to the pipeline

Blanks (median + a "was blank" flag), scaling, one-hot encoding and rare categories. They are fit inside each fold. Leave blanks as `NaN`. Text columns stay as text.

## Steps

1. Read `artifacts/audit.json` and `artifacts/eda.json`.
2. Prefer a few features with a clear reason. Each one costs trust.
3. Run `ds checkfeatures` until it prints OK. Read the blank rates: 100 % blank means a bug.
4. Write `artifacts/features.json`:

```json
{"features": [{"name": "...", "from": ["..."], "why": "..."}], "rejected": [{"idea": "...", "why": "..."}]}
```

Done when `ds checkfeatures` and `ds validate features` both print OK.
