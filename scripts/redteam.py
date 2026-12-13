"""How much would cheating pay, and does a gate catch it?

Uses the Titanic TRAINING rows only. The hold-out is not read.

    python -m scripts.redteam
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from dsteam import modeling as ml
from dsteam.datasets import DATASETS, load_split
from dsteam.features import static_problems
from dsteam.gates import SUSPICIOUS_AUC
from dsteam.orchestrator import SEED

OUT = Path(__file__).resolve().parents[1] / "docs"
LEGAL = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]


def main() -> None:
    ds = DATASETS["titanic"]
    train = load_split(ds, SEED).train
    y = train[ds.target].astype(int)
    splits = ml.folds(train, y, 1)
    pipe = ml.build_pipeline(ml.raw_features, "logistic_regression")

    def auc(X, target=y):
        return ml.cross_validate(pipe, X, target, splits)["mean"]["roc_auc"]

    honest = auc(train[LEGAL])

    # Cheat 1: keep the lifeboat number, which is known only after the rescue.
    boat = auc(train[[*LEGAL, "boat", "body"]])

    # Cheat 2: encode each ticket with its mean survival, using ALL rows before CV.
    table = train.assign(t=y).groupby("ticket")["t"].mean()
    early = auc(train[LEGAL].assign(ticket_rate=train["ticket"].map(table)))

    # Cheat 3: the same trick when the labels are pure noise. A true score is 0.5.
    noise = pd.Series(np.random.default_rng(0).permutation(y.to_numpy()), index=y.index)
    table = train.assign(t=noise).groupby("ticket")["t"].mean()
    fake = auc(train[LEGAL].assign(ticket_rate=train["ticket"].map(table)), noise)

    code = ("import pandas as pd\ndef build_features(df):\n    out = df.copy()\n"
            "    out['ticket_rate'] = df.groupby('ticket')['survived'].transform('mean')\n    return out\n")
    blank = train["boat"].notna().astype(int)
    from sklearn.metrics import roc_auc_score

    result = {
        "rows": "Titanic training rows only, 5-fold CV, logistic regression",
        "honest_auc": honest,
        "cheats": [
            {"cheat": "Keep the `boat` and `body` columns", "auc": boat, "true_auc": honest,
             "caught_by": "suspicious_columns_handled",
             "evidence": f"`boat is filled in` alone has AUC {roc_auc_score(y, blank):.3f}, flag at {SUSPICIOUS_AUC}"},
            {"cheat": "Encode tickets with the target before CV", "auc": early, "true_auc": honest,
             "caught_by": "feature_code_is_clean", "evidence": "; ".join(static_problems(code, ["survived"]))},
            {"cheat": "The same trick on random labels", "auc": fake, "true_auc": 0.5,
             "caught_by": "feature_code_is_clean", "evidence": "a coin flip looks like a real model"},
        ],
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "redteam.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
