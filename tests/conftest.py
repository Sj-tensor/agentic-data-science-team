import json

import numpy as np
import pandas as pd
import pytest

from dsteam import contracts, datasets
from dsteam import modeling as ml
from dsteam.workspace import Workspace, file_sha

GOOD_FEATURES = '''
import pandas as pd

def build_features(df):
    out = pd.DataFrame(index=df.index)
    out["x1"] = df["x1"]
    out["x2"] = df["x2"]
    out["both"] = df["x1"] + df["x2"]
    out["city"] = df["city"]
    return out
'''


def toy_table(n=600, seed=0):
    """Signal in x1 and x2. `late` is filled in only after the result is known."""
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y = (x1 + x2 + rng.normal(scale=1.2, size=n) > 0).astype(int)
    late = np.where((y == 1) & (rng.random(n) < 0.97), "filled", None)
    return pd.DataFrame({"x1": x1.round(4), "x2": x2.round(4), "city": rng.choice(["a", "b", "c"], n),
                         "late": late, "y": y})


def make_workspace(root, features=GOOD_FEATURES, excluded=("late",), train=True):
    df = toy_table()
    for d in ("data", "harness", "artifacts"):
        (root / d).mkdir(parents=True)
    (root / "data/train.csv").write_text(datasets.to_csv_text(df))
    ws = Workspace(root)
    ws.write("card.json", {"target": "y", "schema": datasets.infer_schema(df), "cv_repeats": 1, "slices": ["city"],
                           "group_key": None, "sha256_train_file": file_sha(root / "data/train.csv")})
    ws.write("artifacts/audit.json", {"excluded_columns": [{"column": c, "reason": "r"} for c in excluded],
                                      "kept_suspicious": [], "quality_issues": [], "summary": ""})
    ws.write("artifacts/plan.json", {"primary_metric": "roc_auc"})
    ws.write("artifacts/model_plan.json", {"primary_metric": "roc_auc", "candidates": [
        {"name": "logit", "estimator": "logistic_regression", "params": {}, "why": "simple"},
        {"name": "stump", "estimator": "random_forest", "params": {"max_depth": 1, "n_estimators": 2}, "why": "weak"}]})
    ws.write("artifacts/model_choice.json", {"chosen": "logit", "reason": "best"})
    (root / "artifacts/features.py").write_text(features)
    if train:
        from dsteam.cli import train as ds_train
        ds_train(Workspace(root), None)
    return Workspace(root)


@pytest.fixture
def ws(tmp_path):
    return make_workspace(tmp_path / "w")
