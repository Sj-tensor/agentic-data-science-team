import numpy as np
import pandas as pd


def _title(name):
    if not isinstance(name, str) or "," not in name or "." not in name:
        return "Rare"
    t = name.split(",", 1)[1].split(".", 1)[0].strip()
    t = {"Ms": "Miss", "Mlle": "Miss", "Mme": "Mrs"}.get(t, t)
    return t if t in ("Mr", "Mrs", "Miss", "Master") else "Rare"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["pclass"] = df["pclass"]
    out["sex"] = df["sex"]
    out["age"] = df["age"]  # blanks left for the pipeline
    out["embarked"] = df["embarked"]
    out["log_fare"] = np.log1p(df["fare"].clip(lower=0))
    out["title"] = df["name"].map(_title)
    fam = df["sibsp"].fillna(0) + df["parch"].fillna(0) + 1
    out["family_size"] = fam.clip(upper=6)
    out["is_alone"] = (fam == 1).astype(int)
    out["is_child"] = np.where(df["age"].isna(), np.nan, (df["age"] < 13).astype(float))
    out["sex_pclass"] = df["sex"].astype(str) + "_" + df["pclass"].astype(str)
    return out
