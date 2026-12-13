import numpy as np
import pandas as pd

# Fixed lookup (domain order of schooling, not learned from the target).
EDU_RANK = {
    "Preschool": 1, "1st-4th": 2, "5th-6th": 3, "7th-8th": 4, "9th": 5,
    "10th": 6, "11th": 7, "12th": 8, "HS-grad": 9, "Some-college": 10,
    "Assoc-voc": 11, "Assoc-acdm": 12, "Bachelors": 13, "Masters": 14,
    "Prof-school": 15, "Doctorate": 16,
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # Raw columns kept as they are (blanks stay NaN, text stays text).
    for c in ["age", "workclass", "education", "marital-status", "occupation",
              "relationship", "race", "sex", "capital-gain", "capital-loss",
              "hours-per-week", "native-country"]:
        out[c] = df[c]

    out["education_rank"] = df["education"].map(EDU_RANK).astype(float)
    out["married_civ_spouse"] = (df["marital-status"] == "Married-civ-spouse").astype(int)

    gain = df["capital-gain"].astype(float)
    loss = df["capital-loss"].astype(float)
    out["has_capital_gain"] = (gain > 0).astype(int)
    out["has_capital_loss"] = (loss > 0).astype(int)
    out["log_capital_gain"] = np.log1p(gain.clip(lower=0))
    out["log_capital_loss"] = np.log1p(loss.clip(lower=0))

    age = df["age"].astype(float)
    out["age_sq"] = age ** 2  # age curve peaks mid-life, then falls

    hours = df["hours-per-week"].astype(float)
    out["full_time"] = (hours >= 40).astype(int).where(hours.notna())
    out["hours_capped"] = hours.clip(upper=60)

    nc = df["native-country"]
    out["is_us"] = (nc == "United-States").astype(int).where(nc.notna())
    return out
