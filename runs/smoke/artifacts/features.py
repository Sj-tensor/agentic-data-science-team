import numpy as np
import pandas as pd

BASE = ["mean_radius", "mean_texture", "mean_perimeter", "mean_area",
        "mean_smoothness", "mean_compactness", "mean_concavity",
        "mean_concave_points"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in BASE:
        out[c] = df[c]
    # skew 1.69 -> 0.31 for area; row-wise log
    out["log_area"] = np.log(df["mean_area"].where(df["mean_area"] > 0))
    # shape-only roundness: perimeter^2/area removes size
    out["perim_sq_over_area"] = df["mean_perimeter"] ** 2 / df["mean_area"].where(df["mean_area"] > 0)
    # share of concavity made of concave points; NaN when concavity == 0
    out["concave_share"] = df["mean_concave_points"] / df["mean_concavity"].where(df["mean_concavity"] > 0)
    return out
