"""Pipelines, baselines, cross-validation and metrics. Agents choose; this code measures."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import metrics as M
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
N_SPLITS = 5
# Lower number = simpler model. Ties go to the simpler model.
ESTIMATORS = {
    "logistic_regression": (1, lambda: LogisticRegression(max_iter=3000)),
    "random_forest": (2, lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED)),
    "extra_trees": (2, lambda: ExtraTreesClassifier(n_estimators=300, n_jobs=-1, random_state=SEED)),
    "hist_gradient_boosting": (3, lambda: HistGradientBoostingClassifier(random_state=SEED)),
}
LOCKED_PARAMS = {"random_state", "n_jobs", "class_weight_from", "warm_start"}
RANKING = ("roc_auc", "pr_auc", "log_loss", "brier")
HIGHER_IS_BETTER = {"roc_auc": True, "pr_auc": True, "log_loss": False, "brier": False}


def _is_text(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]


def _name_blanks(df: pd.DataFrame) -> pd.DataFrame:
    """A blank text cell becomes its own category. A fixed word, so nothing is learned from other rows."""
    return df.astype("object").where(df.notna(), "missing").astype(str)


def _preprocess() -> ColumnTransformer:
    number = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    text = Pipeline([
        ("blank", FunctionTransformer(_name_blanks, feature_names_out="one-to-one")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("number", number, make_column_selector(dtype_include="number")),
        ("text", text, _is_text),
    ])


def build_pipeline(features, estimator: str, params: dict | None = None) -> Pipeline:
    """Everything that learns from data sits inside the Pipeline, so it is fit per fold."""
    if estimator not in ESTIMATORS:
        raise ValueError(f"unknown estimator '{estimator}', use one of {sorted(ESTIMATORS)}")
    params = params or {}
    if bad := LOCKED_PARAMS & set(params):
        raise ValueError(f"parameters {sorted(bad)} are locked by the harness")
    model = ESTIMATORS[estimator][1]().set_params(**params)
    return Pipeline([("features", FunctionTransformer(features)), ("prep", _preprocess()), ("model", model)])


def raw_features(X: pd.DataFrame) -> pd.DataFrame:
    """Baseline input: the raw columns, with no feature engineering."""
    return X.copy()


def baselines() -> dict[str, Pipeline]:
    return {
        "baseline_majority": Pipeline([("model", DummyClassifier(strategy="prior"))]),
        "baseline_raw_logistic": build_pipeline(raw_features, "logistic_regression"),
    }


def scores(y, p, threshold: float = 0.5) -> dict[str, float]:
    y, p = np.asarray(y), np.asarray(p)
    hat = (p >= threshold).astype(int)
    out = {
        "roc_auc": M.roc_auc_score(y, p),
        "pr_auc": M.average_precision_score(y, p),
        "log_loss": M.log_loss(y, p, labels=[0, 1]),
        "brier": M.brier_score_loss(y, p),
        "accuracy": M.accuracy_score(y, hat),
        "balanced_accuracy": M.balanced_accuracy_score(y, hat),
        "precision": M.precision_score(y, hat, zero_division=0),
        "recall": M.recall_score(y, hat, zero_division=0),
        "specificity": M.recall_score(y, hat, pos_label=0, zero_division=0),
        "f1": M.f1_score(y, hat, zero_division=0),
    }
    return {k: round(float(v), 4) for k, v in out.items()}


def folds(X, y, repeats: int):
    return list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=repeats, random_state=SEED).split(X, y))


def cross_validate(pipe: Pipeline, X, y, splits, n_splits: int = N_SPLITS) -> dict:
    from sklearn.base import clone

    y = np.asarray(y)
    per_fold, total, count, train_auc = [], np.zeros(len(y)), np.zeros(len(y)), []
    for tr, va in splits:
        m = clone(pipe).fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[va])[:, 1]
        per_fold.append(scores(y[va], p))
        train_auc.append(M.roc_auc_score(y[tr], m.predict_proba(X.iloc[tr])[:, 1]))
        total[va] += p
        count[va] += 1
    table = pd.DataFrame(per_fold)
    # SE uses 5 folds, not 5 x repeats: repeats reuse the same rows.
    return {
        "mean": table.mean().round(4).to_dict(),
        "sd": table.std(ddof=1).round(4).to_dict(),
        "se": (table.std(ddof=1) / np.sqrt(n_splits)).round(4).to_dict(),
        "train_roc_auc": round(float(np.mean(train_auc)), 4),
        "fold_roc_auc": table["roc_auc"].tolist(),
        "oof": total / np.maximum(count, 1),
    }


def best_f1_threshold(y, oof) -> float:
    """Chosen from out-of-fold predictions on training rows only."""
    grid = np.round(np.arange(0.10, 0.91, 0.01), 2)
    return float(grid[int(np.argmax([M.f1_score(y, oof >= t, zero_division=0) for t in grid]))])


def recommend(candidates: dict[str, dict], metric: str) -> dict:
    """One-standard-error rule: simplest model that is as good as the best one."""
    sign = 1 if HIGHER_IS_BETTER[metric] else -1
    best = max(candidates, key=lambda n: sign * candidates[n]["cv"]["mean"][metric])
    limit = sign * candidates[best]["cv"]["mean"][metric] - candidates[best]["cv"]["se"][metric]
    ok = [n for n in candidates if sign * candidates[n]["cv"]["mean"][metric] >= limit]
    pick = min(ok, key=lambda n: (ESTIMATORS[candidates[n]["estimator"]][0],
                                  -sign * candidates[n]["cv"]["mean"][metric]))
    return {"best_mean": best, "within_one_se": ok, "recommended": pick}


def group_folds(X, y, groups):
    return list(StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(X, y, groups))
