"""Score the frozen model on the hold-out. This runs one time per project."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import metrics as M
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance

from . import modeling as ml
from .workspace import Workspace

BOOTSTRAPS = 1000
SHOWN = ("roc_auc", "pr_auc", "f1", "balanced_accuracy", "accuracy", "brier")


def _bootstrap(y, probs: dict[str, np.ndarray], thresholds: dict[str, float]) -> dict[str, dict[str, np.ndarray]]:
    """Same resampled rows for each model, so that differences are paired."""
    rng = np.random.default_rng(ml.SEED)
    draws = {n: {m: [] for m in SHOWN} for n in probs}
    while len(draws[next(iter(probs))]["f1"]) < BOOTSTRAPS:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        for n, p in probs.items():
            s = ml.scores(y[i], p[i], thresholds[n])
            for m in SHOWN:
                draws[n][m].append(s[m])
    return {n: {m: np.array(v) for m, v in d.items()} for n, d in draws.items()}


def _ci(a) -> list[float]:
    return [round(float(q), 4) for q in np.percentile(a, [2.5, 97.5])]


def score_holdout(ws: Workspace, holdout: pd.DataFrame) -> tuple[dict, dict]:
    cv = ws.read("harness/cv_results.json")
    name = ws.read("artifacts/model_choice.json")["chosen"]
    chosen = cv["candidates"][name]
    X, y = ws.inputs(), ws.y.to_numpy()
    Xh, yh = ws.inputs(holdout), holdout[ws.target].to_numpy()

    final = ml.build_pipeline(ws.builder(), chosen["estimator"], chosen["params"]).fit(X, y)
    models = {"chosen": final, **{n: p.fit(X, y) for n, p in ml.baselines().items()}}
    probs = {n: m.predict_proba(Xh)[:, 1] for n, m in models.items()}
    # Thresholds come from training rows only. Baselines use the default 0.5.
    thr = {"chosen": chosen["threshold_from_train_oof"], "baseline_majority": 0.5, "baseline_raw_logistic": 0.5}
    draws = _bootstrap(yh, probs, thr)

    def block(n):
        s = ml.scores(yh, probs[n], thr[n])
        return {"threshold": thr[n], "metrics": s, "ci95": {m: _ci(draws[n][m]) for m in SHOWN}}

    diff = draws["chosen"]["roc_auc"] - draws["baseline_raw_logistic"]["roc_auc"]
    point = block("chosen")
    raw = block("baseline_raw_logistic")
    cv_auc, lo_hi = chosen["cv"]["mean"]["roc_auc"], point["ci95"]["roc_auc"]
    tn, fp, fn, tp = M.confusion_matrix(yh, probs["chosen"] >= thr["chosen"]).ravel().tolist()

    slices = []
    for col in ws.card["slices"]:
        for value, idx in holdout.groupby(col, dropna=False).indices.items():
            yy, pp = yh[idx], probs["chosen"][idx]
            hat = pp >= thr["chosen"]
            label = str(int(value)) if isinstance(value, float) and value == value else str(value)
            row = {"column": col, "value": label, "rows": len(idx), "positive_rate": round(float(yy.mean()), 4),
                   "predicted_positive_rate": round(float(hat.mean()), 4),
                   "accuracy": round(float((hat == yy).mean()), 4)}
            if yy.sum() >= 10 and (1 - yy).sum() >= 10:
                row |= {"roc_auc": round(float(M.roc_auc_score(yy, pp)), 4),
                        "recall": round(float(hat[yy == 1].mean()), 4),
                        "false_positive_rate": round(float(hat[yy == 0].mean()), 4)}
            slices.append(row)

    imp = permutation_importance(final, Xh, yh, scoring="roc_auc", n_repeats=10, random_state=ml.SEED)
    order = np.argsort(-imp.importances_mean)
    results = {
        "chosen_name": name, "estimator": chosen["estimator"], "params": chosen["params"],
        "rows_train": len(y), "rows_holdout": len(yh), "bootstrap_samples": BOOTSTRAPS,
        "holdout": {"chosen": point, "baseline_raw_logistic": raw, "baseline_majority": block("baseline_majority")},
        "auc_gain_over_raw_logistic": {
            "gain": round(point["metrics"]["roc_auc"] - raw["metrics"]["roc_auc"], 4), "ci95": _ci(diff),
            "clearly_better": bool(np.percentile(diff, 2.5) > 0)},
        "cv_vs_holdout": {
            "cv_roc_auc": cv_auc, "holdout_roc_auc": point["metrics"]["roc_auc"],
            "holdout_minus_cv": round(point["metrics"]["roc_auc"] - cv_auc, 4),
            "cv_inside_holdout_ci": bool(lo_hi[0] <= cv_auc <= lo_hi[1])},
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "slices": slices,
        "permutation_importance": [
            {"column": X.columns[i], "auc_drop": round(float(imp.importances_mean[i]), 4)} for i in order],
    }
    curves = {
        n: {"roc": M.roc_curve(yh, probs[n])[:2], "pr": M.precision_recall_curve(yh, probs[n])[:2]}
        for n in ("chosen", "baseline_raw_logistic")
    }
    curves["calibration"] = calibration_curve(yh, probs["chosen"], n_bins=10, strategy="quantile")
    predictions = pd.DataFrame({"y_true": yh, "p_chosen": probs["chosen"].round(5),
                                "p_raw_logistic": probs["baseline_raw_logistic"].round(5)})
    return results, {"curves": curves, "predictions": predictions, "model": final}
