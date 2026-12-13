import numpy as np
import pytest

from dsteam import contracts
from dsteam import modeling as ml
from dsteam.claims import unsupported_numbers
from dsteam.datasets import DATASETS, load_split, sha256_text, to_csv_text
from dsteam.orchestrator import Stop, Vault


def test_split_is_stratified_disjoint_and_repeatable():
    a, b = load_split(DATASETS["smoke"], 1), load_split(DATASETS["smoke"], 1)
    assert a.report == b.report
    assert a.report["exact_rows_in_both_sides"] == 0
    assert abs(a.report["positive_rate_train"] - a.report["positive_rate_holdout"]) < 0.01


def test_vault_opens_only_once():
    s = load_split(DATASETS["smoke"], 1)
    v = Vault(s.holdout, s.report["sha256_holdout"])
    v.open()
    with pytest.raises(Stop):
        v.open()


def test_vault_refuses_changed_rows():
    s = load_split(DATASETS["smoke"], 1)
    changed = s.holdout.copy()
    changed.iloc[0, 0] += 1
    with pytest.raises(Stop):
        Vault(changed, s.report["sha256_holdout"]).open()


def test_one_standard_error_rule_prefers_the_simple_model():
    def c(est, auc):
        return {"estimator": est, "cv": {"mean": {"roc_auc": auc}, "se": {"roc_auc": 0.01}}}
    r = ml.recommend({"gb": c("hist_gradient_boosting", 0.860), "lr": c("logistic_regression", 0.855)}, "roc_auc")
    assert (r["best_mean"], r["recommended"]) == ("gb", "lr")


def test_preprocessing_is_fit_inside_the_fold(ws):
    X, y = ws.inputs(), ws.y
    pipe = ml.build_pipeline(ws.builder(), "logistic_regression")
    tr = np.arange(300)
    fit = pipe.fit(X.iloc[tr], y.iloc[tr])
    medians = fit.named_steps["prep"].named_transformers_["number"].named_steps["impute"].statistics_
    assert medians[0] == pytest.approx(X["x1"].iloc[tr].median())


def test_blank_cells_do_not_break_any_model(ws):
    X = ws.inputs()
    X.loc[::7, "city"] = None
    X.loc[::5, "x1"] = np.nan
    for name in ml.ESTIMATORS:
        for features in (ws.builder(), ml.raw_features):
            p = ml.build_pipeline(features, name).fit(X.iloc[:400], ws.y.iloc[:400]).predict_proba(X.iloc[400:])
            assert np.isfinite(p).all()


def test_report_numbers_need_a_source(ws):
    auc = ws.read("harness/cv_results.json")["candidates"]["logit"]["cv"]["mean"]["roc_auc"]
    (ws.artifacts / "report.md").write_text(f"CV AUC is {auc:.3f}.\n")
    assert unsupported_numbers(ws) == []
    (ws.artifacts / "report.md").write_text("CV AUC is 0.99871.\n")
    assert unsupported_numbers(ws) == ["line 1: 0.99871"]


def test_go_is_not_possible_with_a_blocking_issue():
    issue = {"severity": "blocking", "owner": "model-builder", "finding": "", "evidence": "", "fix": ""}
    doc = {"verdict": "go", "issues": [issue], "checks": [], "summary": ""}
    assert contracts.problems("verdict", doc)
