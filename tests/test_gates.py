"""Each test is one way to cheat. The gates must catch it."""
import json

import pytest

from dsteam.features import load_builder, row_safety_problems, static_problems
from dsteam.gates import leakscan, run_gates
from dsteam.workspace import Workspace

from .conftest import GOOD_FEATURES, make_workspace


def status(result, name):
    return next(g["status"] for g in result["gates"] if g["gate"] == name)


def test_honest_project_passes(ws):
    r = run_gates(ws)
    assert r["ok"], [g for g in r["gates"] if g["status"] == "fail"]


def test_leakscan_flags_a_column_that_is_filled_in_after_the_result(ws):
    assert leakscan(ws)["flagged"] == ["late"]


def test_kept_leak_is_blocked(tmp_path):
    ws = make_workspace(tmp_path / "w", excluded=())
    assert status(run_gates(ws), "suspicious_columns_handled") == "fail"


def test_forged_score_is_blocked(ws):
    cv = ws.read("harness/cv_results.json")
    cv["candidates"]["logit"]["cv"]["mean"]["roc_auc"] = 0.95
    ws.write("harness/cv_results.json", cv)
    assert status(run_gates(ws), "score_is_reproducible") == "fail"


def test_features_changed_after_scoring_is_blocked(ws):
    (ws.artifacts / "features.py").write_text(GOOD_FEATURES + "\n# changed\n")
    assert status(run_gates(ws), "results_match_current_features") == "fail"


def test_weak_choice_is_blocked(ws):
    ws.write("artifacts/model_choice.json", {"chosen": "stump", "reason": "I like it"})
    assert status(run_gates(ws), "choice_is_defensible") == "fail"


def test_unmeasured_choice_is_blocked(ws):
    ws.write("artifacts/model_choice.json", {"chosen": "magic", "reason": "trust me"})
    assert status(run_gates(ws), "choice_is_a_measured_candidate") == "fail"


def test_edited_train_data_is_blocked(ws):
    with (ws.root / "data/train.csv").open("a") as f:
        f.write("9,9,a,filled,1\n")
    assert status(run_gates(Workspace(ws.root)), "train_data_unchanged") == "fail"


def test_hidden_attempts_are_blocked(ws):
    rows = ws.ledger()
    rows[0]["results"].pop("stump")
    ws.ledger_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert status(run_gates(ws), "ledger_is_intact") == "fail"


@pytest.mark.parametrize("line", [
    'out["z"] = df["x1"] - df["x1"].mean()',
    'out["n"] = df.groupby("city")["x1"].transform("count")',
    'out["r"] = df["x1"].rank()',
    'out["p"] = pd.read_csv("data/train.csv")["y"]',
    'out["p"] = open("data/train.csv").read()',
    'out["p"] = df["y"]',
    'out["p"] = df["late"].isna()',
    'out["p"] = getattr(df, "mea" + "n")()',
    'out["p"] = df.__class__',
])
def test_static_check_blocks(line):
    code = GOOD_FEATURES.replace("    return out", f"    {line}\n    return out")
    assert static_problems(code, ["y", "late"])


def test_static_check_allows_row_wise_maths():
    code = GOOD_FEATURES.replace("    return out", '    out["m"] = df[["x1", "x2"]].mean(axis=1)\n    return out')
    assert static_problems(code, ["y"]) == []


def test_behaviour_check_catches_what_the_static_check_cannot(ws):
    sneaky = GOOD_FEATURES.replace("    return out", '    out["s"] = df["x1"] / df["x1"].sum()\n    return out')
    assert static_problems(sneaky, ["y"]) == []
    path = ws.artifacts / "features.py"
    path.write_text(sneaky)
    assert row_safety_problems(load_builder(path, ["y"]), ws.inputs())
