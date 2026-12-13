"""`ds`: the only command that agents can run."""
from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path

import pandas as pd

from . import contracts
from . import modeling as ml
from .features import FeatureCodeError, row_safety_problems
from .gates import leakscan, run_gates
from .workspace import Workspace, file_sha

STAGE_FILES = {s: f"artifacts/{s}.json" for s in contracts.REQUIRED}


def show(obj) -> None:
    print(json.dumps(obj, indent=1))


def profile(ws: Workspace, _) -> None:
    """Shape, types, blanks and typical values of the training rows."""
    df, cols = ws.train, []
    for c in df.columns:
        s = df[c]
        row = {"column": c, "type": ws.card["schema"][c], "missing_pct": round(float(s.isna().mean() * 100), 2),
               "distinct": int(s.nunique())}
        if pd.api.types.is_numeric_dtype(s):
            row |= {k: round(float(v), 3) for k, v in s.describe()[["min", "50%", "mean", "max"]].items()}
        else:
            row["top_values"] = {str(k): int(v) for k, v in s.value_counts().head(6).items()}
        cols.append(row)
    out = {"rows": len(df), "positive_rate": round(float(ws.y.mean()), 4),
           "duplicate_rows": int(df.duplicated().sum()),
           "duplicate_rows_ignoring_target": int(df.drop(columns=[ws.target]).duplicated().sum()), "columns": cols}
    ws.write("harness/profile.json", out)
    show(out)


def scan(ws: Workspace, _) -> None:
    """How well each column alone, or its blanks alone, predicts the target."""
    out = leakscan(ws)
    ws.write("harness/leakscan.json", out)
    show(out)


def run_script(ws: Workspace, args) -> None:
    """Run your own analysis script (no network, writes only to artifacts/figures and artifacts/scratch)."""
    path = (ws.root / args.script).resolve()
    if not path.is_relative_to(ws.root.resolve()):
        sys.exit("the script must be inside the workspace")
    runpy.run_path(str(path), run_name="__main__")


def check_features(ws: Workspace, _) -> None:
    """Check that artifacts/features.py is clean and row-safe."""
    builder = ws.builder()
    X = ws.inputs()
    if bad := row_safety_problems(builder, X):
        sys.exit("NOT ROW-SAFE: " + "; ".join(bad))
    F = builder(X)
    ws.log({"event": "check_features", "features": F.shape[1]})
    print(f"OK: {F.shape[1]} features for {len(F)} rows")
    for c in F.columns:
        print(f"  {c}: {F[c].dtype}, {F[c].isna().mean():.1%} blank, {F[c].nunique()} distinct")


def train(ws: Workspace, _) -> None:
    """Cross-validate the baselines and every candidate in artifacts/model_plan.json."""
    plan = ws.read("artifacts/model_plan.json")
    if bad := contracts.problems("model_plan", plan):
        sys.exit("\n".join(bad))
    lead_metric = ws.read("artifacts/plan.json")["primary_metric"]
    if plan["primary_metric"] != lead_metric:
        sys.exit(f"the primary metric was fixed as '{lead_metric}' before modelling; it cannot change now")
    past = [e for e in ws.ledger() if e["event"] == "train"]
    if len(past) >= contracts.MAX_TRAIN_RUNS:
        sys.exit(f"the limit of {contracts.MAX_TRAIN_RUNS} train runs is used up: choose from what you have")
    builder, X, y = ws.builder(), ws.inputs(), ws.y
    if bad := row_safety_problems(builder, X):
        sys.exit("NOT ROW-SAFE: " + "; ".join(bad))
    repeats = ws.card["cv_repeats"]
    splits, results, base = ml.folds(X, y, repeats), {}, {}
    for name, pipe in ml.baselines().items():
        base[name] = ml.cross_validate(pipe, X, y, splits)
        base[name].pop("oof")
    for c in plan["candidates"]:
        cv = ml.cross_validate(ml.build_pipeline(builder, c["estimator"], c["params"]), X, y, splits)
        threshold = ml.best_f1_threshold(y, cv["oof"])
        results[c["name"]] = {
            "estimator": c["estimator"], "params": c["params"], "threshold_from_train_oof": threshold,
            "oof_at_threshold": ml.scores(y, cv.pop("oof"), threshold), "cv": cv,
        }
    tried = sum(len(e["results"]) for e in past) + len(results)
    out = {
        "primary_metric": plan["primary_metric"], "cv": f"{ml.N_SPLITS}-fold stratified x {repeats}",
        "cv_repeats": repeats, "excluded": ws.excluded, "features_sha": file_sha(ws.artifacts / "features.py"),
        "configs_tried_so_far": tried, "baselines": base, "candidates": results,
        "selection": ml.recommend(results, plan["primary_metric"]),
    }
    ws.write("harness/cv_results.json", out)
    ws.log({"event": "train", "features_sha": out["features_sha"], "excluded": ws.excluded,
            "results": {n: {"estimator": r["estimator"], "params": r["params"], **r["cv"]["mean"]}
                        for n, r in results.items()}})
    cols = ["roc_auc", "pr_auc", "f1", "balanced_accuracy", "brier"]
    print(f"{'model':34}" + "".join(f"{c:>19}" for c in cols) + f"{'train_auc':>11}")
    for n, r in [*base.items(), *((n, r["cv"]) for n, r in results.items())]:
        print(f"{n:34}" + "".join(f"{r['mean'][c]:>11.4f} ±{r['se'][c]:.4f}" for c in cols) + f"{r['train_roc_auc']:>11.4f}")
    show(out["selection"])
    print(f"train run {len(past) + 1} of {contracts.MAX_TRAIN_RUNS}; {tried} settings tried in total")


def gates(ws: Workspace, _) -> None:
    """Run every anti-cheating gate."""
    out = run_gates(ws)
    ws.write("harness/gates.json", out)
    for g in out["gates"]:
        print(f"[{g['status'].upper():4}] {g['gate']}: {g['detail']}")
    print(f"\n{'ALL HARD GATES PASS' if out['ok'] else 'BLOCKED'} {out['count']}")


def validate(ws: Workspace, args) -> None:
    """Check the format of your hand-over file."""
    doc = ws.read(STAGE_FILES[args.stage])
    bad = contracts.problems(args.stage, doc, [c for c in ws.card["schema"] if c != ws.target])
    sys.exit("\n".join(bad)) if bad else print(f"OK: {STAGE_FILES[args.stage]}")


def claims(ws: Workspace, args) -> None:
    """Check that every number in artifacts/report.md exists in the saved results."""
    from .claims import unsupported_numbers

    bad = unsupported_numbers(ws)
    sys.exit("numbers with no source:\n" + "\n".join(bad)) if bad else print("OK: every number has a source")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="ds", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in [("profile", profile), ("leakscan", scan), ("checkfeatures", check_features),
                     ("train", train), ("gates", gates), ("claims", claims)]:
        sub.add_parser(name, help=fn.__doc__).set_defaults(fn=fn)
    p = sub.add_parser("run", help=run_script.__doc__)
    p.add_argument("script")
    p.set_defaults(fn=run_script)
    p = sub.add_parser("validate", help=validate.__doc__)
    p.add_argument("stage", choices=sorted(STAGE_FILES))
    p.set_defaults(fn=validate)
    args = ap.parse_args(argv)
    try:
        args.fn(Workspace(Path.cwd()), args)
    except FileNotFoundError as e:
        sys.exit(f"missing file: {Path(e.filename).name}")
    except (FeatureCodeError, ValueError, json.JSONDecodeError) as e:
        sys.exit(f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
