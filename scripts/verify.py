"""Check a finished run from zero: same split, same frozen files, same hold-out scores.

    python -m scripts.verify titanic adult
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from dsteam import modeling as ml
from dsteam.datasets import DATASETS, load_split
from dsteam.orchestrator import RUNS, SEED
from dsteam.workspace import Workspace, file_sha


def verify(name: str) -> bool:
    ws = Workspace(RUNS / name)
    split = load_split(DATASETS[name], SEED)
    saved, results = ws.card["split"], ws.read("harness/results.json")
    chosen = ws.read("harness/cv_results.json")["candidates"][results["chosen_name"]]
    model = ml.build_pipeline(ws.builder(), chosen["estimator"], chosen["params"]).fit(ws.inputs(), ws.y)
    p = model.predict_proba(ws.inputs(split.holdout))[:, 1]
    y = split.holdout[ws.target].to_numpy()
    old = pd.read_csv(ws.harness / "holdout_predictions.csv")
    again = ml.scores(y, p, chosen["threshold_from_train_oof"])
    ledger = [e["event"] for e in ws.ledger()]
    checks = {
        "train and hold-out fingerprints match": saved["sha256_train"] == split.report["sha256_train"]
                                                 and saved["sha256_holdout"] == split.report["sha256_holdout"],
        "no row is on both sides": split.report["exact_rows_in_both_sides"] == 0,
        "frozen files did not change after the hold-out was opened": all(
            file_sha(ws.root / f) == sha for f, sha in ws.read("harness/freeze.json").items()),
        "ledger is intact, and the hold-out was opened once, after the freeze":
            ws.ledger_ok() and ledger.count("holdout_opened") == 1 and ledger[-2:] == ["freeze", "holdout_opened"],
        "a new fit gives the saved predictions": bool(np.allclose(old["p_chosen"], p, atol=1e-4)),
        "a new fit gives the saved scores": all(
            abs(again[m] - v) <= 2e-4 for m, v in results["holdout"]["chosen"]["metrics"].items()),
    }
    print(f"\n{name}: hold-out AUC {again['roc_auc']}")
    for text, ok in checks.items():
        print(f"  [{'OK' if ok else 'PROBLEM'}] {text}")
    return all(checks.values())


if __name__ == "__main__":
    sys.exit(0 if all([verify(n) for n in sys.argv[1:] or ["titanic", "adult"]]) else 1)
