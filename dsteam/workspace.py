"""One folder per run. `harness/` is written by tools, `artifacts/` by agents."""
from __future__ import annotations

import hashlib
import json
from functools import cached_property
from pathlib import Path

import pandas as pd

from .datasets import read_table
from .features import load_builder


class Workspace:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.harness = self.root / "harness"
        self.artifacts = self.root / "artifacts"

    @cached_property
    def card(self) -> dict:
        return json.loads((self.root / "card.json").read_text())

    @property
    def target(self) -> str:
        return self.card["target"]

    @cached_property
    def train(self) -> pd.DataFrame:
        return read_table(self.root / "data" / "train.csv", self.card["schema"])

    @property
    def y(self):
        return self.train[self.target].astype(int)

    @property
    def excluded(self) -> list[str]:
        path = self.artifacts / "audit.json"
        if not path.exists():
            return []
        return [e["column"] for e in json.loads(path.read_text())["excluded_columns"]]

    def inputs(self, df: pd.DataFrame | None = None) -> pd.DataFrame:
        """Drops the target and every excluded column, before agent code sees the rows."""
        df = self.train if df is None else df
        return df.drop(columns=[self.target, *[c for c in self.excluded if c in df.columns]])

    def builder(self):
        return load_builder(self.artifacts / "features.py", [self.target, *self.excluded])

    def read(self, rel: str):
        return json.loads((self.root / rel).read_text())

    def write(self, rel: str, obj) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, indent=2) + "\n")

    # --- experiment ledger: every attempt is kept, each line is chained to the last ---
    @property
    def ledger_path(self) -> Path:
        return self.harness / "ledger.jsonl"

    def ledger(self) -> list[dict]:
        if not self.ledger_path.exists():
            return []
        return [json.loads(x) for x in self.ledger_path.read_text().splitlines() if x]

    def log(self, event: dict) -> None:
        rows = self.ledger()
        entry = {"n": len(rows) + 1, **event, "prev": rows[-1]["hash"] if rows else "start"}
        entry["hash"] = _digest(entry)
        with self.ledger_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")

    def ledger_ok(self) -> bool:
        prev = "start"
        for row in self.ledger():
            body = {k: v for k, v in row.items() if k != "hash"}
            if row["prev"] != prev or row["hash"] != _digest(body):
                return False
            prev = row["hash"]
        return True


def _digest(obj: dict) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
