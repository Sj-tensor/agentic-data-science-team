"""A report may only use numbers that the harness or an agent file can prove."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .workspace import Workspace

SOURCES = ["card.json", "harness/*.json", "harness/ledger.jsonl", "artifacts/*.json"]
NUMBER = re.compile(r"(?<![\w.])[-+−]?\d[\d,]*\.\d+|(?<![\w.])\d[\d,]*(?=\s?%)")


def _leaves(obj):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield float(obj)
    elif isinstance(obj, str):
        for t in re.findall(r"(?<![\w.])-?\d[\d,]*\.?\d*", obj):
            try:
                yield float(t.replace(",", ""))
            except ValueError:
                pass
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _leaves(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _leaves(v)


def known_numbers(root: Path) -> list[float]:
    found: set[float] = set()
    for pattern in SOURCES:
        for path in root.glob(pattern):
            docs = path.read_text().splitlines() if path.suffix == ".jsonl" else [path.read_text()]
            for d in docs:
                found.update(_leaves(json.loads(d)))
    return sorted(found)


def unsupported_numbers(ws: Workspace) -> list[str]:
    known = known_numbers(ws.root)
    bad = []
    for n, line in enumerate((ws.artifacts / "report.md").read_text().splitlines(), 1):
        for m in NUMBER.finditer(line):
            text = m.group().replace(",", "").replace("−", "-").lstrip("+")
            value, digits = abs(float(text)), len(text.split(".")[1]) if "." in text else 0
            tol = 0.5 * 10**-digits + 1e-9
            if not any(abs(abs(k) * scale - value) <= tol for k in known for scale in (1, 100)):
                bad.append(f"line {n}: {m.group()}")
    return bad
