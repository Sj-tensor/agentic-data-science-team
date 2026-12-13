"""Load agent-written feature code, but only if it is provably row-safe.

Two independent checks:
1. A static check (AST): no file access, no network, no dataset-wide statistics.
2. A behaviour check: a row must get the same features alone, in a sample, or in
   the full table. If not, the code uses other rows, and that can leak.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

ALLOWED_IMPORTS = {"numpy", "pandas", "re", "math", "__future__"}
BANNED_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "input", "breakpoint",
}
BANNED_ATTRS = {
    "mean", "median", "mode", "std", "var", "quantile", "rank", "groupby", "value_counts",
    "transform", "cumsum", "cumcount", "shift", "diff", "rolling", "expanding", "qcut",
    "duplicated", "drop_duplicates", "factorize", "fit", "fit_transform", "pivot_table",
    "describe", "corr", "cov", "nunique", "unique", "eval", "query", "io", "ctypeslib",
    "load", "save", "fromfile", "tofile", "memmap", "loadtxt", "genfromtxt", "savetxt",
}
BANNED_PREFIXES = ("read_", "to_csv", "to_pickle", "to_parquet", "to_json", "to_sql", "to_excel", "to_hdf")


class FeatureCodeError(ValueError):
    pass


def static_problems(code: str, forbidden_columns: list[str]) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    out = []
    row_wise_calls = {  # df.mean(axis=1) uses one row only, so it is safe
        id(n.func) for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and any(k.arg == "axis" and isinstance(k.value, ast.Constant) and k.value.value in (1, "columns")
                for k in n.keywords)
    }
    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            out += [f"line {line}: import of '{n}' is not allowed" for n in names
                    if n.split(".")[0] not in ALLOWED_IMPORTS]
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            out.append(f"line {line}: use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr.startswith(BANNED_PREFIXES):
                out.append(f"line {line}: '.{node.attr}' is not allowed")
            elif node.attr in BANNED_ATTRS and id(node) not in row_wise_calls:
                out.append(f"line {line}: '.{node.attr}' uses other rows (dataset-wide statistic)")
        elif isinstance(node, ast.Constant) and node.value in forbidden_columns:
            out.append(f"line {line}: mentions forbidden column '{node.value}'")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "build_features" for n in tree.body):
        out.append("build_features(df) is not defined")
    return out


def load_builder(path: Path, forbidden_columns: list[str]):
    code = Path(path).read_text()
    problems = static_problems(code, forbidden_columns)
    if problems:
        raise FeatureCodeError("; ".join(problems))
    namespace: dict = {"__name__": "agent_features"}
    exec(compile(code, str(path), "exec"), namespace)  # checked above
    return FeatureBuilder(code, namespace["build_features"])


class FeatureBuilder:
    """Callable wrapper that also tidies dtypes for scikit-learn."""

    def __init__(self, code, fn):
        self.code, self.fn = code, fn

    def __deepcopy__(self, memo):
        return self

    def __call__(self, X: pd.DataFrame) -> pd.DataFrame:
        out = self.fn(X.copy())
        if not isinstance(out, pd.DataFrame) or len(out) != len(X):
            raise FeatureCodeError("build_features must return a DataFrame with the same rows")
        out = out.copy()
        out.index = X.index
        for c in out.columns:
            s = out[c]
            if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
                out[c] = pd.to_numeric(s).astype("float64").replace([np.inf, -np.inf], np.nan)
            else:
                s = s.astype("object")
                out[c] = s.where(s.notna(), None).map(lambda v: v if v is None else str(v)).astype("object")
        return out


def _same(a: pd.DataFrame, b: pd.DataFrame) -> list[str]:
    if list(a.columns) != list(b.columns):
        return ["<different columns>"]
    bad = []
    for c in a.columns:
        x, y = a[c], b[c]
        x_num, y_num = pd.api.types.is_numeric_dtype(x), pd.api.types.is_numeric_dtype(y)
        if x_num and y_num:
            ok = np.allclose(x.to_numpy(float), y.to_numpy(float), equal_nan=True)
        else:
            ok = ((x.astype("object") == y.astype("object")) | (x.isna() & y.isna())).all()
        if not ok:
            bad.append(c)
    return bad


def row_safety_problems(builder, X: pd.DataFrame, seed: int = 0) -> list[str]:
    """Same row in, same features out - no matter which other rows are present."""
    full = builder(X)
    rng = np.random.default_rng(seed)
    problems = []
    half = np.sort(rng.choice(len(X), size=max(2, len(X) // 2), replace=False))
    for label, rows in [("half of the rows", half), ("shuffled rows", rng.permutation(len(X)))]:
        bad = _same(builder(X.iloc[rows]), full.iloc[rows])
        if bad:
            problems.append(f"features change when only {label} are given: {bad}")
    for i in rng.choice(len(X), size=min(15, len(X)), replace=False):
        bad = _same(builder(X.iloc[[i]]), full.iloc[[i]])
        if bad:
            problems.append(f"features change when one row is given alone: {bad}")
            break
    return problems
