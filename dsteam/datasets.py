"""Dataset registry, loading, and the one split that every run uses.

Column descriptions are neutral on purpose. No card says that a column leaks:
the agents must find that out.
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field

import pandas as pd
from sklearn.model_selection import train_test_split

HOLDOUT_FRACTION = 0.20


@dataclass(frozen=True)
class Dataset:
    name: str
    title: str
    openml: tuple[str, int] | None
    target: str
    positive: str
    question: str
    decision_time: str
    columns: dict[str, str]
    slices: tuple[str, ...] = ()
    group_key: str | None = None
    cv_repeats: int = 1


DATASETS = {
    "titanic": Dataset(
        name="titanic",
        title="Titanic passenger survival",
        openml=("titanic", 1),
        target="survived",
        positive="1",
        question="Which passengers survive the sinking of the Titanic?",
        decision_time="The moment the ship leaves its last port, before any accident.",
        columns={
            "pclass": "Ticket class (1, 2, 3)",
            "name": "Passenger name, with title",
            "sex": "Sex",
            "age": "Age in years",
            "sibsp": "Number of siblings and spouses aboard",
            "parch": "Number of parents and children aboard",
            "ticket": "Ticket number",
            "fare": "Passenger fare",
            "cabin": "Cabin number",
            "embarked": "Port of embarkation (C, Q, S)",
            "boat": "Lifeboat",
            "body": "Body identification number",
            "home.dest": "Home / destination",
        },
        slices=("sex", "pclass"),
        group_key="ticket",
        cv_repeats=3,
    ),
    "adult": Dataset(
        name="adult",
        title="Adult (Census) income",
        openml=("adult", 2),
        target="class",
        positive=">50K",
        question="Which adults earn more than 50K USD per year?",
        decision_time="When a person fills in the 1994 census form, before income is known.",
        columns={
            "age": "Age in years",
            "workclass": "Type of employer",
            "fnlwgt": "Census final weight",
            "education": "Highest education level",
            "education-num": "Education level as a number",
            "marital-status": "Marital status",
            "occupation": "Occupation",
            "relationship": "Relationship within the household",
            "race": "Race",
            "sex": "Sex",
            "capital-gain": "Capital gains",
            "capital-loss": "Capital losses",
            "hours-per-week": "Hours of work per week",
            "native-country": "Country of origin",
        },
        slices=("sex", "race"),
    ),
    # Development set. All debugging happens here, so that the hold-out rows of
    # the two real datasets stay unseen until the real run.
    "smoke": Dataset(
        name="smoke",
        title="Breast cancer (development smoke test)",
        openml=None,
        target="benign",
        positive="1",
        question="Which tumours are benign?",
        decision_time="After the biopsy image is measured, before diagnosis.",
        columns={},
        cv_repeats=1,
    ),
}


def _fetch_raw(ds: Dataset) -> pd.DataFrame:
    if ds.openml is None:
        from sklearn.datasets import load_breast_cancer

        raw = load_breast_cancer(as_frame=True).frame
        raw.columns = [c.replace(" ", "_") for c in raw.columns]
        keep = [c for c in raw.columns if c.startswith("mean")][:8]
        return raw[keep + ["target"]].rename(columns={"target": "benign"})
    from sklearn.datasets import fetch_openml

    name, version = ds.openml
    # The "pandas" parser of scikit-learn 1.9 fails on this file with pandas 3.
    return fetch_openml(name, version=version, as_frame=True, parser="liac-arff").frame


def to_csv_text(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, lineterminator="\n")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def infer_schema(df: pd.DataFrame) -> dict[str, str]:
    return {c: "number" if pd.api.types.is_numeric_dtype(df[c]) else "text" for c in df.columns}


def read_table(source, schema: dict[str, str]) -> pd.DataFrame:
    """Read a CSV with fixed types, so train and hold-out never differ in dtype."""
    dtypes = {c: ("float64" if kind == "number" else "object") for c, kind in schema.items()}
    return pd.read_csv(source, dtype=dtypes)


@dataclass
class Split:
    train: pd.DataFrame
    holdout: pd.DataFrame
    schema: dict[str, str]
    report: dict = field(default_factory=dict)


def load_split(ds: Dataset, seed: int) -> Split:
    """Fetch, remove exact duplicate rows, then do ONE stratified split."""
    raw = _fetch_raw(ds)
    if ds.columns:
        raw = raw[[*ds.columns, ds.target]]
    raw[ds.target] = (raw[ds.target].astype(str) == ds.positive).astype(int)
    schema = infer_schema(raw)
    df = read_table(io.StringIO(to_csv_text(raw)), schema)
    df[ds.target] = df[ds.target].astype(int)

    n_raw = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    train, holdout = train_test_split(
        df, test_size=HOLDOUT_FRACTION, stratify=df[ds.target], random_state=seed
    )
    train, holdout = train.reset_index(drop=True), holdout.reset_index(drop=True)

    overlap = len(train.merge(holdout, how="inner"))
    report = {
        "rows_raw": n_raw,
        "exact_duplicates_removed_before_split": n_raw - len(df),
        "rows_train": len(train),
        "rows_holdout": len(holdout),
        "holdout_fraction": HOLDOUT_FRACTION,
        "seed": seed,
        "positive_rate_train": round(float(train[ds.target].mean()), 4),
        "positive_rate_holdout": round(float(holdout[ds.target].mean()), 4),
        "exact_rows_in_both_sides": overlap,
        "sha256_train": sha256_text(to_csv_text(train)),
        "sha256_holdout": sha256_text(to_csv_text(holdout)),
    }
    if overlap:
        raise RuntimeError(f"split leak: {overlap} rows are on both sides")
    return Split(train, holdout, schema, report)
