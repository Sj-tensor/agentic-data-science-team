"""What each agent must hand over. A wrong hand-over goes back to the agent."""
from __future__ import annotations

from .modeling import ESTIMATORS, RANKING

MAX_CANDIDATES = 8
MAX_TRAIN_RUNS = 6
VERDICTS = ("go", "fix-first", "stop")
OWNERS = ("data-auditor", "eda-analyst", "feature-engineer", "model-builder")
REQUIRED = {
    "plan": {"question": str, "decision_time": str, "primary_metric": str, "why_this_metric": str,
             "secondary_metrics": list, "risks": list, "success_rule": str},
    "audit": {"excluded_columns": list, "kept_suspicious": list, "quality_issues": list, "summary": str},
    "eda": {"findings": list, "feature_ideas": list},
    "features": {"features": list},
    "model_plan": {"primary_metric": str, "candidates": list},
    "model_choice": {"chosen": str, "reason": str},
    "verdict": {"verdict": str, "issues": list, "checks": list, "summary": str},
}


def problems(stage: str, doc: dict, columns: list[str] | None = None) -> list[str]:
    out = []
    for key, kind in REQUIRED[stage].items():
        if not isinstance(doc.get(key), kind):
            out.append(f"{stage}.json: '{key}' must be a {kind.__name__}")
    if out:
        return out
    if stage in ("plan", "model_plan") and doc["primary_metric"] not in RANKING:
        out.append(f"primary_metric must be one of {RANKING} (they judge the ranking, not one threshold)")
    if stage == "audit":
        for key in ("excluded_columns", "kept_suspicious"):
            for e in doc[key]:
                if not isinstance(e, dict) or not e.get("column") or not e.get("reason"):
                    out.append(f"audit.json: each item of {key} needs 'column' and 'reason'")
                elif columns and e["column"] not in columns:
                    out.append(f"audit.json: '{e['column']}' is not a column")
    if stage == "model_plan":
        c = doc["candidates"]
        if not 2 <= len(c) <= MAX_CANDIDATES:
            out.append(f"give 2 to {MAX_CANDIDATES} candidates")
        for x in c:
            if not isinstance(x, dict) or not {"name", "estimator", "params", "why"} <= set(x):
                out.append("each candidate needs name, estimator, params, why")
            elif x["estimator"] not in ESTIMATORS:
                out.append(f"{x['name']}: estimator must be one of {sorted(ESTIMATORS)}")
        names = [x.get("name") for x in c if isinstance(x, dict)]
        if len(set(names)) != len(names):
            out.append("candidate names must be unique")
    if stage == "verdict":
        if doc["verdict"] not in VERDICTS:
            out.append(f"verdict must be one of {VERDICTS}")
        for i in doc["issues"]:
            if not isinstance(i, dict) or not {"severity", "owner", "finding", "evidence", "fix"} <= set(i):
                out.append("each issue needs severity, owner, finding, evidence, fix")
            elif i["owner"] not in OWNERS:
                out.append(f"issue owner must be one of {OWNERS}")
        blocking = [i for i in doc["issues"] if isinstance(i, dict) and i.get("severity") == "blocking"]
        if doc["verdict"] == "go" and blocking:
            out.append("verdict 'go' is not possible with a blocking issue")
        if doc["verdict"] == "fix-first" and not blocking:
            out.append("verdict 'fix-first' needs at least one blocking issue")
    return out
