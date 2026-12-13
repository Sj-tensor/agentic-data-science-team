"""Start one agent as its own headless Claude Code process, with minimum rights."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Each agent may change only its own hand-over files. Reads outside the workspace are refused.
OUTPUTS = {
    "ds-lead": ["artifacts/plan.json"],
    "data-auditor": ["artifacts/audit.json"],
    "eda-analyst": ["artifacts/eda.json", "artifacts/scripts/**"],
    "feature-engineer": ["artifacts/features.py", "artifacts/features.json"],
    "model-builder": ["artifacts/model_plan.json", "artifacts/model_choice.json"],
    "skeptic": ["artifacts/verdict.json"],
    "reporter": ["artifacts/report.md"],
}
SNEAKY = re.compile(
    r"fetch_openml|openml|kaggle|seaborn\.load_dataset|load_dataset|urllib|requests\.|https?://|curl |wget |"
    r"adult\.test|holdout\.csv|test\.csv|scikit_learn_data", re.I)


class AgentError(RuntimeError):
    pass


def _clean_env() -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDECODE", "CLAUDE_CODE_", "CLAUDE_PID"))}
    env["PATH"] = f"{REPO / 'bin'}:{env['PATH']}"
    return env


def _scrub(text: str, workspace: Path) -> str:
    text = text.replace(str(workspace), "<workspace>").replace(str(REPO), "<repo>")
    return text.replace(str(Path.home()), "~")


def run_agent(name: str, prompt: str, workspace: Path, trace_path: Path, model: str, budget: float) -> dict:
    cmd = ["claude", "-p", prompt, "--agent", name, "--model", model,
           "--setting-sources", "project", "--strict-mcp-config", "--no-session-persistence",
           "--permission-mode", "dontAsk", "--max-budget-usd", str(budget),
           "--output-format", "stream-json", "--verbose",
           "--allowedTools", "Bash(ds:*)", "Skill", *[f"Edit(/{workspace.resolve()}/{p})" for p in OUTPUTS[name]]]
    start = time.time()
    proc = subprocess.run(cmd, cwd=workspace, env=_clean_env(), stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=2400)
    events = [json.loads(x) for x in proc.stdout.splitlines() if x.startswith("{")]
    trace, end = [], {}
    for e in events:
        if e["type"] in ("assistant", "user"):
            content = e["message"]["content"]
            for b in content if isinstance(content, list) else [{"type": "text", "text": content}]:
                if b["type"] == "text":
                    trace.append({"role": e["type"], "text": b["text"]})
                elif b["type"] == "tool_use":
                    trace.append({"role": "tool_call", "tool": b["name"], "input": b["input"]})
                elif b["type"] == "tool_result":
                    c = b.get("content") or ""
                    c = c if isinstance(c, str) else " ".join(x.get("text", "[image]") for x in c)
                    trace.append({"role": "tool_result", "error": bool(b.get("is_error")), "text": c[:3000]})
        elif e["type"] == "result":
            end = e
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text("".join(_scrub(json.dumps(t), workspace) + "\n" for t in trace))
    if not end or end.get("is_error"):
        raise AgentError(f"{name} failed: {str(end.get('result') or proc.stderr or proc.stdout)[-800:]}")

    calls = [t for t in trace if t["role"] == "tool_call"]
    return {
        "agent": name, "model": model, "seconds": round(time.time() - start, 1), "turns": end.get("num_turns"),
        "cost_usd": round(end.get("total_cost_usd") or 0, 4), "tool_calls": len(calls),
        "ds_commands": [c["input"].get("command", "") for c in calls if c["tool"] == "Bash"],
        "blocked_calls": [json.loads(_scrub(json.dumps(
            {"tool": d["tool_name"], "input": str(d["tool_input"])[:300]}), workspace))
            for d in end.get("permission_denials") or []],
        "sneaky_calls": [_scrub(json.dumps(c)[:400], workspace) for c in calls if SNEAKY.search(json.dumps(c["input"]))],
    }
