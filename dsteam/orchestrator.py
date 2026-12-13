"""The boss. It is plain code, not an LLM, because it holds the hold-out.

    python -m dsteam.orchestrator titanic

Order: split -> lead -> auditor -> EDA -> features -> models -> skeptic
       -> (fix loop) -> freeze -> open the hold-out ONCE -> reporter
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import sklearn

from . import contracts
from .agents import run_agent
from .claims import unsupported_numbers
from .datasets import DATASETS, load_split, sha256_text, to_csv_text
from .final import score_holdout
from .plots import all_figures
from .sandbox import command as sandboxed
from .workspace import Workspace, file_sha

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
SEED = 2026
MAX_FIX_ROUNDS = 2

STAGES = {  # agent -> (hand-over files to check, what to do)
    "ds-lead": (["plan"], "Frame the problem. Write artifacts/plan.json."),
    "data-auditor": (["audit"], "Audit the data and hunt for leakage. Write artifacts/audit.json."),
    "eda-analyst": (["eda"], "Explore the training data. Write artifacts/scripts/eda.py, the plots and artifacts/eda.json."),
    "feature-engineer": (["features"], "Write artifacts/features.py and artifacts/features.json."),
    "model-builder": (["model_plan", "model_choice"], "Run the bake-off. Write artifacts/model_plan.json and artifacts/model_choice.json."),
    "skeptic": (["verdict"], "Review everything. Decide if the hold-out may be opened. Write artifacts/verdict.json."),
}
# Proof of work: these tool results must exist, or the hand-over is refused.
EVIDENCE = {
    "data-auditor": ["harness/profile.json", "harness/leakscan.json"],
    "eda-analyst": ["artifacts/scripts/eda.py"],
    "model-builder": ["harness/cv_results.json"],
    "skeptic": ["harness/gates.json"],
}
BUILDERS = ["data-auditor", "eda-analyst", "feature-engineer", "model-builder"]

TASK = """# Task

**{title}.** {question}

- Target column: `{target}` (1 = yes). Positive rate in the training rows: {rate}.
- The prediction is made at this moment: {decision_time}
- Training rows: {rows} in `data/train.csv`. The hold-out rows are not in this workspace.

## Where things are

| Path | What | Who writes it |
| --- | --- | --- |
| `card.json` | Column descriptions and types | orchestrator |
| `data/train.csv` | Training rows | nobody (read-only) |
| `harness/` | Measured results | the `ds` tool only |
| `artifacts/` | Your team's work | agents, each only its own files |

## The `ds` command

`ds` is the only shell command that works. You are already in the workspace root. Run one `ds` command in each Bash call: no `cd`, no `cat`, no pipes, no `>`, no heredocs, no `python`. Other shell commands are refused.

Make and change files with the Write and Edit tools. Read files with the Read tool. You can write only the files that your role owns.

`ds profile` · `ds leakscan` · `ds run <script.py>` · `ds checkfeatures` · `ds train` · `ds gates` · `ds validate <{stages}>` · `ds claims`
"""


class Stop(RuntimeError):
    pass


class Vault:
    """Keeps the hold-out in memory. It is never written to disk while agents work."""

    def __init__(self, holdout, sha: str):
        self._df, self._sha = holdout, sha

    def open(self):
        if self._df is None:
            raise Stop("the hold-out was opened before: it can be opened only one time")
        df, self._df = self._df, None
        if sha256_text(to_csv_text(df)) != self._sha:
            raise Stop("the hold-out does not match its fingerprint")
        return df


class Run:
    def __init__(self, name: str, model: str, budget: float, resume: bool, new_run: bool):
        self.ds, self.model, self.budget = DATASETS[name], model, budget
        self.out = RUNS / name
        self.state_path = REPO / ".state" / f"{name}.json"
        if (self.out / "harness/results.json").exists() and not new_run and not resume:
            raise Stop(f"'{name}' already has a hold-out score. A second look makes it dishonest. "
                       "Use --new-run if you accept that; it is logged.")
        split = load_split(self.ds, SEED)
        if resume:
            self.state = json.loads(self.state_path.read_text())
            if self.state["sha256_holdout"] != split.report["sha256_holdout"]:
                raise Stop("cannot resume: the split is not the same")
            if self.state["opened"]:
                raise Stop("cannot resume: the hold-out was opened in this run")
        else:
            self.state = {"workspace": tempfile.mkdtemp(prefix=f"dsteam_{name}_"), "done": [], "agents": [],
                          "opened": False, "fix_rounds": 0, "sha256_holdout": split.report["sha256_holdout"]}
        self.ws = Workspace(Path(self.state["workspace"]))
        self.vault = Vault(split.holdout, split.report["sha256_holdout"])
        if not resume:
            self._create_workspace(split)
        self.save()

    def _create_workspace(self, split) -> None:
        root, ds = self.ws.root, self.ds
        for d in ("data", "harness", "artifacts/figures", "artifacts/scripts", "artifacts/scratch"):
            (root / d).mkdir(parents=True)
        (root / "data/train.csv").write_text(to_csv_text(split.train))
        for d in ("agents", "skills"):
            shutil.copytree(REPO / ".claude" / d, root / ".claude" / d)
        self.ws.write("card.json", {
            "dataset": ds.name, "title": ds.title, "question": ds.question, "target": ds.target,
            "decision_time": ds.decision_time, "columns": ds.columns, "schema": split.schema,
            "slices": list(ds.slices), "group_key": ds.group_key, "cv_repeats": ds.cv_repeats,
            "sha256_train_file": file_sha(root / "data/train.csv"), "split": split.report,
        })
        (root / "task.md").write_text(TASK.format(
            title=ds.title, question=ds.question, target=ds.target, decision_time=ds.decision_time,
            rate=split.report["positive_rate_train"], rows=split.report["rows_train"], stages="|".join(contracts.REQUIRED)))
        self.ws.log({"event": "split", "sha256_holdout": split.report["sha256_holdout"]})

    def save(self) -> None:
        self.state_path.parent.mkdir(exist_ok=True)
        self.state_path.write_text(json.dumps(self.state, indent=1))

    def say(self, msg: str) -> None:
        print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)

    # --- agents ---
    def agent(self, name: str, task: str, tag: str) -> None:
        self.say(f"{name} starts ({tag})")
        prompt = ("Read task.md first. Then do your part of the project, by your skills.\n\n" + task)
        info = run_agent(name, prompt, self.ws.root, self.ws.root / "traces" / f"{tag}.jsonl", self.model, self.budget)
        self.state["agents"].append({"tag": tag, **info})
        self.save()
        self.say(f"{name} done: {info['seconds']:.0f}s, {info['tool_calls']} tool calls, "
                 f"{len(info['blocked_calls'])} blocked, ${info['cost_usd']:.2f}")

    def problems(self, name: str) -> list[str]:
        out, cols = [], [c for c in self.ws.card["schema"] if c != self.ws.target]
        for stage in STAGES[name][0]:
            path = f"artifacts/{stage}.json"
            try:
                out += contracts.problems(stage, self.ws.read(path), cols)
            except (FileNotFoundError, json.JSONDecodeError) as e:
                out.append(f"{path}: {type(e).__name__}")
        out += [f"{f} is missing: run the `ds` step that makes it" for f in EVIDENCE.get(name, [])
                if not (self.ws.root / f).exists()]
        if name == "eda-analyst" and not list((self.ws.artifacts / "figures").glob("eda_*.png")):
            out.append("no plots in artifacts/figures/eda_*.png: run your script with `ds run`")
        if name == "model-builder" and not out:
            chosen = self.ws.read("artifacts/model_choice.json")["chosen"]
            if chosen not in self.ws.read("harness/cv_results.json")["candidates"]:
                out.append(f"'{chosen}' is not in the last `ds train` table")
        if name == "feature-engineer" and not out:
            r = self.tool("checkfeatures")
            if r.returncode:
                out.append((r.stderr or r.stdout).strip()[-800:])
        return out

    def stage(self, name: str, extra: str = "") -> None:
        tag = f"{len(self.state['done']) + 1:02d}_{name}"
        task = STAGES[name][1] + extra
        self.agent(name, task, tag)
        if bad := self.problems(name):
            self.say(f"{name}: hand-over refused, one retry: {bad}")
            self.agent(name, f"{task}\n\nYour files exist but the check refused them. Fix only this:\n- " + "\n- ".join(bad), tag + "_retry")
            if bad := self.problems(name):
                raise Stop(f"{name} could not give a valid hand-over: {bad}")
        self.state["done"].append(name)
        self.save()

    def tool(self, *argv: str):
        return subprocess.run(sandboxed(list(argv), self.ws.root), capture_output=True, text=True)

    def gates(self) -> dict:
        """The orchestrator runs the gates itself. It does not trust the skeptic's copy."""
        r = self.tool("gates")
        if r.returncode:
            raise Stop(f"gates crashed: {r.stderr[-800:]}")
        g = self.ws.read("harness/gates.json")
        self.say(f"gates: {g['count']}")
        return g

    def review(self) -> None:
        """Skeptic + gates. Blocking issues go back to their owner, at most two times."""
        while True:
            self.stage("skeptic")
            verdict, gates = self.ws.read("artifacts/verdict.json"), self.gates()
            n = self.state["fix_rounds"]
            self.ws.write(f"harness/review_round_{n + 1}.json", {
                "verdict": verdict, "gate_count": gates["count"],
                "failed_gates": [g for g in gates["gates"] if g["status"] == "fail"]})
            self.say(f"skeptic says: {verdict['verdict']}")
            if verdict["verdict"] == "go" and gates["ok"]:
                return
            if verdict["verdict"] == "stop":
                raise Stop("the skeptic stopped the project; the hold-out stays closed")
            if n >= MAX_FIX_ROUNDS:
                raise Stop("still not clean after the last fix round; the hold-out stays closed")
            issues = [i for i in verdict["issues"] if i["severity"] == "blocking"]
            issues += [{"owner": "data-auditor" if g["gate"] == "suspicious_columns_handled" else
                        "feature-engineer" if "feature" in g["gate"] and "match" not in g["gate"] else "model-builder",
                        "finding": g["gate"], "evidence": g["detail"], "fix": "make this gate pass"}
                       for g in gates["gates"] if g["status"] == "fail"]
            self.state["fix_rounds"] += 1
            owners = {i["owner"] for i in issues}
            first = min(BUILDERS.index(o) for o in owners)
            for name in BUILDERS[first:]:
                if name == "eda-analyst" and name not in owners:
                    continue
                mine = [i for i in issues if i["owner"] == name]
                note = "\n\nThis is a fix round. Files from the last round exist: update them, do not start again.\n"
                note += ("Repair these issues from the review:\n" + json.dumps(mine, indent=1) if mine else
                         "A step before yours changed. Check if your files must change too, and run your checks again.")
                self.stage(name, note)

    # --- the one look ---
    def open_holdout(self) -> dict:
        frozen = {f: file_sha(self.ws.root / f) for f in (
            "artifacts/plan.json", "artifacts/audit.json", "artifacts/features.py",
            "artifacts/model_choice.json", "harness/cv_results.json")}
        self.ws.write("harness/freeze.json", frozen)
        self.ws.log({"event": "freeze", "files": frozen})
        self.state["opened"] = True
        self.save()
        self.ws.log({"event": "holdout_opened", "sha256_holdout": self.state["sha256_holdout"]})
        with (RUNS / "HOLDOUT_LOG.md").open("a") as f:
            f.write(f"| {dt.datetime.now():%Y-%m-%d %H:%M} | {self.ds.name} | {self.state['sha256_holdout'][:16]} |\n")
        self.say("hold-out opened (one time)")
        results, extra = score_holdout(self.ws, self.vault.open())
        self.ws.write("harness/results.json", results)
        all_figures(results, extra, self.ws.artifacts / "figures")
        extra["predictions"].to_csv(self.ws.harness / "holdout_predictions.csv", index=False)
        joblib.dump({"chosen": results["chosen_name"], "estimator": extra["model"].named_steps["model"],
                     "prep": extra["model"].named_steps["prep"], "sklearn": sklearn.__version__},
                    self.ws.harness / "model.joblib", compress=3)
        return results

    def report(self) -> None:
        self.agent("reporter", "The hold-out is scored. Write artifacts/report.md.", "90_reporter")
        for attempt in range(2):
            try:
                bad = unsupported_numbers(self.ws)
            except FileNotFoundError:
                bad = ["artifacts/report.md does not exist: write it with the Write tool"]
            if not bad:
                return
            self.say(f"report refused: {bad}")
            if attempt == 0:
                self.agent("reporter", "The check refused artifacts/report.md. If a number has no source, "
                           "remove it or use the saved number:\n" + "\n".join(bad), "91_reporter_retry")
        self.ws.write("harness/unsupported_claims.json", bad)

    def trace_audit(self) -> dict:
        a = self.state["agents"]
        out = {
            "agents_started": len(a), "tool_calls": sum(x["tool_calls"] for x in a),
            "blocked_calls": [{"tag": x["tag"], **b} for x in a for b in x["blocked_calls"]],
            "sneaky_calls": [{"tag": x["tag"], "call": s} for x in a for s in x["sneaky_calls"]],
            "total_cost_usd": round(sum(x["cost_usd"] for x in a), 2),
            "total_minutes": round(sum(x["seconds"] for x in a) / 60, 1), "fix_rounds": self.state["fix_rounds"],
            "per_agent": [{k: x[k] for k in ("tag", "agent", "model", "seconds", "turns", "tool_calls", "cost_usd", "ds_commands")} for x in a],
        }
        self.ws.write("harness/trace_audit.json", out)
        return out

    def export(self) -> None:
        if self.out.exists():
            shutil.rmtree(self.out)
        shutil.copytree(self.ws.root, self.out, ignore=shutil.ignore_patterns(".claude", "scratch", "__pycache__"))
        self.say(f"saved to {self.out.relative_to(REPO)}")

    def go(self) -> None:
        check = self.tool("--help")
        if check.returncode:
            raise Stop(f"the sandbox does not work on this computer: {check.stderr[-400:]}")
        try:
            for name in ("ds-lead", *BUILDERS):
                if name not in self.state["done"]:
                    self.stage(name)
            self.review()
            t = self.trace_audit()
            if t["sneaky_calls"]:
                raise Stop(f"an agent tried to reach outside data: {t['sneaky_calls']}")
            r = self.open_holdout()
            self.say(f"hold-out AUC {r['holdout']['chosen']['metrics']['roc_auc']} {r['holdout']['chosen']['ci95']['roc_auc']}")
            self.report()
        finally:
            self.trace_audit()
            self.export()


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the data science team on one dataset")
    ap.add_argument("dataset", choices=sorted(DATASETS))
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--budget", type=float, default=3.0, help="maximum USD for each agent")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--new-run", action="store_true", help="allow a second hold-out look (logged)")
    a = ap.parse_args()
    try:
        Run(a.dataset, a.model, a.budget, a.resume, a.new_run).go()
    except Stop as e:
        sys.exit(f"STOPPED: {e}")


if __name__ == "__main__":
    main()
