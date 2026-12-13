"""Run `ds` in bubblewrap: no network, no home folder, only the workspace.

`ds run script.py` executes free-form agent code, so it gets less access still:
it can write only to artifacts/figures and artifacts/scratch.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _python_homes() -> set[str]:
    """Each folder on the symlink chain of this Python (uv links through two of them)."""
    homes, p = {sys.base_prefix, sys.prefix}, sys.executable
    while os.path.islink(p):
        p = os.path.normpath(os.path.join(os.path.dirname(p), os.readlink(p)))
        homes.add(os.path.dirname(os.path.dirname(p)))
    return {h for h in homes if h not in ("/", "/usr")}


def command(argv: list[str], workspace: Path) -> list[str]:
    workspace = workspace.resolve()
    free_code = argv[:1] == ["run"]
    for d in ("artifacts/figures", "artifacts/scratch", "harness"):
        (workspace / d).mkdir(parents=True, exist_ok=True)
    cmd = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
           "--tmpfs", "/home", "--tmpfs", "/tmp", "--tmpfs", "/run"]
    for p in sorted({*_python_homes(), str(REPO / "dsteam")}):
        cmd += ["--ro-bind", p, p]
    cmd += ["--ro-bind" if free_code else "--bind", str(workspace), str(workspace)]
    if free_code:
        for d in ("artifacts/figures", "artifacts/scratch"):
            cmd += ["--bind", str(workspace / d), str(workspace / d)]
    else:
        cmd += ["--ro-bind", str(workspace / "data"), str(workspace / "data")]
    cmd += ["--unshare-net", "--unshare-pid", "--die-with-parent", "--new-session",
            "--clearenv", "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "HOME", "/tmp",
            "--setenv", "MPLCONFIGDIR", "/tmp/mpl", "--setenv", "MPLBACKEND", "Agg",
            "--setenv", "PYTHONPATH", str(REPO), "--setenv", "DSTEAM_SANDBOXED", "1",
            "--chdir", str(workspace)]
    return cmd + [sys.executable, "-P", "-m", "dsteam.cli", *argv]


def main() -> None:
    workspace = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / "card.json").exists()), None)
    if workspace is None:
        sys.exit("ds: run this inside a dsteam workspace (card.json not found)")
    if not shutil.which("bwrap"):
        sys.exit("ds: bubblewrap is required (Ubuntu: sudo apt install bubblewrap)")
    cmd = command(sys.argv[1:], workspace)
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
