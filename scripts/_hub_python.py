"""Find an installed hub env interpreter that has the given modules, and re-exec
a script under it. The campaign drivers run under whatever `python3` the user or
agent has, which on a fresh machine has only the standard library; scripts that
need numpy, ase or pyyaml re-run themselves under a model env instead (stdlib only)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def hub_python_with(modules: tuple[str, ...], home: Path | None = None) -> str | None:
    """The first installed hub env (registry order) whose interpreter imports all
    of `modules`, or None when there is no hub or no such env."""
    home = Path(home or os.environ.get("OH_MY_MLIP_HOME") or Path(__file__).resolve().parent.parent)
    try:
        sys.path.insert(0, str(home))
        from oh_my_mlip import resolve
        reg = json.loads((home / "models.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - no hub to search
        return None
    seen: set[str] = set()
    for family, spec in reg.items():
        for version in (spec.get("versions") or {}) if not family.startswith("_") else ():
            try:
                py = resolve(version)["python"]
            except Exception:  # noqa: BLE001 - not installed / not resolvable here
                continue
            if not py or py in seen or not os.access(py, os.X_OK):
                continue
            seen.add(py)
            if subprocess.run([py, "-c", "import " + ", ".join(modules)], capture_output=True).returncode == 0:
                return py
    return None


def reexec_or_stop(script: str, modules: tuple[str, ...], exc: Exception, marker: str) -> None:
    """Called from a script's `except ImportError`. Run as a program (not yet
    re-executed): exec the same argv under a hub env that has `modules`. Otherwise
    stop with a message that says what is missing. Never returns."""
    name = Path(script).name
    if os.environ.get(marker) != "1":
        py = hub_python_with(modules)
        if py:
            os.execve(py, [py, str(Path(script).resolve()), *sys.argv[1:]], {**os.environ, marker: "1"})
    raise SystemExit(f"[stop] {name} needs {' and '.join(modules)} ({exc}) and found no installed hub env that has "
                     f"them; install any model (./install.sh <model>) or run it with an env's python")
