#!/usr/bin/env python3
"""distill_campaign.py -- one command for a distillation run, start to verdict.

  python3 scripts/distill_campaign.py start --teacher <variant> --structure <file> --work <dir> \
      [--repo <engine>] [--target-ps F] [any further distill_bootstrap.py option, e.g. --acceptance ...]
  python3 scripts/distill_campaign.py report --work <dir> [--wait [SECONDS]]

`start`:
  1. scripts/distill_bootstrap.py with the given options writes the work dir
     (skipped when <dir>/run_distill.sh already exists: a second `start` resumes);
  2. one detached chain is launched, logged to <dir>/.campaign/chain.log:
     scripts/build_lammps_nnmtp.sh when the nnmtp LAMMPS binary is missing, then
     `bash run_distill.sh`, then (when the work dir has acceptance.json)
     scripts/distill_verify.py --work <dir> --json > <dir>/.campaign/verify.json.
  A chain that is still running is never started twice.

`report` reads <dir>/.campaign/status.json, the chain's pid, the engine's
<dir>/run/.al_status and verify.json; `--wait` blocks until the chain ends, the
loop status changes, or SECONDS pass (default 540). Its last stdout line is one
JSON object with `finished`.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

HOME = Path(os.environ.get("OH_MY_MLIP_HOME") or Path(__file__).resolve().parent.parent)
LMP = Path(os.environ.get("HOME", "~")).expanduser() / ".cache" / "oh-my-mlip" / "lammps" / "build" / "lmp"


def _status_path(work: Path) -> Path:
    return work / ".campaign" / "status.json"


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # an exited child not yet reaped by its parent is not running
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def chain_script(work: Path, repo: str | None, lmp: Path, home: Path = HOME) -> str:
    q = shlex.quote
    lines = ["set -u", f"cd {q(str(work))}"]
    if not lmp.exists():
        if repo:
            lines.append(f"bash {q(str(home / 'scripts' / 'build_lammps_nnmtp.sh'))} --repo {q(repo)} || exit 10")
        else:
            lines.append("echo 'no nnmtp LAMMPS binary and no --repo to build it' >&2; exit 10")
    lines.append("bash run_distill.sh; rc=$?")
    lines.append(f"if [ -f acceptance.json ]; then {q(sys.executable)} "
                 f"{q(str(home / 'scripts' / 'distill_verify.py'))} --work {q(str(work))} --json "
                 f"> .campaign/verify.json; fi")
    lines.append("exit $rc")
    return "\n".join(lines) + "\n"


def start(argv: list[str], home: Path = HOME, lmp: Path = LMP, bootstrap_cmd: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="distill_campaign.py start")
    ap.add_argument("--work", required=True)
    ap.add_argument("--repo", default=os.environ.get("ONTHEFLY_REPO"))
    known, rest = ap.parse_known_args(argv)
    work = Path(known.work).expanduser().resolve()
    camp = work / ".campaign"
    state = json.loads(_status_path(work).read_text()) if _status_path(work).exists() else {}
    if pid_alive(state.get("pid")):
        print(json.dumps({"started": False, "running": True, "pid": state["pid"],
                          "note": "already running; poll with report --wait"}))
        return 0
    if not (work / "run_distill.sh").exists():
        cmd = (bootstrap_cmd or [sys.executable, str(home / "scripts" / "distill_bootstrap.py")]) \
            + ["--work", str(work)] + (["--repo", known.repo] if known.repo else []) + rest
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stdout + proc.stderr, file=sys.stderr)
            print(json.dumps({"started": False, "finished": True, "step": "bootstrap",
                              "returncode": proc.returncode, "error": (proc.stderr or proc.stdout).strip()[-500:]}))
            return proc.returncode
        camp.mkdir(parents=True, exist_ok=True)
        (camp / "bootstrap.log").write_text(proc.stdout + proc.stderr)
        state["bootstrap"] = {"command": cmd}
    camp.mkdir(parents=True, exist_ok=True)
    script = camp / "chain.sh"
    script.write_text(chain_script(work, known.repo, lmp, home))
    with (camp / "chain.log").open("a") as log:
        proc = subprocess.Popen(["bash", str(script)], cwd=str(work), stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    state.update(pid=proc.pid, started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), chain=str(script),
                 log=str(camp / "chain.log"), resumed=bool(state.get("pid")))
    _status_path(work).write_text(json.dumps(state, indent=1) + "\n")
    print(json.dumps({"started": True, "pid": proc.pid, "work": str(work),
                      "poll": f"python3 {home / 'scripts' / 'distill_campaign.py'} report --work {work} --wait"}))
    return 0


def snapshot(work: Path) -> dict:
    state = json.loads(_status_path(work).read_text()) if _status_path(work).exists() else {}
    running = pid_alive(state.get("pid"))
    al = work / "run" / ".al_status"
    al_status = al.read_text(encoding="utf-8", errors="replace").strip()[-500:] if al.exists() else None
    verify = None
    vpath = work / ".campaign" / "verify.json"
    if vpath.exists():
        try:
            verify = json.loads(vpath.read_text().strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            verify = {"unreadable": str(vpath)}
    return {"finished": bool(state) and not running, "running": running, "pid": state.get("pid"),
            "al_status": al_status, "verify": verify, "log": state.get("log"), "work": str(work)}


def report(work: Path, wait: float | None) -> int:
    if wait is not None:
        first = snapshot(work)
        deadline = time.monotonic() + wait
        while not first["finished"] and time.monotonic() < deadline:
            time.sleep(min(5.0, max(0.0, deadline - time.monotonic())))
            now = snapshot(work)
            if now["finished"] or now["al_status"] != first["al_status"]:
                break
    print(json.dumps(snapshot(work)))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in ("start", "report"):
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    if argv[0] == "start":
        return start(argv[1:])
    ap = argparse.ArgumentParser(prog="distill_campaign.py report")
    ap.add_argument("--work", required=True)
    ap.add_argument("--wait", nargs="?", type=float, const=540.0, default=None, metavar="SECONDS")
    args = ap.parse_args(argv[1:])
    return report(Path(args.work).expanduser().resolve(), args.wait)


if __name__ == "__main__":
    sys.exit(main())
