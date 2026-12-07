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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _campaign_lock as lockmod  # noqa: E402
LMP = Path(os.environ.get("HOME", "~")).expanduser() / ".cache" / "oh-my-mlip" / "lammps" / "build" / "lmp"


# The same rule as distill_bootstrap.refuse_stale_lmp (kept import-free of it):
# the engine's exporter writes one .bin magic, and pair_style nnmtp carries the
# magics it reads as string literals.
NNMTP_MAGICS = ("NNMTP1", "NNMTPF")


def stale_lmp(repo: str | None, lmp_bin: Path) -> str | None:
    """Why lmp_bin cannot read the students this engine exports, or None."""
    common = Path(repo) / "ontheflydistill" / "common.py" if repo else None
    if common is None or not common.is_file() or not lmp_bin.is_file():
        return None
    text = common.read_text(encoding="utf-8", errors="replace")
    magic = "NNMTPF" if "NNMTPF" in text else ("NNMTP1" if "NNMTP1" in text else None)
    data = lmp_bin.read_bytes()
    reads = [m for m in NNMTP_MAGICS if m.encode() in data]
    if magic is None or magic in reads:
        return None
    return f"{lmp_bin} reads {reads or 'no known NN-MTP format'} model files; the engine at {repo} writes {magic}"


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


def teacher_python(teacher: str | None, home: Path = HOME) -> str:
    """The teacher env's interpreter: distill_bootstrap.py and distill_verify.py
    need numpy, ase and pyyaml, which the `python3` that runs this campaign
    (AGENTS.md) need not have. Falls back to this interpreter."""
    if teacher:
        try:
            sys.path.insert(0, str(home))
            from oh_my_mlip import resolve
            py = resolve(teacher)["python"]
            if py and os.access(py, os.X_OK):
                return py
        except Exception:  # noqa: BLE001 - bootstrap names an unknown teacher itself
            pass
    return sys.executable


def chain_script(work: Path, repo: str | None, lmp: Path, home: Path = HOME, run_id: str = "",
                 python: str | None = None) -> str:
    """The detached chain. It ends by publishing .campaign/result.json (atomic
    rename) with every step's return code, so `report` never has to guess."""
    q = shlex.quote
    lines = ["set -u", f"cd {q(str(work))}", f"RUN_ID={q(run_id)}",
             "build_rc=null; loop_rc=null; verify_rc=null",
             "publish() { printf '{\"run_id\": \"%s\", \"build_rc\": %s, \"loop_rc\": %s, \"verify_rc\": %s}\\n' "
             "\"$RUN_ID\" \"$build_rc\" \"$loop_rc\" \"$verify_rc\" > .campaign/result.json.tmp && "
             "mv .campaign/result.json.tmp .campaign/result.json; }"]
    if not lmp.exists():
        if repo:
            lines.append(f"bash {q(str(home / 'scripts' / 'build_lammps_nnmtp.sh'))} --repo {q(repo)}; build_rc=$?")
        else:
            lines.append("echo 'no nnmtp LAMMPS binary and no --repo to build it' >&2; build_rc=10")
        lines.append('if [ "$build_rc" != 0 ]; then publish; exit 10; fi')
    lines.append("bash run_distill.sh; loop_rc=$?")
    lines.append(f"if [ -f acceptance.json ]; then {q(python or sys.executable)} "
                 f"{q(str(home / 'scripts' / 'distill_verify.py'))} --work {q(str(work))} --json "
                 f"> .campaign/verify.json; verify_rc=$?; fi")
    lines.append("publish")
    lines.append('if [ "$loop_rc" != 0 ]; then exit "$loop_rc"; fi')
    lines.append('if [ "$verify_rc" != null ] && [ "$verify_rc" != 0 ]; then exit 20; fi')
    lines.append("exit 0")
    return "\n".join(lines) + "\n"


def start(argv: list[str], home: Path = HOME, lmp: Path = LMP, bootstrap_cmd: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="distill_campaign.py start")
    ap.add_argument("--work", required=True)
    ap.add_argument("--repo", default=os.environ.get("ONTHEFLY_REPO"))
    ap.add_argument("--lmp-bin", default=None)
    known, rest = ap.parse_known_args(argv)
    work = Path(known.work).expanduser().resolve()
    if known.lmp_bin:   # passed on to distill_bootstrap.py as given
        rest += ["--lmp-bin", known.lmp_bin]
    camp = work / ".campaign"
    try:
        lock = lockmod.acquire(camp, "start.lock")   # held through bootstrap and launch
    except lockmod.Busy:
        print(json.dumps({"started": False, "running": True, "note": "another start is in progress"}))
        return 0
    try:   # released on every return, a failed bootstrap included, so a retry can take it
        state = json.loads(_status_path(work).read_text()) if _status_path(work).exists() else {}
        teacher = next((rest[i + 1] for i, a in enumerate(rest[:-1]) if a == "--teacher"), None)
        python = teacher_python(teacher, home) if teacher else (state.get("python") or teacher_python(None, home))
        if pid_alive(state.get("pid")):
            print(json.dumps({"started": False, "running": True, "pid": state["pid"],
                              "note": "already running; poll with report --wait"}))
            return 0
        # LAMMPS: the campaign builds only its default binary. A default binary built
        # from older pair_nnmtp sources is kept under another name and rebuilt by the
        # chain (bootstrap refuses a stale one); a --lmp-bin of the user's is never
        # touched, so a missing or stale one stops here.
        target = Path(known.lmp_bin).expanduser().resolve() if known.lmp_bin else lmp
        why = stale_lmp(known.repo, target)
        if known.lmp_bin and (why or not target.exists()):
            err = why or f"--lmp-bin {target} does not exist"
            print(json.dumps({"started": False, "finished": True, "step": "lammps", "error":
                              f"{err}. Rebuild it (scripts/build_lammps_nnmtp.sh --repo <engine>) or drop --lmp-bin "
                              "to let the campaign build its own."}))
            return 2
        lmp_note = None
        if why:
            aside = target.with_name(f"{target.name}.stale-{time.strftime('%Y%m%dT%H%M%S')}")
            target.rename(aside)
            lmp_note = f"{why}; kept as {aside}, rebuilt before the loop"
        if not (work / "run_distill.sh").exists():
            cmd = (bootstrap_cmd or [python, str(home / "scripts" / "distill_bootstrap.py")]) \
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
        for stale in ("verify.json", "result.json"):   # never report an earlier run's outcome
            (camp / stale).unlink(missing_ok=True)
        run_id = time.strftime("%Y%m%dT%H%M%S") + f"-{os.getpid()}"
        script = camp / "chain.sh"
        script.write_text(chain_script(work, known.repo, target, home, run_id, python))
        with (camp / "chain.log").open("a") as log:
            proc = subprocess.Popen(["bash", str(script)], cwd=str(work), stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
        state.update(pid=proc.pid, run_id=run_id, started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), chain=str(script),
                     log=str(camp / "chain.log"), resumed=bool(state.get("pid")), lmp=str(target), lmp_note=lmp_note,
                     python=python)
        lockmod.write_json_atomic(_status_path(work), state)
        print(json.dumps({"started": True, "pid": proc.pid, "work": str(work),
                          **({"lammps": lmp_note} if lmp_note else {}),
                          "poll": f"python3 {home / 'scripts' / 'distill_campaign.py'} report --work {work} --wait"}))
        return 0
    finally:
        lock.close()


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
    result = None
    rpath = work / ".campaign" / "result.json"
    if rpath.exists():
        try:
            result = json.loads(rpath.read_text())
        except json.JSONDecodeError:
            result = None
    if result and result.get("run_id") != state.get("run_id"):
        result = None
    finished = bool(state) and not running
    out = {"finished": finished, "running": running, "pid": state.get("pid"), "run_id": state.get("run_id"),
           "al_status": al_status, "result": result, "verify": verify if result else None,
           "log": state.get("log"), "work": str(work)}
    if finished:
        if result is None:
            out["ok"], out["error"] = False, f"the chain ended without publishing its result; see {state.get('log')}"
        else:
            out["ok"] = result.get("build_rc") in (None, 0) and result.get("loop_rc") == 0 \
                and result.get("verify_rc") in (None, 0)
            if result.get("build_rc") not in (None, 0):
                out["error"] = f"LAMMPS build failed (rc {result['build_rc']}); see {state.get('log')}"
            elif result.get("loop_rc") != 0:
                out["error"] = f"the distillation loop exited {result.get('loop_rc')}; see {state.get('log')}"
            elif result.get("verify_rc") not in (None, 0):
                out["error"] = f"distill_verify did not pass (rc {result['verify_rc']})"
    return out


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
