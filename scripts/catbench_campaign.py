#!/usr/bin/env python3
"""catbench_campaign.py -- one command for a CatBench benchmark over many models.

  python3 scripts/catbench_campaign.py --dataset <tag | path/to/<tag>_adsorption.json> \
      --models <A,B | all> [--all-versions] [--d3] [--catbench-version V] [--calc-num N] --out DIR
  python3 scripts/catbench_campaign.py report --out DIR [--wait [SECONDS]]

What it does, in order, never stopping on one model's failure:
  1. dataset: a path is linked into DIR/raw_data/ under its tag; a tag is fetched
     by the quickstart when missing;
  2. `run_examples/catbench_quickstart.py --emit-only` writes one job per model
     (jobs/run_catbench_<MLIP>.sh via scripts/catbench_jobgen.py);
  3. each job runs, one model at a time, with its full log in DIR/.campaign/;
     a CUDA out-of-memory failure is retried once with calc_num 1 (the job is
     regenerated with --calc-num 1 and the retry is recorded);
  4. `scripts/catbench_report.py` over the models that finished -> DIR/report/.

DIR/.campaign/status.json is rewritten after every step (per model: status
ok / failed / oom_retried_ok / not_attempted, note, log). The last stdout line
of a run and of `report` is one JSON object with `finished` and the counts.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HOME = Path(os.environ.get("OH_MY_MLIP_HOME") or Path(__file__).resolve().parent.parent)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _campaign_lock as lockmod  # noqa: E402
OOM_RE = re.compile(r"CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def catbench_pin(home: Path = HOME) -> str | None:
    if os.environ.get("OMM_CATBENCH_VERSION"):
        return os.environ["OMM_CATBENCH_VERSION"]
    try:
        m = re.search(r'CATBENCH_PIN="\$\{OMM_CATBENCH_VERSION:-([^}]+)\}"', (home / "install.sh").read_text())
    except OSError:
        return None
    return m.group(1) if m else None


def stage_dataset(dataset: str, out: Path) -> str:
    """The tag; a file path is linked into out/raw_data/<tag>_adsorption.json."""
    p = Path(dataset).expanduser()
    if p.suffix == ".json" and p.is_file():
        tag = p.name[: -len("_adsorption.json")] if p.name.endswith("_adsorption.json") else p.stem
        dest = out / "raw_data" / f"{tag}_adsorption.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.symlink_to(p.resolve())
        return tag
    return dataset


class Campaign:
    def __init__(self, out: Path, home: Path = HOME, python: str = sys.executable, runner: list[str] | None = None):
        self.out, self.home, self.python = out, home, python
        self.runner = runner or ["bash"]
        self.dir = out / ".campaign"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state: dict = {"finished": False, "started": utc_now(), "driver_pid": os.getpid(),
                            "models": {}, "steps": {}}

    def save(self) -> None:
        self.state["updated"] = utc_now()
        counts: dict[str, int] = {}
        for row in self.state["models"].values():
            counts[row["status"]] = counts.get(row["status"], 0) + 1
        self.state["counts"] = counts
        lockmod.write_json_atomic(self.dir / "status.json", self.state)

    def run(self, cmd: list[str], log_name: str, cwd: Path | None = None) -> tuple[int, Path]:
        log = self.dir / log_name
        with log.open("w", encoding="utf-8") as fh:
            rc = subprocess.run(cmd, cwd=str(cwd or self.out), stdout=fh, stderr=subprocess.STDOUT,
                                text=True, errors="replace").returncode
        return rc, log

    def quickstart(self, tag: str, models: str, args) -> list[str]:
        cmd = [self.python, str(self.home / "run_examples" / "catbench_quickstart.py"), tag,
               "--emit-only", "--catbench-version", args.catbench_version, "--calc-num", str(args.calc_num)]
        names = [m.strip() for m in models.split(",") if m.strip()]
        registry = json.loads((self.home / "models.json").read_text(encoding="utf-8"))
        families = {f for f in registry if not f.startswith("_")}
        versions = [n for n in names if n not in families and registry_family(n, self.home)]
        if models.lower() == "all":
            pass
        elif versions and len(versions) == len(names):
            cmd += ["--versions", ",".join(names)]   # exact variants (a roster such as Fig.2's)
        elif versions:
            self.state["models"]["(jobgen)"] = {
                "status": "failed", "log": None,
                "note": f"give either families or versions in --models, not both (versions: {versions})"}
            self.save()
            return []
        else:
            cmd += ["--only", models]
        if args.all_versions:
            cmd.append("--all-versions")
        if args.d3:
            cmd.append("--d3")
        rc, log = self.run(cmd, "quickstart.log")
        self.state["steps"]["jobgen"] = {"returncode": rc, "log": str(log), "command": cmd}
        if rc != 0:   # never run jobs that this invocation did not write
            self.state["models"]["(jobgen)"] = {"status": "failed", "note": _tail(log), "log": str(log)}
            self.save()
            return []
        skipped = self.out / "jobs" / "skipped_versions.json"
        if skipped.is_file():
            for ver, why in json.loads(skipped.read_text(encoding="utf-8")).items():
                status = "skipped_catbench_false" if "catbench" in why else "skipped_env_missing"
                self.state["models"][ver] = {"status": status, "note": why, "log": None}
        jobs = sorted((self.out / "jobs").glob("run_catbench_*.sh"))
        names = [j.name[len("run_catbench_"):-3] for j in jobs]
        for name in names:
            self.state["models"].setdefault(name, {"status": "not_attempted", "note": "", "log": None})
        self.save()
        return names

    def regenerate_small(self, name: str, tag: str, args) -> int:
        meta = json.loads((self.out / "jobs" / f"catbench_{name}.meta.json").read_text(encoding="utf-8"))
        version = name[:-3] if meta.get("d3") and name.endswith("_D3") else name
        family = registry_family(version, self.home)
        cmd = [self.python, str(self.home / "scripts" / "catbench_jobgen.py"), "--tag", tag,
               "--workdir", str(self.out), "--model", family or version, "--version", version,
               "--calc-num", "1", "--catbench-version", args.catbench_version, "--regenerate"]
        if meta.get("d3"):
            cmd.append("--d3")
        rc, _log = self.run(cmd, f"regenerate_{name}.log")
        return rc

    def run_models(self, names: list[str], tag: str, args) -> None:
        for name in names:
            row = self.state["models"][name]
            row["status"] = "running"
            self.save()
            job = self.out / "jobs" / f"run_catbench_{name}.sh"
            start = time.monotonic()
            rc, log = self.run(self.runner + [str(job)], f"run_{name}.log")
            row.update(log=str(log), returncode=rc, seconds=round(time.monotonic() - start, 1))
            if rc != 0 and OOM_RE.search(log.read_text(encoding="utf-8", errors="replace")):
                row["oom_first_try"] = str(log)
                if self.regenerate_small(name, tag, args) == 0:
                    rc, log = self.run(self.runner + [str(job)], f"run_{name}.retry_calc_num_1.log")
                    row.update(log=str(log), returncode=rc, retried_with="calc_num 1")
            if rc == 0:
                row["status"] = "oom_retried_ok" if row.get("retried_with") else "ok"
                row["note"] = "retried with calc_num 1 after CUDA out of memory" if row.get("retried_with") else ""
            else:
                row["status"] = "failed"
                row["note"] = _tail(log)
            self.save()

    def report(self, args) -> None:
        done = [n for n, r in self.state["models"].items() if r["status"] in ("ok", "oom_retried_ok")]
        if not done:
            self.state["steps"]["report"] = {"returncode": None, "note": "no model finished"}
            return
        cmd = [self.python, str(self.home / "scripts" / "catbench_report.py"), "--result", str(self.out / "result"),
               "--out", str(self.out / "report"), "--expect-models", ",".join(done),
               "--catbench-version", args.catbench_version]
        rc, log = self.run(cmd, "report.log")
        self.state["steps"]["report"] = {"returncode": rc, "log": str(log),
                                         "mae_table": str(self.out / "report" / "mae_table.md") if rc == 0 else None}
        if rc == 0 and getattr(args, "rank", False):
            # ranks on catbench's own MAE (checked against mae_table.csv) and says whether there is a clear winner
            cmd = [self.python, str(self.home / "scripts" / "catbench_rank.py"), "--result", str(self.out / "result"),
                   "--mae-table", str(self.out / "report" / "mae_table.csv"), "--models", ",".join(done),
                   "--out", str(self.out / "report")]
            rc, log = self.run(cmd, "rank.log")
            rec = None
            if rc == 0:
                # the verdict line from rank.json (the log also carries stderr)
                try:
                    rj = json.loads((self.out / "report" / "rank.json").read_text(encoding="utf-8"))
                    rec = rj["datasets"][0]["line"]
                except (OSError, ValueError, KeyError, IndexError):
                    rec = None
            self.state["steps"]["rank"] = {"returncode": rc, "log": str(log),
                                           "rank_md": str(self.out / "report" / "rank.md") if rc == 0 else None,
                                           "recommendation": rec}


def registry_family(version: str, home: Path) -> str | None:
    try:
        registry = json.loads((home / "models.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    for family, spec in registry.items():
        if not family.startswith("_") and version in (spec.get("versions") or {}):
            return family
    return None


def _tail(log: Path) -> str:
    try:
        lines = [ln.strip() for ln in log.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    except OSError:
        return ""
    return lines[-1][:300] if lines else ""


def _alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


SETTINGS = ("dataset", "models_arg", "d3", "catbench_version", "calc_num", "all_versions")


def final_line(state: dict, out: Path) -> str:
    return json.dumps({"finished": state.get("finished", False), "error": state.get("error"),
                       "counts": state.get("counts", {}),
                       "mae_table": (state.get("steps", {}).get("report") or {}).get("mae_table"),
                       **({"recommendation": state["steps"]["rank"].get("recommendation"),
                           "rank_md": state["steps"]["rank"].get("rank_md")}
                          if (state.get("steps") or {}).get("rank") else {}),
                       "status": str(out / ".campaign" / "status.json")})


def _state_key(path: Path) -> tuple:
    try:
        s = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return (None,)
    return tuple(sorted((k, v.get("status")) for k, v in s.get("models", {}).items())), bool(s.get("finished"))


def wait_for_change(status: Path, timeout: float, poll: float = 5.0) -> str:
    start = _state_key(status)
    if start[-1] is True:
        return "finished"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        time.sleep(min(poll, max(0.0, deadline - time.monotonic())))
        now = _state_key(status)
        if now[-1] is True:
            return "finished"
        if now != start:
            return "changed"
    return "timeout"


def print_report(out: Path) -> int:
    path = out / ".campaign" / "status.json"
    if not path.exists():
        print(json.dumps({"finished": False, "started": False, "status": str(path)}))
        return 0
    state = json.loads(path.read_text(encoding="utf-8"))
    if not state.get("finished") and not _alive(state.get("driver_pid")):
        state.update(finished=True, error="the campaign driver is no longer running; see .campaign/*.log")
    print(f"catbench_campaign -- {out}")
    for name, row in state.get("models", {}).items():
        print(f"  {name:<28} {row['status']}" + (f"  {row['note']}" if row.get("note") else ""))
    print(final_line(state, out))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", nargs="?", default="run", choices=("run", "report"))
    ap.add_argument("--out", required=True, help="campaign directory (raw_data/, jobs/, result/, report/)")
    ap.add_argument("--dataset", help="CatBench tag, or a <tag>_adsorption.json file")
    ap.add_argument("--models", default=None,
                    help="comma-separated families, or exact versions (e.g. MACE-MH-1-OC20,SevenNet-Omni), or all")
    ap.add_argument("--models-file", default=None,
                    help="one family or version per line, or a json roster (a list, or a dict whose "
                         "'variants' keys are versions)")
    ap.add_argument("--all-versions", action="store_true", help="every variant of each family, not only the default")
    ap.add_argument("--d3", action="store_true")
    ap.add_argument("--catbench-version", default=None, help="default: the hub's CATBENCH_PIN")
    ap.add_argument("--calc-num", type=int, default=3)
    ap.add_argument("--rank", action="store_true",
                    help="after the report: rank the models and print one recommendation line (report/rank.md)")
    ap.add_argument("--wait", nargs="?", type=float, const=540.0, default=None, metavar="SECONDS",
                    help="report only: block until a model finishes or the campaign ends (default 540 s)")
    ap.add_argument("--runner", default=None, help="TEST ONLY: replacement for `bash` running a job")
    args = ap.parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    if args.mode == "report":
        if args.wait is not None:
            deadline = time.monotonic() + args.wait
            status = out / ".campaign" / "status.json"
            while not status.exists() and time.monotonic() < deadline:
                time.sleep(5)
            if status.exists():
                wait_for_change(status, max(0.0, deadline - time.monotonic()))
        return print_report(out)

    models = args.models
    if args.models_file and args.models_file.endswith(".json"):
        roster = json.loads(Path(args.models_file).read_text(encoding="utf-8"))
        roster = roster.get("variants", roster) if isinstance(roster, dict) else roster
        models = ",".join(roster)   # dict keys or list items: version names
    elif args.models_file:
        models = ",".join(ln.split("#")[0].strip() for ln in Path(args.models_file).read_text().splitlines()
                          if ln.split("#")[0].strip())
    if not args.dataset or not models:
        print("need --dataset and --models (or --models-file)", file=sys.stderr)
        return 2
    args.catbench_version = args.catbench_version or catbench_pin()
    if not args.catbench_version:
        print("no --catbench-version and no CATBENCH_PIN in install.sh", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    try:
        lock = lockmod.acquire(out / ".campaign")
    except lockmod.Busy:
        print(json.dumps({"started": False, "error": f"another campaign is running in {out}"}))
        return 2
    settings = {"dataset": args.dataset, "models_arg": models, "d3": args.d3, "catbench_version":
                args.catbench_version, "calc_num": args.calc_num, "all_versions": args.all_versions}
    old = out / ".campaign" / "status.json"
    if old.exists():
        prev = json.loads(old.read_text(encoding="utf-8"))
        if any(prev.get(k) != v for k, v in settings.items()):
            print(json.dumps({"started": False, "error": f"{out} holds a campaign with other settings; use a new --out",
                              "previous": {k: prev.get(k) for k in SETTINGS}}))
            return 2
    elif (out / "jobs").is_dir() and any((out / "jobs").glob("run_catbench_*.sh")):
        print(json.dumps({"started": False, "error": f"{out}/jobs holds jobs from another run; use a new --out"}))
        return 2
    camp = Campaign(out, runner=args.runner.split() if args.runner else None)
    camp.state.update(settings)
    try:
        tag = stage_dataset(args.dataset, out)
        camp.state["tag"] = tag
        print(f"catbench_campaign: {out}; poll with: python3 scripts/catbench_campaign.py report --out {out} --wait",
              flush=True)
        names = camp.quickstart(tag, models, args)
        camp.run_models(names, tag, args)
        camp.report(args)
    except Exception as exc:  # noqa: BLE001 - published as a terminal state, never a silent stop
        camp.state["error"] = f"{type(exc).__name__}: {exc}"
    camp.state["finished"] = True
    camp.save()
    lock.close()
    print(final_line(camp.state, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
