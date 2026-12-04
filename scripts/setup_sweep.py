#!/usr/bin/env python3
"""setup_sweep.py -- deterministic batch driver for `setup all` sweeps.

Complete-then-batch-recover: the driver NEVER stops
on a failed target. Every phase of every target is appended to a JSONL ledger,
and the final report is generated STRICTLY from that ledger -- never from
anyone's memory of what happened. Agent recovery reasoning runs only after
the sweep completes, over the ledger's `failed` entries.

This is the one command for installing and/or verifying models, one or many.
Targets are grouped by env (sequential -- parallel conda solves corrupt the
error signal); per env, in the order the env first appears:
  0. disk floor: below DISK_FLOOR_GB (30 GB) free, this env's targets and all
     later ones are recorded `skipped_disk` and the sweep ends.
  1. gated bookkeeping: a gated model with NO HF token available is recorded
     `skipped_gated` (the approval gate upstream should already have excluded
     it; double bookkeeping is intentional honesty). With a token it proceeds.
  2. `./install.sh <env>` once -> one ledger line per target (phase "install");
     full stdout / stderr in <run dir>/install_<env>{.log,.stderr.log}.
  3. `setup_verify.py <target> --json [--structure FILE]` per target -> ledger
     line (phase "verify", verdict embedded), logs in <run dir>/verify_<target>*.
     setup_verify owns ALL verify judgment; this driver records returncodes and
     verdicts, it never re-judges.

HPC login node (no GPU here, SLURM present): the GPU architecture comes from
`sinfo` (scripts/cluster_arch.py); several or unknown GPU types stop the sweep
before anything is installed, with one JSON question (exit 3) answered by
--gpu-arch smNN or --partition P. Envs are installed but not verified here:
targets end `awaiting_gpu_job` and <run dir>/gpu_verify_job.sh (deferred compile
commands + this sweep with --verify-only) is written; summary `next` gives the
sbatch and `report --wait --ledger` commands.

<run dir> is the ledger path without `.jsonl` (.sweep/setup_sweep_NNNN/).
provenance.json there records the hub commit, the CATBENCH_PIN, each env's
recipe files with sha256 and its `install.sh --dry-run` plan. Its
summary.json is rewritten after every step: per target status (verified /
degraded / failed / skipped_gated / skipped_disk / not_attempted), a short
note and the log path, plus `running`, `pending` and `counts`. The last stdout
line of a sweep and of `report` is one JSON object with the counts.

The sweep itself always exits 0 (completion is the contract; per-target facts
live in the ledger -- same convention as setup_survey/setup_guardrail).

Usage:
  python3 scripts/setup_sweep.py start --targets MACE,SevenNet,ORB [--structure Cu4.vasp]   # the agent's form
  python3 scripts/setup_sweep.py --targets MACE SevenNet ORB      # the same sweep in the foreground
  python3 scripts/setup_sweep.py --targets-file roster.json [--structure FILE]
  python3 scripts/setup_sweep.py --targets all [--exclude UMA,eSEN]
  python3 scripts/setup_sweep.py report --wait [SECONDS] [--ledger PATH]   # blocks until the sweep ends or SECONDS pass

Maintainer validation only (not for installing models):
  python3 scripts/setup_sweep.py --fresh-root --targets mace --ft-dataset ft_demo.traj \\
      [--preflight PREFLIGHT.json] [--campaign-id ID]

Test-only: --install-cmd / --verify-cmd replace the real commands (explicit
injection, no monkeypatching); the target/env is appended as the last arg.

--fresh-root: one DISPOSABLE runtime root per env,
serialized. Per target env the cycle is, in this exact order, each step a
ledger row carrying the snapshot's `manifest_sha256`:

  start gate: MEASURED free space (GiB) >= preflight conservative peak + start
  reserve, and >= the mid-cycle floor (a planned/projected figure is never
  used) -> snapshot --check (fail-closed, before EVERY materialization) ->
  snapshot -> materialize (W/.omm_fresh/<env>_<runid>) -> seed-cache (copy
  only) -> routes verify (every cache/tmp/pkgs route inside the root, conda
  pkgs_dirs asserted) -> isolation pre-check (the runtime copy's OWN
  registry.resolve()) -> install.sh <env> (inside the root, its own process
  group, free space re-measured while it runs) -> isolation post-check ->
  setup_verify per variant --no-local-record (kind=inference rows) ->
  ft_sweep.py (kind=finetune rows) -> source-hash verify (drift =>
  failed(source_mutated)) -> targeted hashes of the real hub's local state +
  the user env's conda-meta/history before/after (change =>
  failed(attribution), campaign PAUSES) -> budget row (du peak, wall time vs
  the preflight band, GiB) -> PRESERVE: verified copies of every log/ledger/config
  and every final artifact (fine-tune checkpoints, ...) into the campaign dir
  -> guarded owned cleanup (needs the preserved record; refusals are
  recorded, never forced) -> post-cleanup row (owned path absent? + df).

Start-gate addends (GiB, each with provenance in the budget row): the cold
isolated-HOME caches this family re-downloads (MEASURED on the host at the
known `~/.cache/<name>` paths, symlinks never followed; a symlinked or
unreadable path makes the measurement PARTIAL, which is a lower bound and
never a budget -- the cycle is resource-blocked unless --cold-cache-gib
supplies an explicit conservative estimate) and the first-run fine-tune
downloads (FIRST_RUN_FT_DOWNLOADS: measured at deterministic host cache
paths, times the copies the first run persists, or `unknown` -- a family
whose fetch audit is incomplete is unknown, never zero; an unknown item
resource-blocks the fine-tune phase unless --ft-download-gib supplies an
explicit conservative bound. --ft-download-gib works for every family and
is ADDITIVE: it is added to the measured known part, never replaces it,
and is the bound for the unknown items; --peak-gib never covers
downloads). The peak itself comes from the preflight JSON or, for an env it
does not estimate, ONLY from --peak-gib (an explicit conservative figure):
without one the cycle is resource-blocked, because the floor monitor stops
a filling disk but is not proof that the install/FT peak fits.
The fine-tune rows' checkpoint, rerun script and ft_run.json provenance
record are REQUIRED preserved artifacts.

After install, the OWNED env's dependency inventory (conda list --explicit,
pip freeze, pip list --format=json, the registry's resolve() answers under
the owned interpreter) is written to <root>/.sweep/inventory/ with every
output line scrubbed of credential shapes BEFORE it is persisted (phase
logs included); the files are REQUIRED preserved artifacts. Inventories
record what was installed; they do not close the dependency-replay gap.

Between phases and while any child runs, the measured free space is
re-checked against --min-free-gib: below it the child's process group is
stopped in order (SIGTERM, grace, SIGKILL), the remaining variants are
recorded resource-blocked, and the preserve -> cleanup tail still runs.
SIGTERM/SIGINT to the driver do the same, then retain the root and stop.

The campaign ledger lives OUTSIDE every runtime root
(<hub>/.sweep/campaign_<id>/ledger.jsonl), so evidence survives cleanup by
construction, and cleanup itself refuses until that ledger carries the root's
manifest_sha256 AND the preserved copies re-verify by hash. Real hub and
user envs are never written: the only writable prefixes are the runtime root
and the campaign dir.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cluster_arch  # noqa: E402
import fresh_root  # noqa: E402
from _setup_common import load_local_env_map, refuse_plugin_copy, resolve_home, utc_now  # noqa: E402
from setup_survey import token_source  # noqa: E402
from setup_verify import family_versions, find_env  # noqa: E402

STDERR_TAIL_CHARS = 2000


def next_ledger_path(home: Path) -> Path:
    sweep_dir = home / ".sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(sweep_dir.glob("setup_sweep_*.jsonl"))
    if existing:
        last = existing[-1].stem.rsplit("_", 1)[-1]
        run_id = int(last) + 1 if last.isdigit() else len(existing) + 1
    else:
        run_id = 1
    return sweep_dir / f"setup_sweep_{run_id:04d}.jsonl"


def latest_ledger_path(home: Path) -> Path | None:
    existing = sorted((home / ".sweep").glob("setup_sweep_*.jsonl"))
    return existing[-1] if existing else None


def append(ledger: Path, record: dict) -> None:
    with ledger.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def is_gated(model: str, home: Path) -> bool:
    registry = json.loads((home / "models.json").read_text())
    want = model.lower()
    for family, spec in registry.items():
        if family.startswith("_"):
            continue
        versions = spec.get("versions") or {}
        if family.lower() == want:
            return any(bool(v.get("gated")) for v in versions.values())
        for version, v in versions.items():
            if version.lower() == want:
                return bool(v.get("gated"))
    return False


def run_phase(command: list[str], cwd: Path, env: dict | None = None) -> tuple[int, str, str]:
    proc = subprocess.run(
        command,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        env=env,
    )
    return proc.returncode, proc.stdout, proc.stderr[-STDERR_TAIL_CHARS:]


def last_json_line(stdout: str) -> dict | None:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


def run_logged(command: list[str], cwd: Path, out_path: Path, err_path: Path) -> tuple[int, str, str]:
    """Run one phase with its full stdout and stderr written to files (a build
    log can be long, so it is never held in memory). Returns (returncode,
    stdout text, stderr tail)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out_fh, err_path.open("w", encoding="utf-8") as err_fh:
        proc = subprocess.run(command, cwd=str(cwd), stdout=out_fh, stderr=err_fh, text=True, errors="replace")
    stdout = out_path.read_text(encoding="utf-8", errors="replace")
    stderr = err_path.read_text(encoding="utf-8", errors="replace")
    return proc.returncode, stdout, stderr[-STDERR_TAIL_CHARS:]


def run_dir_for(ledger: Path) -> Path:
    """Directory beside the ledger that holds this sweep's logs and summary."""
    return ledger.with_suffix("")


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def read_targets_file(path: Path) -> list[str]:
    """Targets from a file: roster JSON ({"variants": [...]}, {"targets": [...]}
    or a plain list; an item is a name or an object with a "version" / "name"
    key), otherwise one name per line (blank lines and # comments ignored)."""
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return [ln.split("#", 1)[0].strip() for ln in text.splitlines() if ln.split("#", 1)[0].strip()]
    if isinstance(data, dict):
        data = data.get("variants", data.get("targets"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list, or an object with a \"variants\" list")
    out = []
    for item in data:
        if isinstance(item, dict):
            item = item.get("version") or item.get("name")
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{path}: every target must be a model name, got {item!r}")
        out.append(item.strip())
    return out


def expand_targets(names: list[str], exclude: list[str], home: Path) -> list[str]:
    """`all` -> every family in models.json (each verifies its default variant);
    then drop every name in `exclude` (a family name drops its variants too)."""
    registry = json.loads((home / "models.json").read_text(encoding="utf-8"))
    families = [k for k in registry if not k.startswith("_")]
    out: list[str] = []
    for name in names:
        out.extend(families if name.lower() == "all" else [name])
    if not exclude:
        return out
    drop = {e.lower() for e in exclude}
    for family in families:
        if family.lower() in drop:
            drop.update(v.lower() for v in (registry[family].get("versions") or {}))
    return [n for n in out if n.lower() not in drop]


def unique(names: list[str]) -> list[str]:
    seen, out = set(), []
    for name in names:
        if name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out


NAMES_NOTE = ("target names are model (weight) versions from models.json, not package versions: "
              "the env's package versions come from its recipe, e.g. CHGNet-v0.3.0 is a weight "
              "version installed with the chgnet package the recipe pins")


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record_provenance(home: Path, run_dir: Path, envs: list[str], dry_run_cmd: list[str] | None,
                      gpu_arch: dict | None = None) -> Path:
    """What a job record needs, written by the sweep so the agent writes none of
    it: hub commit (+ dirty paths), the CATBENCH_PIN in force, each env's recipe
    files with sha256, and (real runs) each env's `install.sh --dry-run` plan."""
    def git(*args: str) -> str | None:
        try:
            r = subprocess.run(["git", "-C", str(home), *args], capture_output=True, text=True, timeout=30)
            return r.stdout.strip() if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None
    pin = None
    try:
        m = re.search(r'CATBENCH_PIN="\$\{OMM_CATBENCH_VERSION:-([^}]+)\}"', (home / "install.sh").read_text())
        pin = m.group(1) if m else None
    except OSError:
        pass
    record: dict = {"hub_commit": git("rev-parse", "HEAD"),
                    "dirty": (git("status", "--porcelain") or "").splitlines(),
                    "catbench_pin": os.environ.get("OMM_CATBENCH_VERSION") or pin,
                    "use_lock": os.environ.get("OMM_USE_LOCK") == "1", "gpu_arch": gpu_arch, "envs": {}}
    for env in envs:
        files = {}
        for name in (f"{env}.yml", f"{env}.build.sh"):
            f = home / "envs" / name
            if f.is_file():
                files[f"envs/{name}"] = _sha256(f)
        entry: dict = {"recipe_files": files}
        if dry_run_cmd is not None:
            log = run_dir / f"dryrun_{_safe(env)}.log"
            try:
                rc, _out, _tail = run_logged(dry_run_cmd + ["--dry-run", env], home, log,
                                             run_dir / f"dryrun_{_safe(env)}.stderr.log")
                entry["dry_run"] = {"returncode": rc, "log": str(log)}
            except OSError as exc:
                entry["dry_run"] = {"error": str(exc)}
        record["envs"][env] = entry
    path = run_dir / "provenance.json"
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return path


JOB_EXPORTS = ("OH_MY_MLIP_HOME", "OMM_INSTALL_ARCH", "OMM_SHARED_CACHE_ROOT", "CONDA_PKGS_DIRS",
               "PIP_CACHE_DIR", "XDG_CACHE_HOME", "TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR", "TMPDIR",
               "HF_HOME", "HF_TOKEN_PATH", "OMM_OFFLINE_ALLOW", "OMM_HF_TOKEN_FILE")
_DEFERRED_RE = re.compile(r"first step of the GPU job:\s*$")


def deferred_gpu_commands(install_log: Path) -> list[str]:
    """Commands install.sh printed for a GPU node (NequIP / Allegro compile,
    MACE-SOYO export): the line after "... first step of the GPU job:"."""
    try:
        lines = install_log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    out = []
    for i, line in enumerate(lines[:-1]):
        if _DEFERRED_RE.search(line) and lines[i + 1].strip() and lines[i + 1].strip() not in out:
            out.append(lines[i + 1].strip())
    return out


def write_gpu_job(run_dir: Path, home: Path, targets: list[str], structure: Path | None,
                  gpu: dict, account: str | None, pre_cmds: list[str], env: dict | None = None) -> Path:
    """The SLURM script that finishes a login-node sweep on a GPU node: the
    deferred compile/export commands, then the sweep in --verify-only mode with
    its own ledger, so `report --wait --ledger <it>` follows it."""
    import shlex
    env = os.environ if env is None else env
    gres_type = gpu.get("gres_type")
    sbatch = [f"--job-name=omm_verify", f"--output={run_dir}/gpu_job_%j.out",
              f"--gres=gpu:{gres_type}:1" if gres_type else "--gres=gpu:1",
              f"--time={min(8 * 60, 30 + 15 * len(targets))}"]
    if gpu.get("partition"):
        sbatch.append(f"--partition={gpu['partition']}")
    if account:
        sbatch.append(f"--account={account}")
    lines = ["#!/bin/bash", *(f"#SBATCH {o}" for o in sbatch),
             "# written by scripts/setup_sweep.py on the login node; submit it unchanged", "set -u"]
    for name in JOB_EXPORTS:
        value = str(home) if name == "OH_MY_MLIP_HOME" else env.get(name)
        if value:
            lines.append(f"export {name}={shlex.quote(value)}")
    lines.append('source "$OH_MY_MLIP_HOME/env.sh"')
    lines += pre_cmds
    verify = ["python3", '"$OH_MY_MLIP_HOME/scripts/setup_sweep.py"', "--verify-only",
              "--targets", shlex.quote(",".join(targets)), "--ledger", shlex.quote(str(run_dir / "gpu_verify.jsonl"))]
    if structure:
        verify += ["--structure", shlex.quote(str(structure))]
    lines.append(" ".join(verify))
    path = run_dir / "gpu_verify_job.sh"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def sweep(targets: list[str], home: Path, ledger: Path,
          install_cmd: list[str] | None, verify_cmd: list[str] | None,
          min_free_gb: float | None = None, structure: Path | None = None,
          gpu: dict | None = None, account: str | None = None, verify_only: bool = False) -> None:
    """Install and verify `targets`, grouped by env: install.sh runs once per
    env (in the order the env first appears), then setup_verify runs for each
    target of that env. Full logs go under run_dir_for(ledger); summary.json
    there is rewritten after every step.

    gpu["gpu_job"] (a login node: no GPU here, SLURM present): targets are
    installed but not verified here; a SLURM script that verifies them on a GPU
    node is written instead. verify_only (inside that job): no install."""
    if min_free_gb is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from oh_my_mlip.hub import DISK_FLOOR_GB
        min_free_gb = DISK_FLOOR_GB
    run_dir = run_dir_for(ledger)
    run_dir.mkdir(parents=True, exist_ok=True)
    append(ledger, {"seq": 0, "phase": "plan", "targets": targets, "at": utc_now(),
                    "structure": str(structure) if structure else None, "run_dir": str(run_dir),
                    "home": str(home)})
    token_missing = token_source() == "none"
    seq = 0

    def row(target: str, env: str | None, phase: str, returncode, stderr_tail: str = "",
            verdict=None, **extra) -> None:
        nonlocal seq
        seq += 1
        append(ledger, {"seq": seq, "at": utc_now(), "target": target, "env": env, "phase": phase,
                        "returncode": returncode, "stderr_tail": stderr_tail, "verdict": verdict, **extra})

    groups: dict[str, list[str]] = {}
    for target in targets:
        env_name = find_env(target, home)
        if env_name is None:
            row(target, None, "resolve", 1, f"unknown model: {target}")
        else:
            groups.setdefault(env_name, []).append(target)
    record_provenance(home, run_dir, list(groups),
                      None if (install_cmd or verify_only) else [str(home / "install.sh")], gpu)
    gpu_job = bool(gpu and gpu.get("gpu_job")) and not verify_only
    waiting: list[str] = []
    pre_cmds: list[str] = []
    write_summary(ledger)

    envs = list(groups)
    for idx, env_name in enumerate(envs):
        # Disk floor precheck: below min_free_gb every further install is a
        # guaranteed noisy failure, so record this env's and all remaining
        # targets as skipped_disk (honest ledger, no silent truncation) and stop.
        free_gb = shutil.disk_usage(home).free / 1024**3
        if free_gb < min_free_gb:
            for remaining in envs[idx:]:
                for target in groups[remaining]:
                    row(target, remaining, "skipped_disk", None,
                        f"free disk {free_gb:.1f} GB < {min_free_gb:.1f} GB floor")
            break
        runnable = []
        for target in groups[env_name]:
            if is_gated(target, home) and token_missing:
                row(target, env_name, "skipped_gated", None)
            else:
                runnable.append(target)
        if not runnable:
            write_summary(ledger)
            continue

        if not verify_only:
            install = (install_cmd or [str(home / "install.sh")]) + [env_name]
            log = run_dir / f"install_{_safe(env_name)}.log"
            err = run_dir / f"install_{_safe(env_name)}.stderr.log"
            write_summary(ledger, running=runnable, step={"phase": "install", "env": env_name, "log": str(log)})
            rc, _out, tail = run_logged(install, home, log, err)
            for target in runnable:
                row(target, env_name, "install", rc, tail, log=str(log), stderr_log=str(err))
            if rc != 0:
                write_summary(ledger)
                continue  # NEVER stops the sweep; these targets are simply failed
            if gpu_job:
                pre_cmds += [c for c in deferred_gpu_commands(log) if c not in pre_cmds]
                for target in runnable:
                    row(target, env_name, "awaiting_gpu_job", 0, "", log=str(log))
                waiting += runnable
                write_summary(ledger)
                continue

        for target in runnable:
            verify = (verify_cmd or [sys.executable, str(home / "scripts" / "setup_verify.py")]) \
                + [target, "--json"] + (["--structure", str(structure)] if structure else [])
            log = run_dir / f"verify_{_safe(target)}.log"
            err = run_dir / f"verify_{_safe(target)}.stderr.log"
            write_summary(ledger, running=[target], step={"phase": "verify", "env": env_name, "log": str(log)})
            rc, out, tail = run_logged(verify, home, log, err)
            row(target, env_name, "verify", rc, tail, last_json_line(out), log=str(log), stderr_log=str(err))
        write_summary(ledger)
    if waiting:
        job = write_gpu_job(run_dir, home, waiting, structure, gpu or {}, account, pre_cmds)
        append(ledger, {"seq": 10**6, "phase": "gpu_job", "script": str(job),
                        "targets": waiting, "verify_ledger": str(run_dir / "gpu_verify.jsonl"),
                        "next": [f"sbatch {job}",
                                 f"python3 {home / 'scripts' / 'setup_sweep.py'} report --wait "
                                 f"--ledger {run_dir / 'gpu_verify.jsonl'}"]})
    write_summary(ledger, done=True)


# ---------------------------------------------------------------------------
# --fresh-root: disposable-root cycle 
# ---------------------------------------------------------------------------

LOCK_NAME = "campaign.lock"
FOREIGN_PROCESS_MARKERS = ("install.sh", "ft_run.py")
GIB = fresh_root.GIB


class CycleAbort(Exception):
    """Raised inside a cycle to stop compute with a ledger state; the cycle's
    preserve -> cleanup tail still runs."""

    def __init__(self, state: str, detail: str = ""):
        super().__init__(state)
        self.state, self.detail = state, detail


class FreshHooks:
    """Every external dependency of a cycle, explicitly injectable (the test
    suite runs whole cycles GPU-free against a throwaway git repo). A plain
    class, not a dataclass: the tests load this module through
    importlib.spec_from_file_location without registering it in sys.modules,
    which the dataclass decorator cannot tolerate under postponed annotations.

    Disk numbers are GiB (2^30) throughout, matching the preflight JSON's
    schema-2 `*_gib` fields. `min_free_gib` is the MEASURED mid-cycle floor
    (checked before every phase and while every child runs); `start_reserve_gib`
    is the margin above an env's conservative peak estimate that the measured
    free space must clear before the cycle starts."""

    def __init__(self, *, install_cmd: list[str] | None = None, verify_cmd: list[str] | None = None,
                 ft_cmd: list[str] | None = None, ft_extra_args: list[str] | None = None,
                 conda_cmd: list[str] | None = None, proc_root: Path = Path("/proc"),
                 seed_items: dict | None = None, preflight: dict | None = None,
                 ft_dataset: Path | None = None, ft_audit: Path | None = None, cleanup: bool = True,
                 min_free_gib: float = 10.0, start_reserve_gib: float = 15.0,
                 df_poll_seconds: float = 15.0, du_sample_seconds: float = 30.0,
                 grace_seconds: float = 20.0, probe_python: str | None = None,
                 disk_free=None, host_home: Path | None = None,
                 cold_cache_gib: float | None = None, ft_download_gib: float | None = None,
                 peak_gib: float | None = None, inventory_cmd: list[str] | None = None):
        self.install_cmd = install_cmd
        self.verify_cmd = verify_cmd
        self.ft_cmd = ft_cmd
        self.ft_extra_args = list(ft_extra_args or [])
        self.conda_cmd = conda_cmd
        self.proc_root = proc_root
        self.seed_items = dict(seed_items or {})
        self.preflight = preflight
        self.ft_dataset = ft_dataset
        self.ft_audit = ft_audit
        self.cleanup = cleanup
        self.min_free_gib = min_free_gib
        self.start_reserve_gib = start_reserve_gib
        self.df_poll_seconds = df_poll_seconds
        self.du_sample_seconds = du_sample_seconds
        self.grace_seconds = grace_seconds
        self.probe_python = probe_python
        # TEST ONLY: replacement for the conda/pip inventory tools (<kind> <prefix> <python>)
        self.inventory_cmd = inventory_cmd
        # measured free bytes for a path (TEST ONLY override: simulate a filling disk)
        self.disk_free = disk_free or fresh_root.disk_free_bytes
        # the user's real HOME: only MEASURED there (cold-cache accounting),
        # never written; the children run with HOME inside the root
        self.host_home = Path(host_home) if host_home else Path.home()
        # operator-supplied CONSERVATIVE estimates (GiB) that stand in ONLY
        # when the corresponding measurement cannot be complete: a partial
        # cold-cache measurement, or a first-run FT download of unknown size.
        # Without them such a cycle / FT phase is resource-blocked. They are
        # recorded with provenance "operator_estimate" and never replace a
        # complete measurement.
        self.cold_cache_gib = None if cold_cache_gib is None else float(cold_cache_gib)
        self.ft_download_gib = None if ft_download_gib is None else float(ft_download_gib)
        # operator's CONSERVATIVE install/FT peak (GiB) for an env the
        # preflight gives no estimate for; without it such a cycle is
        # resource-blocked -- the measured floor alone is not a budget
        self.peak_gib = None if peak_gib is None else float(peak_gib)
        self.cancel = threading.Event()  # set by SIGTERM/SIGINT -> orderly stop


class CampaignLedger:
    """Append-only JSONL outside every runtime root; `seq` resumes from the
    last row so a paused campaign continues in the same file. Every append is
    flushed + fsynced: a row that was written survives a kill."""

    def __init__(self, path: Path, campaign_id: str):
        self.path = path
        self.campaign_id = campaign_id
        self.seq = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        self.seq = max(self.seq, int(json.loads(line).get("seq", 0)))
                    except (ValueError, json.JSONDecodeError):
                        continue

    def append(self, **row) -> dict:
        self.seq += 1
        record = {"seq": self.seq, "at": utc_now(), "campaign_id": self.campaign_id}
        record.update(row)
        for key in ("env", "family", "variant", "kind", "phase", "state", "returncode",
                    "stderr_tail", "verdict", "evidence", "manifest_sha256", "runtime_root"):
            record.setdefault(key, None)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return record


def env_family(env: str, home: Path) -> str | None:
    registry = json.loads((home / "models.json").read_text(encoding="utf-8"))
    for family, spec in registry.items():
        if not family.startswith("_") and spec.get("env") == env:
            return family
    return None


def resolve_target_env(target: str, home: Path) -> str | None:
    """Accept an env name (mace) or a model/version name (MACE, MACE-MPA-0)."""
    if env_family(target, home):
        return target
    return find_env(target, home)


def scan_foreign_processes(markers=FOREIGN_PROCESS_MARKERS, proc_root: Path = Path("/proc")) -> list[dict]:
    """Other install/finetune processes on the host (concurrency guard).
    Fails closed: an unreadable proc root cannot vouch that nobody else is
    installing (failed(concurrency:proc_unreadable)); a pid whose cmdline
    could not be read is re-checked -- gone means it exited during the scan
    (ignored), still present means we cannot say what it is
    (failed(concurrency:proc_uninspectable))."""
    found = []
    uninspectable = []
    me = os.getpid()
    try:
        entries = list(proc_root.iterdir())
    except OSError as exc:
        raise fresh_root.FreshRootError("failed(concurrency:proc_unreadable)",
                                        {"proc_root": str(proc_root), "error": str(exc)})
    for entry in entries:
        if not entry.name.isdigit() or int(entry.name) == me:
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            try:
                os.stat(entry)
            except OSError:
                continue  # vanished: exited between listing and reading
            uninspectable.append(int(entry.name))
            continue
        if any(m in cmdline for m in markers):
            found.append({"pid": int(entry.name), "cmdline": cmdline.strip()[:200]})
    if uninspectable:
        raise fresh_root.FreshRootError("failed(concurrency:proc_uninspectable)",
                                        {"pids": sorted(uninspectable), "proc_root": str(proc_root)})
    return found


def acquire_lock(sweep_dir: Path, campaign_id: str, proc_root: Path = Path("/proc")) -> Path:
    """Atomic (O_EXCL) campaign lock. A lock whose holder pid is dead is
    stale and replaced; a live holder refuses with failed(campaign_lock)."""
    sweep_dir.mkdir(parents=True, exist_ok=True)
    lock = sweep_dir / LOCK_NAME
    payload = json.dumps({"pid": os.getpid(), "campaign_id": campaign_id, "at": utc_now()}) + "\n"
    for _attempt in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                holder = json.loads(lock.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                holder = {}
            pid = holder.get("pid")
            if pid and pid != os.getpid() and (proc_root / str(pid)).exists():
                raise fresh_root.FreshRootError("failed(campaign_lock)", holder)
            try:
                lock.unlink()  # stale: holder gone
            except OSError:
                pass
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        return lock
    raise fresh_root.FreshRootError("failed(campaign_lock)", "could not replace a stale lock")


def mandatory_hash_targets(hub: Path, env: str) -> dict[str, str]:
    """Mandatory evidence: the real hub's local state files and the
    user env's conda-meta/history for the env under test, hashed (or
    'absent') -- compared before/after every cycle."""
    paths = [hub / "env_map.local.json", hub / "models.local.json", hub / "envs" / "_expected.json"]
    adopted = load_local_env_map(hub).get(env)
    if adopted:
        paths.append(Path(adopted) / "conda-meta" / "history")
    return {str(p): fresh_root.hash_or_absent(p) for p in paths}


def preflight_row(preflight: dict | None, env: str) -> dict | None:
    if not preflight:
        return None
    for row in preflight.get("envs") or []:
        if row.get("env") == env:
            return row
    return None


def peak_estimate_gib(estimate: dict | None) -> float | None:
    """The preflight conservative peak in GiB: schema-2 `conservative_disk_peak_gib`,
    else a decimal-GB field converted once, else None (= UNKNOWN; an unknown
    estimate never becomes a bound, it only means the start gate cannot be
    computed and the measured floor alone applies)."""
    if not estimate:
        return None
    if estimate.get("conservative_disk_peak_gib") is not None:
        return float(estimate["conservative_disk_peak_gib"])
    if estimate.get("conservative_disk_peak_gb") is not None:
        return float(estimate["conservative_disk_peak_gb"]) / fresh_root.GB_PER_GIB
    return None


def home_cold_cache(host_home: Path, names: list[str]) -> dict:
    """Host HOME caches env.sh adopts through its literal `$HOME/.cache/<name>`
    writes (matris/tace/eqnorm-style symlinks into the hub's models/). The
    isolated campaign HOME starts cold, so a fresh root re-downloads them:
    their MEASURED size on the host is the provisional addend to the start
    gate and to the measured floor. Read-only measurement of the
    real HOME; nothing there is touched.

    Deterministic, known paths only: `<host_home>/.cache/<name>` for the
    given names -- no search for weights anywhere else. A symlinked `.cache`
    or `<name>` is MEASURED through its resolved target (read-only du; the
    no-symlink rule guards escape and deletion, not measurement) with the
    resolution recorded under `resolved` as provenance; a dangling or
    unresolvable link is `skipped`. Inside a measured tree symlinks are not
    followed. An unreadable subtree is `skipped` with its errors. Anything
    skipped makes the result `partial`: a partial measurement is NOT a small
    one, and the caller must not use `total_gib` as an adequate preflight
    figure without an explicit conservative estimate from the operator (or
    must resource-block)."""
    dirs: dict[str, float] = {}
    skipped: dict[str, str] = {}
    resolved: dict[str, dict] = {}

    def resolve_dir(p: Path) -> Path | None:
        """The directory to measure for `p`: itself, or its symlink target
        (recorded); None (skipped) when dangling / not a directory."""
        if not p.is_symlink():
            return p if p.is_dir() else None
        try:
            target = p.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            skipped[str(p)] = f"symlink_unresolvable:{exc}"
            return None
        if not target.is_dir():
            skipped[str(p)] = f"symlink_not_a_dir:{target}"
            return None
        resolved[str(p)] = {"resolved_from": str(p), "resolved_to": str(target)}
        return target

    cache_root = Path(host_home) / ".cache"
    cache_dir = resolve_dir(cache_root)
    if cache_dir is None and str(cache_root) not in skipped:
        return {"unit": "GiB", "dirs": {}, "skipped": {}, "resolved": {}, "partial": False, "total_gib": 0.0,
                "basis": "no <host_home>/.cache on the host: nothing to re-download"}
    for name in dict.fromkeys(n for n in names if n):
        if cache_dir is None:
            break
        p = cache_root / name
        if not (cache_dir / name).is_symlink() and not (cache_dir / name).exists():
            continue  # absent: nothing to re-download, a complete answer of 0
        target = resolve_dir(cache_dir / name)
        if target is None:
            continue
        errors: list[str] = []
        size = fresh_root.du_bytes(target, errors)
        if errors:
            skipped[str(p)] = "unreadable:" + "; ".join(errors[:3])
            continue
        dirs[str(p)] = round(size / GIB, 3)
    return {"unit": "GiB", "dirs": dirs, "skipped": skipped, "resolved": resolved, "partial": bool(skipped),
            "total_gib": round(sum(dirs.values()), 3),
            "basis": "measured size of the host HOME caches this family would have adopted via env.sh; "
                     "the isolated campaign HOME starts cold, so they re-download into the root"
                     + ("; symlinked entries measured through their recorded targets" if resolved else "")
                     + ("; PARTIAL: some paths were skipped, total_gib is a lower bound" if skipped else "")}


# First-run fine-tune downloads: artifacts a family's FIRST ft_run fetches
# INTO the isolated root that the seeded inference weights do not cover
# (derived from the builders' prestage steps).
# Each entry names a deterministic host path to MEASURE (read-only) as the
# size estimate, or None when nothing on this host can stand in for it: an
# unknown size never becomes a number -- the fine-tune phase is
# resource-blocked unless the operator supplies an explicit conservative
# estimate (--ft-download-gib, recorded with provenance "operator_estimate").
# Sizes are MEASURED at deterministic upstream/registry cache paths under the
# host HOME (never a filesystem search); `copies` is how many copies the
# first run persists in the root (per the fetch audit: nequip
# 0.17.1 keeps the package under NEQUIP_CACHE_DIR/model_cache AND the
# prestage copies it to $OH_MY_MLIP_HOME/models/<env>/; TACE lands both as
# ~/.cache/tace/<model>.pt and as an HF blob of the same size). A family the
# audit did not complete is listed with an `unknown` item -- never zero.
FIRST_RUN_FT_DOWNLOADS: dict[str, list[dict]] = {
    "GRACE": [{"name": "GRACE fine-tune checkpoint (dict format; `grace_models checkpoint <model>` -> "
                       "$GRACE_CACHE/checkpoints/<model>; tar.gz downloaded then extracted: peak = archive + "
                       "extracted, size not measured)", "host_probe": None}],
    "NequIP": [{"name": "NequIP-OAM <Model>.nequip.zip packages (nequip.net:mir-group/<Model>:0.1), "
                        "x2: model_cache + prestage copy under models/",
                "host_probe": ".nequip/model_cache", "copies": 2}],
    "Allegro": [{"name": "Allegro-OAM-L .nequip.zip package (not cached on this host; nequip 0.15.0: 1x persisted "
                         "+ 1x transient)", "host_probe": None}],
    "MatterSim": [{"name": "MatterSim-v1.0.0-*.pth pretrained weights (~/.local/mattersim/pretrained_models)",
                   "host_probe": ".local/mattersim/pretrained_models", "copies": 1}],
    "TACE": [{"name": "TACE-OAM-L.pt (~/.cache/tace) x2: cache file + HF blob of the same size",
              "host_probe": ".cache/tace", "copies": 2}],
    "PET": [{"name": "PET additional first-run fetches: audit NOT completed -- unknown, not zero",
             "host_probe": None}],
    "MACE": [{"name": "MACE additional first-run fetches: audit NOT completed -- unknown, not zero",
              "host_probe": None}],
    "DeePMD": [{"name": "DeePMD additional first-run fetches: audit NOT completed -- unknown, not zero",
                "host_probe": None}],
    "DPA4": [{"name": "DPA4 additional first-run fetches: audit NOT completed -- unknown, not zero",
              "host_probe": None}],
}


def first_run_ft_downloads(family: str, host_home: Path) -> dict:
    """Budget addend for the artifacts the first fine-tune run of `family`
    downloads into the root. Sizes come only from measuring the named host
    path (provenance "measured_host:<path>"); a missing/symlinked/unreadable
    probe or a None probe is `unknown` -- listed, never estimated here."""
    items = []
    unknown = []
    for spec in FIRST_RUN_FT_DOWNLOADS.get(family or "", []):
        copies = int(spec.get("copies", 1))
        item = {"name": spec["name"], "gib": None, "provenance": "unknown", "copies": copies}
        probe = spec.get("host_probe")
        if probe:
            p = Path(host_home) / probe
            if p.is_dir() and not p.is_symlink():
                errors: list[str] = []
                size = fresh_root.du_bytes(p, errors)
                if not errors:
                    # the measured stand-in times the copies the first run
                    # persists in the root (never a per-file guess)
                    item.update(gib=round(size * copies / GIB, 3), measured_gib=round(size / GIB, 3),
                                provenance=f"measured_host:{p}" + (f" x{copies}" if copies != 1 else ""))
                else:
                    item["provenance"] = f"unknown (host probe unreadable: {p})"
            elif p.is_symlink():
                item["provenance"] = f"unknown (host probe is a symlink, not followed: {p})"
            else:
                item["provenance"] = f"unknown (host probe absent: {p})"
        if item["gib"] is None:
            unknown.append(item["name"])
        items.append(item)
    return {"unit": "GiB", "items": items, "known_gib": round(sum(i["gib"] for i in items if i["gib"] is not None), 3),
            "unknown": unknown,
            "basis": "artifacts the first ft_run fetches into the root beyond the seeded weights; "
                     "sizes only from measured host files at deterministic cache paths (x copies persisted), "
                     "otherwise unknown -- never zero"}


class DuSampler:
    """Peak hardlink-aware usage of one root, sampled on a thread
    (`budget_actual`)."""

    def __init__(self, root: Path, interval: float):
        self.root, self.interval = root, interval
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        try:
            self.peak = max(self.peak, fresh_root.du_bytes(self.root))
        except OSError:
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def start(self) -> "DuSampler":
        self._thread.start()
        return self

    def stop(self) -> int:
        self._stop.set()
        self._thread.join()
        self._sample()
        return self.peak


def _terminate_group(proc: subprocess.Popen, grace: float) -> str:
    """SIGTERM the child's whole process group, wait `grace`, then SIGKILL
    whatever is left. Returns how it ended."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return "exited"
    try:
        proc.wait(timeout=grace)
        return "terminated"
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        return "killed"


def _pump_sanitized(stream, fh, sanitize) -> None:
    """Reader thread: every line of a child's pipe is scrubbed BEFORE it is
    written to the log file, so the raw text never reaches disk."""
    for line in iter(stream.readline, ""):
        fh.write(sanitize(line))
        fh.flush()
    stream.close()


def run_phase_monitored(command: list[str], cwd: Path, env: dict | None, *, log_stem: Path,
                        hooks: FreshHooks, df_path: Path, launched: list[int] | None = None,
                        sanitize=None) -> dict:
    """Run one phase in its own session/process group with stdout/stderr
    streamed to <log_stem>.out.log / .err.log (full logs, preserved later).
    While it runs, the MEASURED free space at `df_path` is re-read every
    hooks.df_poll_seconds: below hooks.min_free_gib the group is stopped
    (SIGTERM, grace, SIGKILL) and the phase is reported aborted=disk_floor;
    hooks.cancel (SIGTERM/SIGINT to the driver) stops it the same way with
    aborted=terminated. The child's session id (= its pid) is appended to
    `launched` so cleanup can refuse while any descendant of a phase is
    still alive. With `sanitize` (a str -> str scrubber) the child's output
    goes through pipes and every line is scrubbed BEFORE it is persisted:
    nothing unscrubbed is written to the log files, and the returned
    stdout/stderr are read back from those scrubbed files."""
    log_stem.parent.mkdir(parents=True, exist_ok=True)
    out_path, err_path = Path(f"{log_stem}.out.log"), Path(f"{log_stem}.err.log")
    floor = hooks.min_free_gib * GIB
    min_free = None
    aborted = None
    with out_path.open("w", encoding="utf-8") as out_fh, err_path.open("w", encoding="utf-8") as err_fh:
        if sanitize is None:
            proc = subprocess.Popen(command, cwd=str(cwd), env=env, stdout=out_fh, stderr=err_fh,
                                    start_new_session=True)
            pumps: list[threading.Thread] = []
        else:
            proc = subprocess.Popen(command, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    start_new_session=True, text=True, encoding="utf-8", errors="replace")
            pumps = [threading.Thread(target=_pump_sanitized, args=(proc.stdout, out_fh, sanitize), daemon=True),
                     threading.Thread(target=_pump_sanitized, args=(proc.stderr, err_fh, sanitize), daemon=True)]
            for t in pumps:
                t.start()
        if launched is not None:
            launched.append(proc.pid)
        while True:
            try:
                proc.wait(timeout=hooks.df_poll_seconds)
                break
            except subprocess.TimeoutExpired:
                pass
            free = hooks.disk_free(df_path)
            min_free = free if min_free is None else min(min_free, free)
            if free < floor:
                aborted = "disk_floor"
                ended = _terminate_group(proc, hooks.grace_seconds)
                break
            if hooks.cancel.is_set():
                aborted = "terminated"
                ended = _terminate_group(proc, hooks.grace_seconds)
                break
        for t in pumps:  # the pipes close when the group is gone; drain them fully
            t.join()
    free = hooks.disk_free(df_path)
    min_free = free if min_free is None else min(min_free, free)
    stdout = out_path.read_text(encoding="utf-8", errors="replace")
    stderr = err_path.read_text(encoding="utf-8", errors="replace")
    return {"rc": proc.returncode, "stdout": stdout, "stderr_tail": stderr[-STDERR_TAIL_CHARS:],
            "aborted": aborted, "ended": ended if aborted else "exited", "pgid": proc.pid,
            "min_free_gib": round(min_free / GIB, 3), "out_log": str(out_path), "err_log": str(err_path)}


# Credential shapes scrubbed from every inventory file and recorded command
# before persistence: userinfo in URLs, token-style query parameters, HF /
# GitHub / generic bearer tokens.
_SECRET_PATTERNS = [
    (re.compile(r"(?i)(https?://)[^/\s@:]+:[^/\s@]+@"), r"\1***:***@"),
    (re.compile(r"(?i)([?&](?:token|access_token|api_key|apikey|key|auth|password|secret)=)[^&\s]+"), r"\1***"),
    (re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"), "hf_***"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b"), "gh*_***"),
    (re.compile(r"(?i)(authorization:\s*bearer\s+)\S+"), r"\1***"),
]


def sanitize_secrets(text: str) -> str:
    for pat, rep in _SECRET_PATTERNS:
        text = pat.sub(rep, text)
    return text


INVENTORY_KINDS = ("conda_explicit", "pip_freeze", "pip_list")


def dependency_inventory(runtime: Path, env: str, cycle_env: dict, hooks: "FreshHooks", *, logs: Path,
                         launched: list[int], df_path: Path) -> dict:
    """Per-owned-env dependency evidence, captured UNDER THE OWNED INTERPRETER
    after install: `conda list --explicit -p <prefix>`, `pip freeze`,
    `pip list --format=json`, and the runtime registry's resolve() answers
    for every variant (the isolation probe's report, verbatim). Written to
    <root>/.sweep/inventory/ (sanitized; preserved before cleanup, every file
    REQUIRED). The owned prefix is <root>/envs/<env> -- the only place
    install.sh creates an env inside a root. Inventories record what was
    installed; they do not by themselves close the dependency-replay gap
    (an exact replay procedure is still required), and the row says so."""
    inv_dir = runtime / ".sweep" / "inventory"
    inv_dir.mkdir(parents=True, exist_ok=True)
    prefix = runtime / "envs" / env
    owned_python = prefix / "bin" / "python"
    files = {k: inv_dir / f"{env}.{k}.{'json' if k in ('pip_list', 'resolve') else 'txt'}"
             for k in INVENTORY_KINDS + ("resolve",)}
    required = [str(f) for f in files.values()]
    evidence: dict = {"prefix": str(prefix), "owned_python": str(owned_python), "files": {},
                      "commands": {}, "problems": [],
                      "note": "inventories record the installed set; they do not close the dependency-replay "
                              "gap -- an exact replay procedure is still required"}
    if not prefix.is_dir():
        evidence["problems"].append(f"owned prefix missing: {prefix}")
        return {"state": "failed(inventory:prefix_missing)", "returncode": 1, "required": required,
                "stderr_tail": evidence["problems"][-1], "evidence": evidence}
    commands = {
        "conda_explicit": list(hooks.conda_cmd or ["conda"]) + ["list", "--explicit", "-p", str(prefix)],
        "pip_freeze": [str(owned_python), "-m", "pip", "freeze"],
        "pip_list": [str(owned_python), "-m", "pip", "list", "--format=json"],
    }
    if hooks.inventory_cmd:  # TEST ONLY: one fake tool answering every kind
        commands = {k: list(hooks.inventory_cmd) + [k, str(prefix), str(owned_python)] for k in commands}
    rc_total = 0
    aborted: dict | None = None
    for kind, cmd in commands.items():
        evidence["commands"][kind] = [sanitize_secrets(c) for c in cmd]
        try:
            # every output line is scrubbed BEFORE it reaches the phase logs
            res = run_phase_monitored(cmd, runtime, cycle_env, log_stem=logs / f"inventory.{kind}", hooks=hooks,
                                      df_path=df_path, launched=launched, sanitize=sanitize_secrets)
        except OSError as exc:  # a tool that cannot even start (no interpreter in the prefix, ...)
            rc_total += 1
            evidence["problems"].append(sanitize_secrets(f"{kind}: could not run {cmd[0]}: {exc}"))
            continue
        if res["aborted"]:
            # disk floor / driver stop: the same outcome as any other phase
            # (the caller raises CycleAbort); the remaining kinds are not run
            rc_total += 1
            aborted = res
            evidence["problems"].append(f"{kind}: aborted={res['aborted']} child group {res['ended']}")
            break
        text = res["stdout"]  # already scrubbed at the pipe
        if res["rc"] == 0 and text.strip() and _inventory_well_formed(kind, text):
            files[kind].write_text(text, encoding="utf-8")
            evidence["files"][kind] = {"path": str(files[kind]), "sha256": fresh_root.sha256_file(files[kind]),
                                       "bytes": files[kind].stat().st_size}
        else:
            rc_total += 1
            why = "empty output" if res["rc"] == 0 and not text.strip() else \
                ("malformed output" if res["rc"] == 0 else f"rc={res['rc']}")
            evidence["problems"].append(f"{kind}: {why} {res['stderr_tail'][-300:]}".rstrip())
    # registry resolve() answers under the owned interpreter (no re-implemented path logic)
    if aborted is None:
        iso = fresh_root.verify_isolation(runtime, python=str(owned_python) if not hooks.inventory_cmd else hooks.probe_python)
        report = {"python": str(owned_python), "isolation_state": iso.get("state"), "problems": iso.get("problems"),
                  "entries": iso.get("entries"), "probe": iso.get("probe")}
        files["resolve"].write_text(sanitize_secrets(json.dumps(report, indent=1, sort_keys=True)) + "\n", encoding="utf-8")
        evidence["files"]["resolve"] = {"path": str(files["resolve"]), "sha256": fresh_root.sha256_file(files["resolve"]),
                                        "bytes": files["resolve"].stat().st_size}
        if not iso.get("ok"):
            rc_total += 1
            evidence["problems"].append(sanitize_secrets(f"resolve: {iso.get('state')} {json.dumps(iso.get('problems'))[:300]}"))
    state = "passed" if rc_total == 0 else "failed(inventory)"
    return {"state": state, "returncode": rc_total, "required": required, "aborted": aborted,
            "stderr_tail": "; ".join(evidence["problems"])[:STDERR_TAIL_CHARS] if evidence["problems"] else None,
            "evidence": evidence}


def _inventory_well_formed(kind: str, text: str) -> bool:
    """Shape check per inventory kind: pip_list must be a JSON list of
    objects; the text kinds need at least one non-comment line."""
    if kind == "pip_list":
        try:
            data = json.loads(text)
        except ValueError:
            return False
        return isinstance(data, list) and all(isinstance(d, dict) for d in data)
    return any(ln.strip() and not ln.startswith("#") for ln in text.splitlines())


def fresh_cycle(env: str, hub: Path, runtime_parent: Path, campaign_dir: Path, ledger: CampaignLedger,
                allowlist: list[str], hooks: FreshHooks) -> bool:
    """One disposable-root cycle for `env`. Returns True when the campaign
    must PAUSE (unattributable change to a mandatory-hash target) or STOP
    (driver terminated)."""
    family = env_family(env, hub)
    variants = family_versions(family, hub) if family else []
    run_id = f"{env}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    runtime = runtime_parent / run_id
    base = {"env": env, "family": family, "runtime_root": str(runtime)}
    started = time.monotonic()
    df_path = runtime_parent if runtime_parent.exists() else hub

    def rows_for_all(phase: str, state: str, detail: str, **extra) -> None:
        for kind in ("inference", "finetune"):
            for v in variants:
                ledger.append(variant=v, kind=kind, phase=phase, state=state, stderr_tail=detail, **base, **extra)

    def free_gib() -> float:
        return hooks.disk_free(df_path) / GIB

    def floor_check(phase: str) -> None:
        """Measured mid-cycle floor between phases."""
        free = free_gib()
        if free < hooks.min_free_gib:
            raise CycleAbort("resource-blocked",
                             f"before {phase}: free {free:.2f} GiB < {hooks.min_free_gib:.2f} GiB floor (measured)")
        if hooks.cancel.is_set():
            raise CycleAbort("terminated", f"driver received a stop signal before {phase}")

    def phase_result(res: dict, phase: str) -> None:
        if res["aborted"] == "disk_floor":
            raise CycleAbort("resource-blocked",
                             f"during {phase}: free fell to {res['min_free_gib']} GiB < {hooks.min_free_gib:.2f} GiB "
                             f"floor (measured); child group {res['ended']}")
        if res["aborted"] == "terminated":
            raise CycleAbort("terminated", f"during {phase}: driver stop signal; child group {res['ended']}")

    if not family or not variants:
        ledger.append(variant="*", phase="resolve", state="failed(resolve)", returncode=1,
                      stderr_tail=f"no registry family lives in env {env!r}", **base)
        return False

    # --- start gate: MEASURED free space vs the preflight conservative
    # peak (GiB) + the cold isolated-HOME caches this family re-downloads
    # (measured on the host) + first-run FT downloads + this harness's start
    # reserve. A peak the preflight does not estimate is taken ONLY from the
    # operator's explicit conservative --peak-gib; otherwise the cycle is
    # resource-blocked before anything is materialized: the mid-cycle floor
    # monitor stops a filling disk, it is not proof that the peak fits.
    free_start = free_gib()
    estimate = preflight_row(hooks.preflight, env)
    peak_gib = peak_estimate_gib(estimate)
    if peak_gib is not None:
        peak_provenance = "preflight"
    elif hooks.peak_gib is not None:
        peak_gib, peak_provenance = hooks.peak_gib, "operator_estimate"
    else:
        peak_provenance = "unknown"
    cold = home_cold_cache(hooks.host_home, [env, family, family.lower()])
    # a PARTIAL cold-cache measurement is a lower bound, never a budget: it
    # is replaced by the operator's explicit conservative estimate or the
    # cycle is resource-blocked before anything is materialized
    if cold["partial"] and hooks.cold_cache_gib is not None:
        cold_gib, cold_provenance = hooks.cold_cache_gib, "operator_estimate"
    elif cold["partial"]:
        cold_gib, cold_provenance = None, "unknown(partial_measurement)"
    else:
        cold_gib, cold_provenance = cold["total_gib"], "measured_host_home"
    # first-run FT downloads (known part measured on the host; unknown part
    # either operator-estimated or the FT phase is blocked, below)
    ftdl = first_run_ft_downloads(family, hooks.host_home) if hooks.ft_dataset is not None else \
        {"unit": "GiB", "items": [], "known_gib": 0.0, "unknown": [], "basis": "no --ft-dataset: no fine-tune phase"}
    # --ft-download-gib semantics (every family, additive, conservative): the
    # operator figure is ADDED to the measured known part -- it never replaces
    # a measurement, so nothing measured is double-counted against it -- and
    # it is the explicit bound for the family's unknown items; a family with
    # unknown items and no figure keeps its fine-tune phase blocked (unknown
    # is never zero). --peak-gib never covers downloads.
    op_gib = hooks.ft_download_gib
    if op_gib is not None:
        ftdl_gib = ftdl["known_gib"] + op_gib
        ftdl_provenance = ("measured_host+operator_estimate" if ftdl["items"]
                           else "operator_estimate")
        ft_block_reason = None
    elif ftdl["unknown"]:
        ftdl_gib, ftdl_provenance = ftdl["known_gib"], "partial(unknown items excluded)"
        ft_block_reason = ("first-run fine-tune download size unknown for: " + "; ".join(ftdl["unknown"])
                           + " (no --ft-download-gib estimate given; unknown is never zero)")
    else:
        ftdl_gib, ftdl_provenance = ftdl["known_gib"], "measured_host"
        ft_block_reason = None
    ftdl_operator = {"gib": op_gib, "covers_unknown": list(ftdl["unknown"]) if op_gib is not None else [],
                     "semantics": "added to the measured known part; the explicit bound for unknown items; "
                                  "never replaces a measurement; --peak-gib does not cover downloads"}
    addend = None if cold_gib is None else cold_gib + ftdl_gib
    gate_gib = None if (peak_gib is None or addend is None) else peak_gib + addend + hooks.start_reserve_gib
    floor_gate_gib = None if addend is None else hooks.min_free_gib + addend
    budget_evidence = {"unit": "GiB", "free_gib": round(free_start, 3), "peak_estimate_gib": peak_gib,
                       "peak_estimate_provenance": peak_provenance,
                       "estimate_status": "unknown" if peak_gib is None else
                       (estimate or {}).get("estimate_confidence", "provisional" if peak_provenance == "preflight"
                                            else "operator_estimate"),
                       "home_cold_cache": cold, "home_cold_cache_gib": cold_gib, "home_cold_cache_provenance": cold_provenance,
                       "first_run_ft_downloads": ftdl, "first_run_ft_downloads_gib": round(ftdl_gib, 3),
                       "first_run_ft_downloads_provenance": ftdl_provenance,
                       "first_run_ft_downloads_operator": ftdl_operator,
                       "start_reserve_gib": hooks.start_reserve_gib, "gate_gib": gate_gib,
                       "min_free_gib": hooks.min_free_gib, "floor_gate_gib": floor_gate_gib,
                       "budget_estimate": estimate,
                       "note": "the start gate needs a peak estimate (preflight or --peak-gib): the mid-cycle floor "
                               "monitor stops a filling disk, it is not proof that the install/FT peak fits"}
    if peak_gib is None:
        rows_for_all("budget", "resource-blocked",
                     f"no conservative peak estimate for env {env!r} (preflight has none, no --peak-gib given); "
                     f"the measured floor alone is not a budget",
                     evidence=budget_evidence)
        return False
    if cold_gib is None:
        rows_for_all("budget", "resource-blocked",
                     f"cold HOME cache size could not be measured completely ({json.dumps(cold['skipped'])}); "
                     f"a partial measurement is not a budget -- give --cold-cache-gib (conservative) or fix the path",
                     evidence=budget_evidence)
        return False
    if free_start < gate_gib:
        rows_for_all("budget", "resource-blocked",
                     f"measured free {free_start:.2f} GiB < start gate {gate_gib:.2f} GiB "
                     f"(peak estimate {peak_gib:.2f} + cold HOME caches {cold_gib:.2f} "
                     f"+ first-run FT downloads {ftdl_gib:.2f} + reserve {hooks.start_reserve_gib:.2f})",
                     evidence={**budget_evidence, "additional_free_gib_needed": round(gate_gib - free_start, 3)})
        return False
    if free_start < floor_gate_gib:
        rows_for_all("skipped_disk", "resource-blocked",
                     f"measured free {free_start:.2f} GiB < {floor_gate_gib:.2f} GiB "
                     f"(floor {hooks.min_free_gib:.2f} + cold HOME caches {cold_gib:.2f} + first-run FT downloads {ftdl_gib:.2f})",
                     evidence={**budget_evidence, "additional_free_gib_needed": round(floor_gate_gib - free_start, 3)})
        return False

    # --- 1. snapshot --check (mandatory before every materialization) + 2. snapshot
    try:
        manifest = fresh_root.build_manifest(hub, allowlist)
        written = fresh_root.write_snapshot(hub, manifest, campaign_dir)
    except fresh_root.FreshRootError as exc:
        ledger.append(variant="*", phase="snapshot_check", state=exc.state, returncode=1,
                      stderr_tail=json.dumps(exc.detail), **base)
        return False
    sha = manifest["manifest_sha256"]
    base["manifest_sha256"] = sha
    ledger.append(variant="*", phase="snapshot", state="passed", returncode=0,
                  evidence={**written, "git_head": manifest["git_head"],
                            "dirty_tracked_paths": manifest["dirty_tracked_paths"],
                            "included_untracked": manifest["included_untracked"],
                            "file_count": manifest["file_count"]}, **base)

    # --- 3. mandatory hashes BEFORE
    hashes_before = mandatory_hash_targets(hub, env)

    # --- 4. materialize (re-checks the working tree itself)
    owned_registry = campaign_dir / fresh_root.OWNED_ROOTS_FILE
    try:
        mat = fresh_root.materialize(Path(written["snapshot_dir"]), runtime, campaign_id=ledger.campaign_id,
                                     repo=hub, allowlist=allowlist, owned_registry=owned_registry)
    except fresh_root.FreshRootError as exc:
        ledger.append(variant="*", phase="materialize", state=exc.state, returncode=1,
                      stderr_tail=json.dumps(exc.detail), **base)
        return False
    # the EFFECTIVE child environment: inherited cache overrides dropped,
    # every route (HOME included) inside the root, read-only inputs as paths
    cycle_env, env_report = fresh_root.build_cycle_env(runtime, os.environ)
    exports = env_report["exports"]
    ledger.append(variant="*", phase="materialize", state="passed", returncode=0,
                  evidence={"env_file": mat["env_file"], "exports": exports, "owned_registry": mat["owned_registry"],
                            "rejected_inherited": env_report["rejected_inherited"],
                            "read_only_inputs": env_report["read_only_inputs"]}, **base)
    sampler = DuSampler(runtime, hooks.du_sample_seconds).start()
    logs = runtime / ".sweep" / "phases"
    final_artifacts: list[str] = []
    missing_final: list[str] = []
    bundle_dirs: list[str] = []  # checkpoint-bundle directories to mirror under the preserved copy
    launched_groups: list[int] = []  # session ids of every phase child (cleanup quiescence)
    aborted: str | None = None
    terminated = False
    peak = 0

    try:
        # --- 5. seed-cache (copy only)
        if hooks.seed_items:
            try:
                seeded = fresh_root.seed_cache(runtime, hooks.seed_items)
                ledger.append(variant="*", phase="seed_cache", state="passed", returncode=0,
                              evidence={"weights_source": seeded["weights_source"],
                                        "seeded": seeded["seeded"]}, **base)
            except fresh_root.FreshRootError as exc:
                ledger.append(variant="*", phase="seed_cache", state=exc.state, returncode=1,
                              stderr_tail=json.dumps(exc.detail), **base)
                raise CycleAbort(exc.state, json.dumps(exc.detail))
        else:
            ledger.append(variant="*", phase="seed_cache", state="passed", returncode=0,
                          evidence={"weights_source": "fresh-download", "seeded": []}, **base)

        # --- 6. routes + 7. isolation pre-check (abort BEFORE any compute)
        routes = fresh_root.verify_routes(runtime, cycle_env, conda_cmd=hooks.conda_cmd)
        ledger.append(variant="*", phase="routes", state=routes["state"],
                      returncode=0 if routes["ok"] else 1, evidence=routes, **base)
        if not routes["ok"]:
            raise CycleAbort(routes["state"], json.dumps(routes["problems"]))
        iso = fresh_root.verify_isolation(runtime, python=hooks.probe_python)
        ledger.append(variant="*", phase="isolation_pre", state=iso["state"],
                      returncode=0 if iso["ok"] else 1, evidence=iso, **base)
        if not iso["ok"]:
            raise CycleAbort(iso["state"], json.dumps(iso["problems"]))

        # --- 8. install (monitored: measured floor + orderly stop)
        floor_check("install")
        install = (hooks.install_cmd or [str(runtime / "install.sh")]) + [env]
        res = run_phase_monitored(install, runtime, cycle_env, log_stem=logs / "install", hooks=hooks,
                                  df_path=df_path, launched=launched_groups)
        ledger.append(variant="*", phase="install",
                      state="passed" if res["rc"] == 0 and not res["aborted"] else "failed(install)",
                      returncode=res["rc"], stderr_tail=res["stderr_tail"],
                      evidence={"command": install, "out_log": res["out_log"], "err_log": res["err_log"],
                                "min_free_gib": res["min_free_gib"], "aborted": res["aborted"]}, **base)
        phase_result(res, "install")
        if res["rc"] != 0:
            raise CycleAbort("failed(install)", res["stderr_tail"])

        # --- 9. isolation post-install (the runtime's own resolve(), again)
        iso = fresh_root.verify_isolation(runtime, python=hooks.probe_python)
        ledger.append(variant="*", phase="isolation_post", state=iso["state"],
                      returncode=0 if iso["ok"] else 1, evidence=iso, **base)
        if not iso["ok"]:
            raise CycleAbort(iso["state"], json.dumps(iso["problems"]))

        # --- 9b. dependency inventory of the OWNED env (evidence for the
        # dependency-replay gap; preserved before cleanup). Failure does not
        # abort the cycle, but the missing files keep preserve -> cleanup closed.
        floor_check("inventory")
        inv = dependency_inventory(runtime, env, cycle_env, hooks, logs=logs, launched=launched_groups, df_path=df_path)
        final_artifacts.extend(inv["required"])
        ledger.append(variant="*", phase="inventory", state=inv["state"], returncode=inv["returncode"],
                      stderr_tail=inv["stderr_tail"], evidence=inv["evidence"], **base)
        if inv["aborted"]:
            phase_result(inv["aborted"], "inventory")

        # --- 10. inference verify per variant (explicit --version, never
        # recording into models.local.json even inside the disposable root)
        for v in variants:
            floor_check(f"verify {v}")
            verify = (hooks.verify_cmd or [sys.executable, str(runtime / "scripts" / "setup_verify.py")]) \
                + [family, "--version", v, "--json", "--no-local-record"]
            res = run_phase_monitored(verify, runtime, cycle_env, log_stem=logs / f"verify.{v}", hooks=hooks,
                                      df_path=df_path, launched=launched_groups)
            verdict = last_json_line(res["stdout"])
            passed = res["rc"] == 0 and not res["aborted"] and bool(verdict and verdict.get("pass"))
            ledger.append(variant=v, kind="inference", phase="verify",
                          state="passed" if passed else "failed(verify)",
                          returncode=res["rc"], stderr_tail=res["stderr_tail"], verdict=verdict,
                          evidence={"command": verify, "degraded": bool(verdict and verdict.get("degraded")),
                                    "log": str(runtime / ".sweep" / "verify" / f"{env}.{v}.log"),
                                    "out_log": res["out_log"], "err_log": res["err_log"],
                                    "min_free_gib": res["min_free_gib"]}, **base)
            phase_result(res, f"verify {v}")

        # --- 11. fine-tune sweep (monitored as one child group)
        if hooks.ft_dataset is None:
            for v in variants:
                ledger.append(variant=v, kind="finetune", phase="ft_sweep", state="failed(ft_dataset_missing)",
                              returncode=None, stderr_tail="no --ft-dataset given; fine-tune rows cannot pass", **base)
        elif ft_block_reason is not None:
            # the first run would download artifacts of UNKNOWN size into the
            # root: not budgeted, so not attempted (inference rows above stand)
            for v in variants:
                ledger.append(variant=v, kind="finetune", phase="ft_sweep", state="resource-blocked",
                              returncode=None, stderr_tail=ft_block_reason,
                              evidence={"first_run_ft_downloads": ftdl}, **base)
        else:
            floor_check("ft_sweep")
            ft_ledger = runtime / ".ft" / f"{env}.jsonl"
            ft = (hooks.ft_cmd or [sys.executable, str(runtime / "scripts" / "ft_sweep.py")]) + [
                "--env", env, "--dataset", str(hooks.ft_dataset), "--ledger", str(ft_ledger),
                "--campaign-id", ledger.campaign_id, "--manifest-sha256", sha,
                "--out-root", str(runtime / ".ft" / env), "--min-free-gib", str(hooks.min_free_gib),
            ] + (["--audit", str(hooks.ft_audit)] if hooks.ft_audit else []) + list(hooks.ft_extra_args)
            res = run_phase_monitored(ft, runtime, cycle_env, log_stem=logs / "ft_sweep", hooks=hooks,
                                      df_path=df_path, launched=launched_groups)
            ft_rows = []
            if ft_ledger.exists():
                ft_rows = [json.loads(ln) for ln in ft_ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
            terminal = {r["variant"]: r for r in ft_rows if r.get("state") and r.get("variant")}
            for v in variants:
                r = terminal.get(v)
                if r is None:
                    ledger.append(variant=v, kind="finetune", phase="ft_sweep",
                                  state="resource-blocked" if res["aborted"] == "disk_floor" else "failed(ft_sweep)",
                                  returncode=res["rc"],
                                  stderr_tail=res["stderr_tail"] or f"ft_sweep produced no terminal row (aborted={res['aborted']})",
                                  evidence={"command": ft, "ft_ledger": str(ft_ledger), "out_log": res["out_log"],
                                            "err_log": res["err_log"], "aborted": res["aborted"]}, **base)
                    continue
                ev = {**(r.get("evidence") or {}), "ft_ledger": str(ft_ledger)}
                # the checkpoint, the rerun script and ft_run's provenance
                # record (ft_run.json: rematerialize argv, seed control,
                # designated checkpoint) are REQUIRED preserved artifacts
                for key in ("ckpt", "sh", "ft_run_json"):
                    if ev.get(key):
                        final_artifacts.append(ev[key])
                if r["state"] == "passed" and not ev.get("ft_run_json"):
                    missing_final.append(f"{v}: passed fine-tune row carries no ft_run.json provenance record")
                # a checkpoint that is one file of a bundle (GRACE SavedModel:
                # saved_model.pb + variables/ + ...) is preserved WHOLE -- the
                # witness file alone does not reload
                for f in (ev.get("ckpt_bundle") or {}).get("files") or []:
                    if f.get("path") and f["path"] not in final_artifacts:
                        final_artifacts.append(f["path"])
                # the bundle's directories (an empty assets/ included) are
                # recreated under the preserved copy: file copies alone drop them
                for d in [(ev.get("ckpt_bundle") or {}).get("dir")] + ((ev.get("ckpt_bundle") or {}).get("dirs") or []):
                    if d and d not in bundle_dirs:
                        bundle_dirs.append(d)
                cfg = Path(ev["out"]) / "finetune_config.json" if ev.get("out") else None
                if cfg and cfg.is_file():
                    final_artifacts.append(str(cfg))
                if r["state"] == "passed" and not ev.get("ckpt"):
                    # a pass without a checkpoint path has nothing to preserve:
                    # recorded so preserve fails closed and the root is retained
                    missing_final.append(f"{v}: passed fine-tune row carries no checkpoint path")
                ledger.append(variant=v, kind="finetune", phase=f"ft:{r.get('phase')}", state=r["state"],
                              returncode=r.get("returncode"), stderr_tail=r.get("stderr_tail"), evidence=ev, **base)
            phase_result(res, "ft_sweep")

        # --- 12. source-hash verify
        src = fresh_root.verify_sources(runtime, manifest)
        ledger.append(variant="*", phase="sources", state=src["state"], returncode=0 if src["ok"] else 1,
                      evidence={"mutated": src["mutated"], "missing": src["missing"]}, **base)
    except CycleAbort as exc:
        aborted = exc.state
        terminated = exc.state == "terminated"
        ledger.append(variant="*", phase="abort", state=exc.state, returncode=1, stderr_tail=exc.detail, **base)
        rows_for_all("aborted", exc.state, f"cycle stopped before this variant completed: {exc.detail}"[:STDERR_TAIL_CHARS])
    except Exception as exc:  # noqa: BLE001 -- recorded, never swallowed silently
        aborted = f"failed(exception:{type(exc).__name__})"
        ledger.append(variant="*", phase="abort", state=aborted, returncode=1, stderr_tail=str(exc)[:STDERR_TAIL_CHARS], **base)
        rows_for_all("aborted", aborted, str(exc)[:STDERR_TAIL_CHARS])
    finally:
        peak = sampler.stop()

    # --- 13. mandatory hashes AFTER (attribution). The row reports what was
    # OBSERVED (before/after hashes, which targets changed); a change is
    # attributed to nobody -- the reader concludes, the campaign pauses.
    hashes_after = mandatory_hash_targets(hub, env)
    changed = {p: {"before": hashes_before[p], "after": hashes_after.get(p)}
               for p in hashes_before if hashes_before[p] != hashes_after.get(p)}
    pause = bool(changed)
    ledger.append(variant="*", phase="attribution", state="failed(attribution)" if changed else "passed",
                  returncode=1 if changed else 0,
                  evidence={"targets_before": hashes_before, "targets_after": hashes_after, "changed": changed,
                            "attribution": "unknown" if changed else "unchanged",
                            "note": "observed hashes only; a changed target is not attributed to any writer"}, **base)

    # --- 14. budget row (GiB; estimate vs measured actual)
    wall = time.monotonic() - started
    free_end = free_gib()
    home_dir = runtime / "home"
    isolated_home_gib = round(fresh_root.du_bytes(home_dir) / GIB, 3) if home_dir.is_dir() else 0.0
    ledger.append(variant="*", phase="budget", state="passed", returncode=0,
                  evidence={**budget_evidence,
                            "budget_actual": {"unit": "GiB", "peak_bytes": peak, "peak_gib": round(peak / GIB, 3),
                                              "isolated_home_gib": isolated_home_gib,
                                              "wall_seconds": round(wall, 1),
                                              "free_gib_start": round(free_start, 3), "free_gib_end": round(free_end, 3),
                                              "aborted": aborted}}, **base)

    # --- 15. preserve (verified copies OUTSIDE the root; cleanup needs this)
    # Every final artifact a fine-tune row named (checkpoint, rerun script,
    # config) is REQUIRED: a missing one fails preserve and, below, keeps the
    # root -- cleanup never proceeds on logs alone.
    preserved_record: Path | None = None
    try:
        if missing_final:
            raise fresh_root.FreshRootError("failed(preserve:required_missing)", missing_final)
        rec = fresh_root.preserve_artifacts(runtime, campaign_dir / run_id, required=final_artifacts)
        preserved_record = Path(rec["record"])
        # checkpoint-bundle directories mirrored under the copy (empty ones too)
        mirrored_dirs = []
        for d in bundle_dirs:
            src = Path(d)
            if src.is_dir() and not src.is_symlink() and fresh_root._inside(src, runtime):
                dst = Path(rec["dest"]) / src.relative_to(runtime)
                dst.mkdir(parents=True, exist_ok=True)
                mirrored_dirs.append(str(dst))
        ledger.append(variant="*", phase="preserve", state="passed", returncode=0,
                      evidence={"record": rec["record"], "dest": rec["dest"], "file_count": rec["file_count"],
                                "bytes": rec["bytes"], "final_artifacts": final_artifacts,
                                "required_artifacts": final_artifacts,
                                "files": [f["dst"] for f in rec["files"]], "bundle_dirs": mirrored_dirs}, **base)
    except fresh_root.FreshRootError as exc:
        ledger.append(variant="*", phase="preserve", state=exc.state, returncode=1,
                      stderr_tail=json.dumps(exc.detail),
                      evidence={"final_artifacts": final_artifacts, "required_artifacts": final_artifacts,
                                "missing": exc.detail}, **base)

    # --- 16. guarded cleanup (never after a termination: preserve, retain, stop)
    if terminated:
        ledger.append(variant="*", phase="cleanup", state="retained", returncode=0,
                      stderr_tail="driver terminated: runtime root retained for inspection", **base)
    elif not hooks.cleanup:
        ledger.append(variant="*", phase="cleanup", state="retained", returncode=0,
                      stderr_tail="--no-cleanup: runtime root kept", **base)
    elif preserved_record is None:
        ledger.append(variant="*", phase="cleanup", state="failed(cleanup:evidence_not_durable)", returncode=1,
                      stderr_tail="preserve did not succeed (logs and/or required final artifacts not durable); "
                                  "the runtime root is retained", **base)
    else:
        try:
            result = fresh_root.cleanup(runtime, ledger.path, preserved=preserved_record,
                                        owned_registry=owned_registry, allowed_parent=runtime_parent,
                                        protected=[hub], proc_root=hooks.proc_root,
                                        owned_groups=launched_groups)
            ledger.append(variant="*", phase="cleanup", state="cleaned", returncode=0, evidence=result, **base)
        except fresh_root.FreshRootError as exc:
            ledger.append(variant="*", phase="cleanup", state=exc.state, returncode=1,
                          stderr_tail=json.dumps(exc.detail), **base)
    # proof of cleanup = owned path absence; df is a diagnostic level only
    ledger.append(variant="*", phase="post_cleanup", state="passed" if (not runtime.exists() or not hooks.cleanup or terminated)
                  else "failed(cleanup:incomplete)", returncode=0,
                  evidence={"runtime_absent": not runtime.exists(), "unit": "GiB",
                            "free_gib_after_cleanup": round(free_gib(), 3)}, **base)
    return pause or terminated


def fresh_sweep(targets: list[str], hub: Path, runtime_parent: Path, campaign_id: str,
                allowlist_path: Path | None, hooks: FreshHooks, ledger_path: Path | None = None) -> Path:
    """Serialized campaign over `targets`; returns the campaign ledger path.
    SIGTERM/SIGINT set hooks.cancel: the running child group is stopped in
    order, evidence is preserved, the root retained, the campaign stops."""
    hub = hub.resolve()
    campaign_dir = hub / ".sweep" / f"campaign_{campaign_id}"
    ledger = CampaignLedger(ledger_path or campaign_dir / "ledger.jsonl", campaign_id)
    try:
        allowlist = fresh_root.load_allowlist(allowlist_path)
    except fresh_root.FreshRootError as exc:
        ledger.append(phase="plan", state=exc.state, returncode=1, stderr_tail=json.dumps(exc.detail))
        return ledger.path
    envs = [(t, resolve_target_env(t, hub)) for t in targets]
    ledger.append(phase="plan", targets=[e or t for t, e in envs], hub=str(hub),
                  runtime_parent=str(runtime_parent), allowlist=str(allowlist_path) if allowlist_path else None,
                  ft_dataset=str(hooks.ft_dataset) if hooks.ft_dataset else None,
                  token_source=token_source(), preflight_loaded=bool(hooks.preflight),
                  unit="GiB", min_free_gib=hooks.min_free_gib, start_reserve_gib=hooks.start_reserve_gib,
                  df_poll_seconds=hooks.df_poll_seconds)

    try:
        foreign = scan_foreign_processes(proc_root=hooks.proc_root)
        if foreign:
            ledger.append(phase="concurrency", state="failed(concurrency)", returncode=1,
                          stderr_tail="other install/finetune processes running", evidence={"processes": foreign})
            return ledger.path
        lock = acquire_lock(hub / ".sweep", campaign_id, hooks.proc_root)
    except fresh_root.FreshRootError as exc:
        ledger.append(phase="concurrency", state=exc.state, returncode=1, stderr_tail=json.dumps(exc.detail))
        return ledger.path

    previous = {}
    if threading.current_thread() is threading.main_thread():
        def _on_signal(signum, _frame):
            hooks.cancel.set()
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous[sig] = signal.signal(sig, _on_signal)
    try:
        runtime_parent.mkdir(parents=True, exist_ok=True)
        # the CANONICAL parent is what the ownership registry binds and what
        # cleanup is bounded to (a symlinked parent would never clean up)
        runtime_parent = runtime_parent.resolve()
        for target, env in envs:
            if env is None:
                ledger.append(phase="resolve", state="failed(resolve)", returncode=1,
                              stderr_tail=f"unknown target: {target}", env=None, variant=target)
                continue
            if hooks.cancel.is_set():
                ledger.append(phase="stop", state="terminated", returncode=None, env=env,
                              stderr_tail="driver stop signal before this env started")
                break
            stop = fresh_cycle(env, hub, runtime_parent, campaign_dir, ledger, allowlist, hooks)
            if hooks.cancel.is_set():
                ledger.append(phase="stop", state="terminated", returncode=None, env=env,
                              stderr_tail="driver stop signal: campaign stopped after preserving evidence")
                break
            if stop:
                ledger.append(phase="pause", state="paused", returncode=None,
                              stderr_tail="campaign paused: unattributable change to a mandatory-hash target")
                break
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        try:
            lock.unlink()
        except OSError:
            pass
    return ledger.path


def fresh_report(ledger: Path) -> str:
    rows = [json.loads(ln) for ln in ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out = [f"fresh-root campaign report -- ledger: {ledger}"]
    terminal: dict[tuple, dict] = {}
    for r in rows:
        if r.get("kind") and r.get("variant") and r.get("state"):
            terminal[(r["env"], r["kind"], r["variant"])] = r
    counts: dict[str, int] = {}
    for (env, kind, variant), r in sorted(terminal.items()):
        counts[r["state"]] = counts.get(r["state"], 0) + 1
        out.append(f"  {env:<12} {kind:<9} {variant:<24} {r['state']}")
    guards = [r for r in rows if r.get("variant") == "*" and r.get("state") and not r["state"].startswith("passed")]
    for g in guards:
        out.append(f"  [{g['env']}] {g['phase']}: {g['state']}")
    for r in rows:
        if r.get("phase") == "post_cleanup":
            ev = r.get("evidence") or {}
            out.append(f"  [{r['env']}] runtime root absent: {ev.get('runtime_absent')} "
                       f"(free after cleanup {ev.get('free_gib_after_cleanup')} GiB, diagnostic)")
    out.append("  " + " / ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    return "\n".join(out)


def target_status(records: list[dict]) -> str:
    """Status of one target, strictly from its ledger records."""
    if not records:
        return "not_attempted"
    if any(r["phase"] == "skipped_gated" for r in records):
        return "skipped_gated"
    if any(r["phase"] == "skipped_disk" for r in records):
        return "skipped_disk"
    verifies = [r for r in records if r["phase"] == "verify"]
    if verifies:
        verdict = verifies[-1].get("verdict") or {}
        if verdict.get("pass") and verdict.get("degraded"):
            return "degraded"
        if verdict.get("pass"):
            return "verified"
    if records[-1]["phase"] == "awaiting_gpu_job":
        return "awaiting_gpu_job"
    if records[-1]["phase"] == "install" and records[-1]["returncode"] == 0:
        return "not_attempted"   # installed, verify not run yet (or cut off)
    return "failed"


def _last_line(text: str) -> str:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return lines[-1][:300] if lines else ""


_INSTALL_FOOTER = "install.sh: completed with one or more skipped/failed envs"
_ERROR_LINE_RE = re.compile(r"^(critical\b|error\b|fatal\b|E: |\w*(Error|Exception)\b|.*\bERROR\b|.*\bNo space left\b)",
                            re.IGNORECASE)


def _install_error_line(text: str) -> str:
    """The line of an install.sh stderr tail that names the failure. The tail
    ends with install.sh's closing hint (the same text for every failure), so
    its last line says nothing: take the last error line before that hint,
    else the last line before it."""
    lines = [ln.strip() for ln in (text or "").split(_INSTALL_FOOTER)[0].splitlines() if ln.strip()]
    if not lines:
        return _last_line(text)
    errors = [ln for ln in lines if _ERROR_LINE_RE.match(ln)]
    return (errors[-1] if errors else lines[-1])[:300]


def target_note(status: str, records: list[dict]) -> tuple[str, str | None]:
    """(short note, log path) for one target."""
    if not records:
        return "", None
    last = records[-1]
    log = last.get("stderr_log") or last.get("log")
    verdict = last.get("verdict") or {}
    if status == "skipped_gated":
        return "gated model and no Hugging Face token found (docs/agent/gated.md section 5)", None
    if status == "skipped_disk":
        return last.get("stderr_tail", ""), None
    if status == "awaiting_gpu_job":
        return "installed; verified by the GPU job (see `next`)", last.get("log")
    if status in ("verified", "degraded"):
        note = f"device={verdict.get('device')} energy_ev={verdict.get('energy_ev')}"
        if status == "degraded":
            note += f" reason={verdict.get('reason')}"
        d3 = verdict.get("d3")
        if isinstance(d3, dict) and d3.get("state") not in (None, "pass", "not_applicable"):
            note += f" d3={d3['state']} (report the model as 'ready, D3 unavailable')"
        return note, last.get("log")
    if status == "failed":
        if last["phase"] == "resolve":
            return last.get("stderr_tail", ""), None
        if last["phase"] == "install":
            return f"install.sh {last.get('env')} exit {last['returncode']}: {_install_error_line(last.get('stderr_tail'))}", log
        reason = verdict.get("reason") or _last_line(last.get("stderr_tail"))
        return f"setup_verify exit {last['returncode']}: {reason}", log
    return "", None


def _prefetch_state(plan: dict | None, env: str | None, records: list[dict]) -> str | None:
    """From <env prefix>/.omm_prefetch.json (written by install.sh): whether this
    target's weights are on disk for a GPU node without internet."""
    if not plan or not plan.get("home") or not env:
        return None
    verdict = next((r.get("verdict") for r in reversed(records) if r.get("verdict")), None) or {}
    try:
        data = json.loads((Path(plan["home"]) / "envs" / env / ".omm_prefetch.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    variants = data.get("variants") or {}
    row = variants.get(verdict.get("version") or "")
    if row is None and len(variants) == 1:
        row = next(iter(variants.values()))
    if not isinstance(row, dict) or "state" not in row:
        return None
    return f"{row['state']}: {row.get('detail', '')}".strip()


def summarize(ledger: Path, running: list[str] | None = None, done: bool = False,
              step: dict | None = None) -> dict:
    lines = [json.loads(ln) for ln in ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
    plan = next((ln for ln in lines if ln.get("phase") == "plan"), None)
    targets = plan["targets"] if plan else sorted({ln.get("target") for ln in lines if ln.get("target")})
    rows, counts, pending = {}, {}, []
    for target in targets:
        records = [ln for ln in lines if ln.get("target") == target]
        status = target_status(records)
        note, log = target_note(status, records)
        env = next((r.get("env") for r in records if r.get("env")), None)
        rows[target] = {"status": status, "env": env, "note": note, "log": log}
        offline = _prefetch_state(plan, env, records)
        if offline:
            rows[target]["offline_weights"] = offline
        counts[status] = counts.get(status, 0) + 1
        if status == "not_attempted":
            pending.append(target)
    run_dir = plan.get("run_dir") if plan else None
    return {"ledger": str(ledger), "run_dir": run_dir, "names": NAMES_NOTE,
            "provenance": str(Path(run_dir) / "provenance.json") if run_dir else None,
            "structure": plan.get("structure") if plan else None, "finished": done,
            "updated": utc_now(), "running": running or [], "pending": pending,
            "step": dict(step, since=utc_now()) if step else None,
            "next": next((ln.get("next") for ln in lines if ln.get("phase") == "gpu_job"), None),
            "counts": counts, "targets": rows}


def write_summary(ledger: Path, running: list[str] | None = None, done: bool = False,
                  step: dict | None = None) -> Path:
    summary = summarize(ledger, running, done, step)
    path = run_dir_for(ledger) / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _finished(ledger: Path) -> bool:
    try:
        saved = json.loads((run_dir_for(ledger) / "summary.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(saved.get("finished"))


def wait_for_finish(ledger: Path, timeout: float, poll: float = 5.0) -> str:
    """Block until the sweep finishes or `timeout` seconds pass; returns
    "finished" or "timeout". It does not return when one target finishes:
    nothing can be done about a row before the sweep ends, and in a 38-target
    run those early returns were more than half of the agent's polls (each one
    a model call that re-reads the whole conversation)."""
    deadline = time.monotonic() + timeout
    while True:
        if _finished(ledger):
            return "finished"
        left = deadline - time.monotonic()
        if left <= 0:
            return "timeout"
        time.sleep(min(poll, left))


def _progress(saved: dict) -> dict | None:
    """What the sweep is doing now, from summary.json's `step`: phase, env,
    minutes so far and the last line of its log, so nobody has to open the log
    to see that a long build is alive."""
    step = saved.get("step")
    if not step or saved.get("finished"):
        return None
    out = {"phase": step.get("phase"), "env": step.get("env"), "log": step.get("log")}
    try:
        since = datetime.fromisoformat(step["since"])
        out["minutes"] = round((datetime.now(timezone.utc) - since).total_seconds() / 60, 1)
    except (KeyError, TypeError, ValueError):
        pass
    try:
        with open(step["log"], "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - 4000))
            out["last_log_line"] = _last_line(fh.read().decode("utf-8", errors="replace"))[:160]
    except (KeyError, TypeError, OSError):
        pass
    return out


def report(ledger: Path) -> str:
    """Per-target table, then one JSON line with the counts (the last stdout line)."""
    summary_path = run_dir_for(ledger) / "summary.json"
    summary = summarize(ledger)
    finished, progress = False, None
    if summary_path.exists():
        try:
            saved = json.loads(summary_path.read_text(encoding="utf-8"))
            finished, summary["running"] = bool(saved.get("finished")), saved.get("running", [])
            progress = _progress(saved)
        except (OSError, json.JSONDecodeError):
            pass
    out = [f"setup_sweep report -- ledger: {ledger}"]
    for target, info in summary["targets"].items():
        status = "running" if target in summary["running"] and info["status"] == "not_attempted" else info["status"]
        detail = f"  {info['note']}" if info["note"] else ""
        out.append(f"  {target:<22} {status}{detail}")
        if info["status"] == "failed" and info["log"]:
            out.append(f"  {'':<22} log: {info['log']}")
    out.append("  " + " / ".join(f"{k}: {v}" for k, v in sorted(summary["counts"].items())))
    if summary.get("next"):
        out.append("  next: " + " ; then ".join(summary["next"]))
    out.append(json.dumps({"finished": finished, "next": summary.get("next"),
                           "counts": summary["counts"], "running": summary["running"],
                           "progress": progress, "pending": summary["pending"], "summary": str(summary_path), "ledger": str(ledger)}))
    return "\n".join(out)


class _JSONArgumentParser(argparse.ArgumentParser):
    """Usage errors as one JSON line on stdout (an agent reads stdout), the
    usage text on stderr, exit 2."""

    def error(self, message: str):  # noqa: D102
        self.print_usage(sys.stderr)
        print(json.dumps({"started": False, "error": message}))
        raise SystemExit(2)


def _fail(message: str, code: int = 2, **extra) -> int:
    print(json.dumps({"started": False, "finished": False, "error": message, **extra}))
    return code


def running_sweeps(proc_root: Path = Path("/proc")) -> list[int]:
    """pids of setup_sweep.py processes running a sweep (not `report`)."""
    me, out = os.getpid(), []
    for d in proc_root.glob("[0-9]*"):
        try:
            argv = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        words = [a.decode(errors="replace") for a in argv if a]
        if int(d.name) != me and any(w.endswith("setup_sweep.py") for w in words) and "report" not in words:
            out.append(int(d.name))
    return sorted(out)


def no_ledger_report(home: Path) -> dict:
    info: dict = {"finished": False, "started": False, "running_pids": running_sweeps()}
    last = home / ".sweep" / "last_start.json"
    if last.exists():
        try:
            rec = json.loads(last.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            rec = {}
        info["last_start"] = rec
        out = Path(rec.get("out", ""))
        if out.is_file() and not info["running_pids"]:
            lines = [ln for ln in out.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            info["last_start_output_tail"] = lines[-5:]
    info["note"] = ("a sweep is running but has not written its ledger yet; run report --wait again"
                    if info["running_pids"] else
                    "no sweep has started; launch one with: python3 scripts/setup_sweep.py start --targets A,B")
    return info


def start_detached(argv: list[str], home: Path, ledger: Path, wait_s: float = 60.0) -> int:
    """Launch the sweep (`argv` with mode `sweep`) in its own session, output
    to <run dir>/sweep.out, and return once its ledger exists."""
    run_dir = run_dir_for(ledger)
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / "sweep.out"
    cmd = [sys.executable, str(Path(__file__).resolve()), "sweep", *argv, "--ledger", str(ledger)]
    with out.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, cwd=str(home), stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    (home / ".sweep" / "last_start.json").write_text(json.dumps(
        {"pid": proc.pid, "ledger": str(ledger), "out": str(out), "command": cmd, "at": utc_now()}) + "\n")
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if ledger.exists() and ledger.stat().st_size > 0:
            print(json.dumps({"started": True, "pid": proc.pid, "ledger": str(ledger), "run_dir": str(run_dir),
                              "poll": "python3 scripts/setup_sweep.py report --wait"}))
            return 0
        if proc.poll() is not None:
            tail = [ln for ln in out.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            return _fail(tail[-1] if tail else f"the sweep exited with {proc.returncode} before starting",
                         code=1, output=str(out))
        time.sleep(0.2)
    # still alive and still starting: it is running, so never answer "nothing started"
    print(json.dumps({"started": True, "pending": True, "pid": proc.pid, "ledger": str(ledger),
                      "run_dir": str(run_dir), "poll": "python3 scripts/setup_sweep.py report --wait",
                      "note": "the sweep is starting slowly; do not start another one"}))
    return 0


def _names(values: list[str]) -> list[str]:
    """--targets / --exclude values: comma lists, space lists and repeats alike."""
    return [n.strip() for v in values for n in v.split(",") if n.strip()]


def main() -> int:
    ap = _JSONArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", nargs="?", default="sweep", choices=("start", "sweep", "report"),
                    help="start: validate, launch in the background and return (the agent's form); "
                         "sweep: run in the foreground; report: the summary")
    ap.add_argument("--targets", nargs="*", action="extend", default=[],
                    help="model names (families or versions), or all: comma- or space-separated, repeatable")
    ap.add_argument("--exclude", nargs="*", action="extend", default=[],
                    help="names to leave out (use with --targets all): comma- or space-separated, repeatable")
    ap.add_argument("--gpu-arch", default=None,
                    help="GPU architecture to install for (smNN); only when the sweep asked for it")
    ap.add_argument("--partition", default=None, help="SLURM partition of the GPU jobs (login nodes)")
    ap.add_argument("--account", default=None, help="SLURM account for the GPU verify job (login nodes)")
    ap.add_argument("--verify-only", action="store_true",
                    help="inside the GPU verify job the sweep wrote: verify without installing")
    ap.add_argument("--targets-file", default=None,
                    help="file of targets: roster JSON {\"variants\": [...]} or a JSON list, or one name per line")
    ap.add_argument("--structure", default=None,
                    help="structure file every verification runs on (passed to setup_verify.py --structure)")
    ap.add_argument("--ledger", default=None, help="ledger path (default: new for sweep, latest for report)")
    ap.add_argument("--wait", nargs="?", type=float, const=540.0, default=None, metavar="SECONDS",
                    help="report only: block until the sweep finishes or SECONDS pass "
                         "(default 540, below a 10-minute tool-call limit), then print the report")
    ap.add_argument("--install-cmd", default=None, help="TEST ONLY: replacement install command")
    ap.add_argument("--verify-cmd", default=None, help="TEST ONLY: replacement verify command")
    fr = ap.add_argument_group("fresh-root cycle (maintainer validation of the recipes; never needed to install models)")
    fr.add_argument("--fresh-root", action="store_true", help="one disposable runtime root per target env")
    fr.add_argument("--runtime-parent", default=None, help="default: <hub parent>/.omm_fresh")
    fr.add_argument("--campaign-id", default=None, help="default: UTC timestamp")
    fr.add_argument("--allowlist", default=None, help="default: .omc/state/omm-e2e-allowlist.json (see fresh_root.py)")
    fr.add_argument("--preflight", default=None, help="preflight JSON for per-env disk bands")
    fr.add_argument("--ft-dataset", default=None, help="dataset for ft_sweep.py (absent => finetune rows cannot pass)")
    fr.add_argument("--ft-audit", default=None, help="FT support audit JSON for this run")
    fr.add_argument("--seed-spec", default=None, help="JSON {dst_rel: src_abs} copied into the runtime (never symlinked)")
    fr.add_argument("--no-cleanup", action="store_true", help="keep the runtime root (cleanup row = retained)")
    fr.add_argument("--min-free-gib", type=float, default=10.0,
                    help="MEASURED free-space floor, GiB (2^30): checked before every phase and while children run")
    fr.add_argument("--start-reserve-gib", type=float, default=15.0,
                    help="margin above the preflight conservative peak (GiB) the measured free space must clear to start")
    fr.add_argument("--cold-cache-gib", type=float, default=None,
                    help="operator's CONSERVATIVE estimate (GiB) of the cold HOME caches, used ONLY when their "
                         "host measurement is partial (symlinked/unreadable); without it such a cycle is resource-blocked")
    fr.add_argument("--ft-download-gib", type=float, default=None,
                    help="operator's CONSERVATIVE estimate (GiB) for first-run fine-tune downloads of unknown size "
                         "(GRACE checkpoint, Allegro package); without it that fine-tune phase is resource-blocked")
    fr.add_argument("--peak-gib", type=float, default=None,
                    help="operator's CONSERVATIVE install/fine-tune peak (GiB) for an env the preflight JSON gives no "
                         "estimate for; without one such a cycle is resource-blocked (the floor is not a budget)")
    fr.add_argument("--df-poll-seconds", type=float, default=15.0, help="free-space re-measure interval while a child runs")
    fr.add_argument("--grace-seconds", type=float, default=20.0, help="SIGTERM -> SIGKILL grace for a stopped child group")
    fr.add_argument("--du-sample-seconds", type=float, default=30.0)
    fr.add_argument("--probe-python", default=None, help="interpreter for the isolation probe (default: this one)")
    fr.add_argument("--ft-cmd", default=None, help="TEST ONLY: replacement ft_sweep command")
    fr.add_argument("--ft-extra-args", default="", help="TEST ONLY: extra args appended to the ft_sweep command")
    fr.add_argument("--conda-cmd", default=None, help="TEST ONLY: replacement for `conda` in the routes check")
    fr.add_argument("--inventory-cmd", default=None, help="TEST ONLY: replacement for the conda/pip inventory tools")
    fr.add_argument("--proc-root", default="/proc", help="TEST ONLY: fake /proc for lock/concurrency checks")
    args = ap.parse_args()

    home = resolve_home()
    refuse_plugin_copy(home)
    if args.mode == "report":
        ledger = Path(args.ledger) if args.ledger else latest_ledger_path(home)
        if args.wait is not None and ledger is not None and not ledger.exists():
            deadline = time.monotonic() + args.wait
            while not ledger.exists() and time.monotonic() < deadline:
                time.sleep(5)
            if not ledger.exists():
                print(json.dumps({"finished": False, "started": False, "ledger": str(ledger),
                                  "note": "the GPU job has not started yet (check squeue); run report --wait again"}))
                return 0
        if ledger is None or not ledger.exists():
            if args.wait is not None and running_sweeps():
                deadline = time.monotonic() + args.wait
                while latest_ledger_path(home) is None and running_sweeps() and time.monotonic() < deadline:
                    time.sleep(2)
                ledger = latest_ledger_path(home)
            if ledger is None or not ledger.exists():
                print(json.dumps(no_ledger_report(home)))
                return 0
        first = next((ln for ln in ledger.read_text(encoding="utf-8").splitlines() if ln.strip()), "{}")
        is_campaign = "campaign_id" in json.loads(first)
        if args.wait is not None and not is_campaign:
            wait_for_finish(ledger, args.wait)
        print(fresh_report(ledger) if is_campaign else report(ledger))
        return 0

    targets = _names(args.targets)
    if args.targets_file:
        try:
            targets += read_targets_file(Path(args.targets_file))
        except (OSError, ValueError) as exc:
            return _fail(f"cannot read --targets-file: {exc}", code=1)
    targets = unique(expand_targets(targets, _names(args.exclude), home))
    if not targets:
        return _fail("no targets given (--targets A,B or --targets A B or --targets-file FILE)", code=1)
    unknown = [t for t in targets if find_env(t, home) is None]
    if unknown and not args.fresh_root:
        return _fail(f"unknown model name(s): {', '.join(unknown)}; list them with: python3 scripts/setup_survey.py --table",
                     unknown=unknown)
    structure = None
    if args.structure:
        structure = Path(args.structure).expanduser().resolve()
        if not structure.is_file():
            return _fail(f"--structure: no such file: {structure}", code=1)

    if args.fresh_root:
        campaign_id = args.campaign_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        hooks = FreshHooks(
            install_cmd=args.install_cmd.split() if args.install_cmd else None,
            verify_cmd=args.verify_cmd.split() if args.verify_cmd else None,
            ft_cmd=args.ft_cmd.split() if args.ft_cmd else None,
            ft_extra_args=args.ft_extra_args.split(),
            conda_cmd=args.conda_cmd.split() if args.conda_cmd else None,
            proc_root=Path(args.proc_root),
            seed_items=json.loads(Path(args.seed_spec).read_text(encoding="utf-8")) if args.seed_spec else {},
            preflight=json.loads(Path(args.preflight).read_text(encoding="utf-8")) if args.preflight else None,
            ft_dataset=Path(args.ft_dataset).resolve() if args.ft_dataset else None,
            ft_audit=Path(args.ft_audit).resolve() if args.ft_audit else None,
            cleanup=not args.no_cleanup,
            min_free_gib=args.min_free_gib,
            start_reserve_gib=args.start_reserve_gib,
            df_poll_seconds=args.df_poll_seconds,
            grace_seconds=args.grace_seconds,
            du_sample_seconds=args.du_sample_seconds,
            probe_python=args.probe_python,
            inventory_cmd=[args.inventory_cmd] if args.inventory_cmd else None,
            cold_cache_gib=args.cold_cache_gib,
            ft_download_gib=args.ft_download_gib,
            peak_gib=args.peak_gib,
        )
        runtime_parent = Path(args.runtime_parent) if args.runtime_parent else home.parent / ".omm_fresh"
        allowlist_path = Path(args.allowlist) if args.allowlist else fresh_root.default_allowlist_path(home)
        ledger = fresh_sweep(targets, home, runtime_parent, campaign_id, allowlist_path, hooks,
                             ledger_path=Path(args.ledger) if args.ledger else None)
        print(fresh_report(ledger))
        return 0

    gpu = None
    if not args.verify_only:
        gpu = cluster_arch.detect(args.partition, args.gpu_arch)
        if gpu["state"] == "invalid":
            print(json.dumps({"finished": False, "error": gpu["error"]}))
            return 2
        if gpu["state"] == "choice":
            # the one question the agent puts to the user; nothing has been installed
            print(json.dumps({"finished": False, "needs_answer": True, **gpu["question"],
                              "gpu_types": gpu.get("types", {})}))
            return 3
        if gpu["state"] in ("given", "single"):
            os.environ["OMM_INSTALL_ARCH"] = gpu["arch"]
    ledger = Path(args.ledger) if args.ledger else next_ledger_path(home)
    if args.mode == "start":
        argv = sys.argv[1:]
        argv.remove("start")
        return start_detached(argv, home, ledger)
    if gpu and gpu.get("gpu_job"):
        print(f"setup_sweep: login node (no GPU here, SLURM present): installing for {gpu.get('arch')}; "
              "models are verified by a GPU job this sweep writes", flush=True)
    print(f"setup_sweep: {len(targets)} target(s); ledger {ledger}; logs and summary.json in "
          f"{run_dir_for(ledger)}; poll with: python3 scripts/setup_sweep.py report --wait", flush=True)
    sweep(
        targets, home, ledger,
        args.install_cmd.split() if args.install_cmd else None,
        args.verify_cmd.split() if args.verify_cmd else None,
        structure=structure, gpu=gpu, account=args.account, verify_only=args.verify_only,
    )
    print(report(ledger))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
