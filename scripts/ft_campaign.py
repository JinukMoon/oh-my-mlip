#!/usr/bin/env python3
"""ft_campaign.py -- one command to fine-tune many models on one dataset and compare them.

  python3 scripts/ft_campaign.py --dataset <frames.extxyz> --models <A,B | all> --out DIR \
      [--test-frac 0.1] [--split-seed 0] [--epochs N | --gpu-hours-cap H]
  python3 scripts/ft_campaign.py report --out DIR [--wait [SECONDS]]

The only judgment left to the agent is the dataset file (convert raw data first
with scripts/ft_dataset.py) and the budget when the user gives none
(default: each family's own fine-tune recipe, unchanged).

In order, never stopping on one model's failure:
  1. one shared split of the extxyz frames (seeded shuffle; DIR/split/train.extxyz
     and test.extxyz, sha256 of each recorded): every model trains and is scored
     on the same frames;
  2. per model, one at a time:
     - zero-shot held-out E/F MAE (scripts/ft_verify.py --eval, no checkpoint);
     - scripts/ft_run.py <model> --dataset train.extxyz --out DIR/models/<model>
       [--epochs N] --seed <split seed>, stopped at --gpu-hours-cap when given
       (recorded; the newest checkpoint written by then is scored);
     - held-out E/F MAE of the fine-tuned checkpoint and its time per frame;
  3. DIR/results.md and DIR/results.csv: one row per model.

DIR/.campaign/status.json is rewritten after every step; the last stdout line
of a run and of `report` is one JSON object with `finished` and the counts.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import signal
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HOME = Path(os.environ.get("OH_MY_MLIP_HOME") or Path(__file__).resolve().parent.parent)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _campaign_lock as lockmod  # noqa: E402


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extxyz_frames(text: str) -> list[str]:
    """Split an (ext)xyz file into frame texts without ase: a count line, a
    comment line, then that many atom lines."""
    lines = text.splitlines(keepends=True)
    frames, i = [], 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i].split()[0])
        frames.append("".join(lines[i:i + n + 2]))
        i += n + 2
    return frames


def split_dataset(dataset: Path, out: Path, test_frac: float, seed: int) -> dict:
    if not 0 < test_frac < 1:
        raise ValueError(f"--test-frac must be between 0 and 1, got {test_frac}")
    frames = extxyz_frames(dataset.read_text(encoding="utf-8"))
    if len(frames) < 2:
        raise ValueError(f"{dataset} holds {len(frames)} frame(s); a train/test split needs at least 2")
    order = list(range(len(frames)))
    random.Random(seed).shuffle(order)
    n_test = min(len(frames) - 1, max(1, round(len(frames) * test_frac)))
    test_idx = sorted(order[:n_test])
    train_idx = sorted(order[n_test:])
    d = out / "split"
    d.mkdir(parents=True, exist_ok=True)
    (d / "train.extxyz").write_text("".join(frames[i] for i in train_idx), encoding="utf-8")
    (d / "test.extxyz").write_text("".join(frames[i] for i in test_idx), encoding="utf-8")
    return {"source": str(dataset), "source_sha256": sha256(dataset), "frames": len(frames),
            "test_frac": test_frac, "seed": seed, "n_train": len(train_idx), "n_test": len(test_idx),
            "train": str(d / "train.extxyz"), "train_sha256": sha256(d / "train.extxyz"),
            "test": str(d / "test.extxyz"), "test_sha256": sha256(d / "test.extxyz"),
            "test_indices": test_idx}


def builder_families(home: Path | None = None) -> list[str]:
    """Families with a fine-tune builder: the keys of ft_run.BUILDERS, read by
    parsing ft_run.py (importing it loads the registry)."""
    tree = ast.parse(((home or HOME) / "scripts" / "ft_run.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "BUILDERS" for t in node.targets):
            return [k.value for k in node.value.keys if isinstance(k, ast.Constant)]
    return []


def finetune_eligible(home: Path | None = None) -> list[str]:
    """`--models all`: every version whose family has a fine-tune builder and whose
    `finetune` block says runnable_as_installed, in registry order. Blocked versions
    (UMA, ORB, MACE-MH-1, ...) and families without a builder are not attempted."""
    home = home or HOME
    builders = set(builder_families(home))
    reg = json.loads((home / "models.json").read_text(encoding="utf-8"))
    return [version for family, spec in reg.items() if not family.startswith("_") and family in builders
            for version, vspec in (spec.get("versions") or {}).items()
            if ((vspec or {}).get("finetune") or {}).get("runnable_as_installed") is True]


def run_logged(cmd: list[str], log: Path, cwd: Path, timeout: float | None = None) -> tuple[int, bool]:
    """(returncode, stopped_at_cap). The child runs in its own session so a
    budget stop ends the whole trainer process group."""
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=fh, stderr=subprocess.STDOUT, text=True,
                                start_new_session=True)
        try:
            return proc.wait(timeout=timeout), False
        except subprocess.TimeoutExpired:
            stop_group(proc)
            return proc.returncode, True


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # members that exited but are not yet reaped do not count
    for d in Path("/proc").glob("[0-9]*"):
        try:
            fields = (d / "stat").read_text().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if int(fields[2]) == pgid and fields[0] != "Z":
            return True
    return False


def stop_group(proc: subprocess.Popen, grace: float = 60.0) -> None:
    """SIGTERM the whole process group, wait until EVERY member is gone (not only
    the leader), SIGKILL whatever is left at the grace deadline, reap the child."""
    pgid = proc.pid
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        proc.poll()
        if not _group_alive(pgid):
            break
        time.sleep(0.5)
    else:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait()


def last_json(log: Path) -> dict | None:
    for line in reversed(log.read_text(encoding="utf-8", errors="replace").splitlines()):
        if line.strip().startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


# Families whose recipe sets no training length at all (deepmd-kit requires numb_steps
# and has no default). Under --gpu-hours-cap a short probe run measures seconds per
# step (deepmd's own "average training time: X s/batch" line) and the real run gets
# the step count that fits the rest of the cap, so its exponential lr decay runs to
# the end inside the cap (deepmd shrinks decay_steps itself when it exceeds numb_steps,
# dpmodel/utils/learning_rate.py). Without a measured rate the step count falls back to
# one no run reaches and the cap stops it. Recorded per row as train.length.
CAP_LENGTH = {"DeePMD": ["--max-steps", "1000000"], "DPA4": ["--max-steps", "1000000"],
              "DPA41": ["--max-steps", "1000000"]}
PROBE_STEPS = 30
CAP_FILL = 0.85    # share of the remaining cap the sized run plans to use (eval, saving)
_RATE_RE = re.compile(r"average training time:\s*([0-9.eE+-]+)\s*s/batch")


class Campaign:
    def __init__(self, out: Path, home: Path = HOME, python: str = sys.executable):
        self.out, self.home, self.python = out, home, python
        self.dir = out / ".campaign"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state: dict = {"finished": False, "started": utc_now(), "driver_pid": os.getpid(), "models": {}}

    def save(self) -> None:
        counts: dict[str, int] = {}
        for row in self.state["models"].values():
            counts[row["status"]] = counts.get(row["status"], 0) + 1
        self.state.update(updated=utc_now(), counts=counts)
        lockmod.write_json_atomic(self.dir / "status.json", self.state)

    def evaluate(self, model: str, ckpt: Path | None, tag: str) -> dict:
        cmd = [self.python, str(self.home / "scripts" / "ft_verify.py"), *([str(ckpt)] if ckpt else []),
               "--model", model, "--eval", self.state["split"]["test"], "--device", "cuda"]
        log = self.dir / f"eval_{tag}_{model}.log"
        run_logged(cmd, log, self.out)
        return last_json(log) or {"ok": False, "reason": f"no result (see {log})"}

    def finetune(self, model: str, epochs: int | None, cap_h: float | None, seed: int,
                 extra: list[str] | None = None) -> dict:
        from ft_sweep import family_checkpoint_globs, find_checkpoint
        out = self.out / "models" / model
        try:
            from oh_my_mlip import registry
            spec = registry.resolve(model)
            family, version = spec["model"], spec["version"]
        except Exception:  # noqa: BLE001 - the row still records the training outcome
            family, version = model, model
        extra = list(extra or [])
        cmd = [self.python, str(self.home / "scripts" / "ft_run.py"), model, "--dataset",
               self.state["split"]["train"], "--out", str(out), "--seed", str(seed),
               # every model gets the split seed; where a framework seeds only its data
               # split (NequIP, Allegro) ft_run records that scope instead of exiting 5
               "--allow-partial-seed"]
        length_note = None
        timeout = cap_h * 3600 if cap_h else None
        if epochs:
            cmd += ["--epochs", str(epochs)]
        elif cap_h and family in CAP_LENGTH and not {"--epochs", "--max-steps"} & set(extra):
            sized = self.steps_in_cap(model, cmd, extra, out, cap_h * 3600)
            if sized:
                cmd += ["--max-steps", str(sized["steps"])]
                timeout = sized["remaining_s"]
                length_note = (f"--max-steps {sized['steps']} (sized to the cap: {sized['s_per_step']:.4g} s/step "
                               f"measured in a {PROBE_STEPS}-step probe of {sized['probe_s']:.0f} s, "
                               f"{CAP_FILL:.0%} of the remaining {sized['remaining_s']:.0f} s)")
            else:
                cmd += CAP_LENGTH[family]
                length_note = (f"{' '.join(CAP_LENGTH[family])} (no step rate measured; "
                               "the recipe sets no training length; the cap stops it)")
        cmd += extra
        log = self.dir / f"train_{model}.log"
        t0 = time.time()
        rc, capped = run_logged(cmd, log, self.out, timeout=timeout)
        seconds = round(time.time() - t0, 1)
        globs = family_checkpoint_globs(self.home)["globs"]
        ckpt = find_checkpoint(out, family, version, not_before=t0, globs=globs)
        row = {"returncode": rc, "stopped_at_cap": capped, "train_seconds": seconds, "log": str(log),
               "ckpt": str(ckpt) if ckpt else None, "args": extra, "length": length_note}
        export = out / f"export_after_stop_{version}.sh"
        if capped and not ckpt and export.is_file():
            # the trainer writes its loadable model only at the end: export the newest
            # periodic checkpoint the way the finished run would (ft_run.export_after_stop_argv)
            elog = self.dir / f"export_{model}.log"
            erc, _ = run_logged(["sh", str(export)], elog, out, timeout=3600)
            ckpt = find_checkpoint(out, family, version, not_before=t0, globs=globs)
            row.update(ckpt=str(ckpt) if ckpt else None,
                       exported_after_stop={"script": str(export), "returncode": erc, "log": str(elog)})
        return row

    def steps_in_cap(self, model: str, base_cmd: list[str], extra: list[str], out: Path,
                     cap_s: float) -> dict | None:
        """A PROBE_STEPS-step run in its own folder (charged to the cap); its measured
        s/step sizes the real run to CAP_FILL of what is left. None when no rate shows."""
        probe_out = out.parent / f"{out.name}.steps_probe"
        cmd = list(base_cmd)
        cmd[cmd.index("--out") + 1] = str(probe_out)
        cmd += ["--max-steps", str(PROBE_STEPS)] + extra
        log = self.dir / f"steps_probe_{model}.log"
        t0 = time.time()
        rc, _ = run_logged(cmd, log, self.out, timeout=cap_s / 2)
        probe_s = time.time() - t0
        rates = _RATE_RE.findall(log.read_text(encoding="utf-8", errors="replace")) if log.is_file() else []
        if rc != 0 or not rates or float(rates[-1]) <= 0:
            return None
        rate = float(rates[-1])
        remaining = cap_s - probe_s
        startup = max(0.0, probe_s - PROBE_STEPS * rate)
        steps = int(CAP_FILL * (remaining - startup) / rate)
        if steps < PROBE_STEPS:
            return None
        return {"steps": steps, "s_per_step": rate, "probe_s": probe_s, "remaining_s": remaining,
                "probe_log": str(log)}

    def write_tables(self) -> None:
        head = ["model", "status", "E MAE zero-shot (meV/atom)", "F MAE zero-shot (meV/A)",
                "E MAE fine-tuned (meV/atom)", "F MAE fine-tuned (meV/A)", "train time (s)",
                "stopped at cap", "s/frame fine-tuned"]
        rows = []
        for name, r in self.state["models"].items():
            z, f, t = r.get("zero_shot") or {}, r.get("fine_tuned") or {}, r.get("train") or {}
            fmt = lambda v: "" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))  # noqa: E731
            rows.append([name, r["status"], fmt(z.get("energy_mae_mev_per_atom")), fmt(z.get("force_mae_mev_per_a")),
                         fmt(f.get("energy_mae_mev_per_atom")), fmt(f.get("force_mae_mev_per_a")),
                         fmt(t.get("train_seconds")), fmt(t.get("stopped_at_cap")), fmt(f.get("seconds_per_frame"))])
        md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]
        sp = self.state["split"]
        md.append(f"\nSplit: {sp['n_train']} train / {sp['n_test']} test frames of {sp['source']} "
                  f"(seed {sp['seed']}; test sha256 {sp['test_sha256'][:12]}).")
        (self.out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        (self.out / "results.csv").write_text("\n".join(",".join(r) for r in [head] + rows) + "\n", encoding="utf-8")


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


def _last_line(log) -> str:
    """The last non-empty line of a log, which for a crash is the exception."""
    try:
        lines = [ln.strip() for ln in Path(log).read_text(encoding="utf-8", errors="replace").splitlines()]
    except (OSError, TypeError):
        return ""
    return next((ln for ln in reversed(lines) if ln), "")[-300:]


def row_status(row: dict) -> tuple[str, str]:
    """ok only when every stage did its part: zero-shot scored, training ended
    normally or at the budget cap, a checkpoint found, and that checkpoint scored."""
    train, z, f = row.get("train") or {}, row.get("zero_shot") or {}, row.get("fine_tuned") or {}
    if train.get("returncode") not in (0, None) and not train.get("stopped_at_cap"):
        tail = _last_line(train.get("log"))
        return "failed", f"ft_run exited {train['returncode']}" + (f": {tail}" if tail else "") + \
            f"; see {train.get('log')}"
    if not train.get("ckpt"):
        return "failed", "no checkpoint" + (f"; see {train['log']}" if train.get("log") else "")
    if not f.get("ok"):
        return "failed", "fine-tuned evaluation: " + str(f.get("reason", ""))[-300:]
    if not z.get("ok"):
        return "failed", "zero-shot evaluation: " + str(z.get("reason", ""))[-300:]
    return "ok", "stopped at the budget cap" if train.get("stopped_at_cap") else ""


def final_line(state: dict, out: Path) -> str:
    return json.dumps({"finished": state.get("finished", False), "error": state.get("error"),
                       "counts": state.get("counts", {}),
                       "results": str(out / "results.md") if state.get("finished") else None,
                       "status": str(out / ".campaign" / "status.json")})


def _key(path: Path) -> tuple:
    try:
        s = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return (None,)
    return tuple(sorted((k, v.get("status")) for k, v in s.get("models", {}).items())), bool(s.get("finished"))


def report(out: Path, wait: float | None) -> int:
    status = out / ".campaign" / "status.json"
    if wait is not None:
        deadline = time.monotonic() + wait
        while not status.exists() and time.monotonic() < deadline:
            time.sleep(5)
        start = _key(status)
        while start[-1] is not True and time.monotonic() < deadline:
            time.sleep(min(5.0, max(0.0, deadline - time.monotonic())))
            if _key(status) != start:
                break
    if not status.exists():
        print(json.dumps({"finished": False, "started": False, "status": str(status)}))
        return 0
    state = json.loads(status.read_text(encoding="utf-8"))
    if not state.get("finished") and not _alive(state.get("driver_pid")):
        state.update(finished=True, error="the campaign driver is no longer running; see .campaign/*.log")
    for name, row in state.get("models", {}).items():
        print(f"  {name:<24} {row['status']}" + (f"  {row.get('note')}" if row.get("note") else ""))
    print(final_line(state, out))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", nargs="?", default="run", choices=("run", "report"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", help="extxyz frames with reference energy and forces")
    ap.add_argument("--models", help="comma-separated families or versions, or all (every version marked "
                    "runnable_as_installed whose family has a fine-tune builder)")
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--split-seed", type=int, default=0)
    budget = ap.add_mutually_exclusive_group()
    budget.add_argument("--epochs", type=int, default=None, help="the same epoch count for every model")
    budget.add_argument("--gpu-hours-cap", type=float, default=None, help="the same training wall-time cap per model")
    ap.add_argument("--ft-args", action="append", default=[], metavar="MODEL=ARGS",
                    help="extra ft_run.py arguments for one model, e.g. 'TACE-OAM-L=--batch-size 4' (repeatable); "
                         "for settings a recipe leaves without a value (TACE batch size, DPA4 --lr)")
    ap.add_argument("--wait", nargs="?", type=float, const=540.0, default=None, metavar="SECONDS")
    args = ap.parse_args(argv)
    ft_args: dict[str, list[str]] = {}
    for item in args.ft_args:
        name, sep, rest = item.partition("=")
        if not sep or not name.strip():
            print(f"--ft-args needs MODEL=ARGS, got {item!r}", file=sys.stderr)
            return 2
        ft_args.setdefault(name.strip(), []).extend(shlex.split(rest))
    out = Path(args.out).expanduser().resolve()
    if args.mode == "report":
        return report(out, args.wait)
    if not args.dataset or not args.models:
        print("need --dataset and --models", file=sys.stderr)
        return 2
    dataset = Path(args.dataset).expanduser().resolve()
    if dataset.suffix not in (".xyz", ".extxyz"):
        print("--dataset must be extxyz; convert it first with scripts/ft_dataset.py", file=sys.stderr)
        return 2
    models = finetune_eligible() if args.models.lower() == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    out.mkdir(parents=True, exist_ok=True)
    try:
        lock = lockmod.acquire(out / ".campaign")
    except lockmod.Busy:
        print(json.dumps({"started": False, "error": f"another campaign is running in {out}"}))
        return 2
    try:
        split = split_dataset(dataset, out, args.test_frac, args.split_seed)
    except ValueError as exc:
        print(json.dumps({"started": False, "error": str(exc)}))
        return 2
    camp = Campaign(out)
    camp.state.update(split=split,
                      ft_args=ft_args,
                      budget={"epochs": args.epochs, "gpu_hours_cap": args.gpu_hours_cap,
                              "default": "each family's own fine-tune recipe" if not (args.epochs or args.gpu_hours_cap) else None})
    for m in models:
        camp.state["models"][m] = {"status": "not_attempted"}
    camp.save()
    print(f"ft_campaign: {len(models)} model(s); poll with: python3 scripts/ft_campaign.py report --out {out} --wait",
          flush=True)
    try:
        for m in models:
            row = camp.state["models"][m]
            row["status"] = "running"
            camp.save()
            row["zero_shot"] = camp.evaluate(m, None, "zero_shot")
            row["train"] = camp.finetune(m, args.epochs, args.gpu_hours_cap, args.split_seed, ft_args.get(m))
            if row["train"]["ckpt"]:
                row["fine_tuned"] = camp.evaluate(m, Path(row["train"]["ckpt"]), "fine_tuned")
            row["status"], row["note"] = row_status(row)
            camp.save()
            camp.write_tables()
    except Exception as exc:  # noqa: BLE001 - published as a terminal state, never a silent stop
        camp.state["error"] = f"{type(exc).__name__}: {exc}"
    camp.state["finished"] = True
    camp.save()
    camp.write_tables()
    lock.close()
    print(final_line(camp.state, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
