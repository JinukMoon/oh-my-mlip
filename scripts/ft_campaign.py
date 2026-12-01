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
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HOME = Path(os.environ.get("OH_MY_MLIP_HOME") or Path(__file__).resolve().parent.parent)
sys.path.insert(0, str(Path(__file__).resolve().parent))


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
    frames = extxyz_frames(dataset.read_text(encoding="utf-8"))
    order = list(range(len(frames)))
    random.Random(seed).shuffle(order)
    n_test = max(1, round(len(frames) * test_frac))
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


def run_logged(cmd: list[str], log: Path, cwd: Path, timeout: float | None = None) -> tuple[int, bool]:
    """(returncode, stopped_at_cap). The child runs in its own session so a
    budget stop ends the whole trainer process group."""
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=fh, stderr=subprocess.STDOUT, text=True,
                                start_new_session=True)
        try:
            return proc.wait(timeout=timeout), False
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            return proc.returncode, True


def last_json(log: Path) -> dict | None:
    for line in reversed(log.read_text(encoding="utf-8", errors="replace").splitlines()):
        if line.strip().startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


class Campaign:
    def __init__(self, out: Path, home: Path = HOME, python: str = sys.executable):
        self.out, self.home, self.python = out, home, python
        self.dir = out / ".campaign"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state: dict = {"finished": False, "started": utc_now(), "models": {}}

    def save(self) -> None:
        counts: dict[str, int] = {}
        for row in self.state["models"].values():
            counts[row["status"]] = counts.get(row["status"], 0) + 1
        self.state.update(updated=utc_now(), counts=counts)
        tmp = self.dir / "status.json.tmp"
        tmp.write_text(json.dumps(self.state, indent=1) + "\n", encoding="utf-8")
        tmp.replace(self.dir / "status.json")

    def evaluate(self, model: str, ckpt: Path | None, tag: str) -> dict:
        cmd = [self.python, str(self.home / "scripts" / "ft_verify.py"), *([str(ckpt)] if ckpt else []),
               "--model", model, "--eval", self.state["split"]["test"], "--device", "cuda"]
        log = self.dir / f"eval_{tag}_{model}.log"
        run_logged(cmd, log, self.out)
        return last_json(log) or {"ok": False, "reason": f"no result (see {log})"}

    def finetune(self, model: str, epochs: int | None, cap_h: float | None, seed: int) -> dict:
        from ft_sweep import family_checkpoint_globs, find_checkpoint
        out = self.out / "models" / model
        cmd = [self.python, str(self.home / "scripts" / "ft_run.py"), model, "--dataset",
               self.state["split"]["train"], "--out", str(out), "--seed", str(seed)]
        if epochs:
            cmd += ["--epochs", str(epochs)]
        log = self.dir / f"train_{model}.log"
        t0 = time.time()
        rc, capped = run_logged(cmd, log, self.out, timeout=cap_h * 3600 if cap_h else None)
        seconds = round(time.time() - t0, 1)
        try:
            from oh_my_mlip import registry
            spec = registry.resolve(model)
            family, version = spec["model"], spec["version"]
        except Exception:  # noqa: BLE001 - the row still records the training outcome
            family, version = model, model
        ckpt = find_checkpoint(out, family, version, not_before=t0,
                               globs=family_checkpoint_globs(self.home)["globs"])
        return {"returncode": rc, "stopped_at_cap": capped, "train_seconds": seconds, "log": str(log),
                "ckpt": str(ckpt) if ckpt else None}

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


def final_line(state: dict, out: Path) -> str:
    return json.dumps({"finished": state.get("finished", False), "counts": state.get("counts", {}),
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
    for name, row in state.get("models", {}).items():
        print(f"  {name:<24} {row['status']}" + (f"  {row.get('note')}" if row.get("note") else ""))
    print(final_line(state, out))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", nargs="?", default="run", choices=("run", "report"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", help="extxyz frames with reference energy and forces")
    ap.add_argument("--models", help="comma-separated families or versions, or all (every family with a builder)")
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--split-seed", type=int, default=0)
    budget = ap.add_mutually_exclusive_group()
    budget.add_argument("--epochs", type=int, default=None, help="the same epoch count for every model")
    budget.add_argument("--gpu-hours-cap", type=float, default=None, help="the same training wall-time cap per model")
    ap.add_argument("--wait", nargs="?", type=float, const=540.0, default=None, metavar="SECONDS")
    args = ap.parse_args(argv)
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
    models = builder_families() if args.models.lower() == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    out.mkdir(parents=True, exist_ok=True)
    camp = Campaign(out)
    camp.state.update(split=split_dataset(dataset, out, args.test_frac, args.split_seed),
                      budget={"epochs": args.epochs, "gpu_hours_cap": args.gpu_hours_cap,
                              "default": "each family's own fine-tune recipe" if not (args.epochs or args.gpu_hours_cap) else None})
    for m in models:
        camp.state["models"][m] = {"status": "not_attempted"}
    camp.save()
    print(f"ft_campaign: {len(models)} model(s); poll with: python3 scripts/ft_campaign.py report --out {out} --wait",
          flush=True)
    for m in models:
        row = camp.state["models"][m]
        row["status"] = "running"
        camp.save()
        row["zero_shot"] = camp.evaluate(m, None, "zero_shot")
        row["train"] = camp.finetune(m, args.epochs, args.gpu_hours_cap, args.split_seed)
        if row["train"]["ckpt"]:
            row["fine_tuned"] = camp.evaluate(m, Path(row["train"]["ckpt"]), "fine_tuned")
        ok = bool(row["train"]["ckpt"]) and (row.get("fine_tuned") or {}).get("ok")
        row["status"] = "ok" if ok else "failed"
        if not ok:
            row["note"] = ("no checkpoint" if not row["train"]["ckpt"]
                           else (row.get("fine_tuned") or {}).get("reason", "")[-300:])
        camp.save()
        camp.write_tables()
    camp.state["finished"] = True
    camp.save()
    camp.write_tables()
    print(final_line(camp.state, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
