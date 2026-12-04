#!/usr/bin/env python3
"""run_evals.py -- run a skill's eval tasks in two arms and write BENCHMARK.md.

Needs a GPU and an LLM login, so it is a local (or manually dispatched) tool,
never part of the GPU-free CI. CI only checks the task file and the grader.

  python3 evals/run_evals.py --skill setup --root /scratch/omm-evals [--attempts 3] \
      [--tasks install-one,theory-no-install] [--arms with_plugin,without_plugin] \
      [--model sonnet] [--hub-ref HEAD] [--auth env|copy-local] [--keep]
  python3 evals/run_evals.py --skill setup --root <root> --report-only

For every task x arm x attempt the runner:

  1. makes an isolated HOME under <root>/<task>/<arm>/<k>/home with a fresh
     `git clone` of this repo at --hub-ref as $OH_MY_MLIP_HOME
     (home/.oh-my-mlip; no env_map.local.json, so no host env is adopted).
     Both arms get the same HOME, the same hub and the same prompt;
  2. runs `claude -p <prompt> --output-format stream-json --verbose
     --dangerously-skip-permissions --model <m> --max-turns <n>` from an empty
     work dir. The with_plugin arm adds `--plugin-dir <hub>` (the repo is the
     plugin); the without_plugin arm gets no plugin;
  3. after the session, for every expected target, runs
     `scripts/setup_verify.py <target> --json --no-local-record` in that hub
     (the grader's ground truth, independent of what the agent reported);
  4. grades with evals/grader.py and writes result.json;
  5. deletes the attempt's conda envs and weights unless --keep.

Auth: `--auth env` (default) passes ANTHROPIC_API_KEY or
CLAUDE_CODE_OAUTH_TOKEN through. `--auth copy-local` copies the local
~/.claude/.credentials.json into each isolated HOME (local use only; the
copies are deleted with the attempt unless --keep).

Results: <root>/results.jsonl (one row per attempt) and
evals/<skill>/BENCHMARK.md (per task and arm: success rate, mean tool calls,
mean tokens, mean wall time, plus per-check pass rates).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

EVALS = Path(__file__).resolve().parent
REPO = EVALS.parent
sys.path.insert(0, str(EVALS))
import grader  # noqa: E402

ARMS = ("with_plugin", "without_plugin")


def load_suite(skill: str) -> tuple[dict, dict]:
    tasks = json.loads((EVALS / skill / "evals.json").read_text())
    config = json.loads((EVALS / skill / "config.json").read_text())
    return tasks, config


def host_conda() -> str | None:
    """The host's conda (or mamba) executable, handed to the isolated HOME as CONDA_EXE."""
    for cand in (os.environ.get("MAMBA_EXE"), os.environ.get("CONDA_EXE"), shutil.which("mamba"),
                 shutil.which("conda"), str(Path.home() / "miniforge3" / "bin" / "conda"),
                 str(Path.home() / "miniconda3" / "bin" / "conda")):
        if cand and os.access(cand, os.X_OK):
            return cand
    return None


def isolated_env(home: Path, hub: Path, auth: str) -> dict:
    keep = ("PATH", "LANG", "LC_ALL", "TERM", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH",
            "CONDA_EXE", "MAMBA_EXE", "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    conda = host_conda()
    if conda:  # install.sh looks under $HOME for conda; the isolated HOME has none of its own
        env["CONDA_EXE"] = conda
    env.update(HOME=str(home), OH_MY_MLIP_HOME=str(hub), USER=os.environ.get("USER", "eval"),
               XDG_CACHE_HOME=str(home / ".cache"), XDG_CONFIG_HOME=str(home / ".config"))
    if auth == "env":
        for k in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"):
            if os.environ.get(k):
                env[k] = os.environ[k]
    return env


def prepare_home(attempt: Path, hub_ref: str, auth: str) -> tuple[Path, Path, Path]:
    home = attempt / "home"
    work = home / "work"
    hub = home / ".oh-my-mlip"
    work.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--quiet", "--no-hardlinks", str(REPO), str(hub)], check=True)
    subprocess.run(["git", "-C", str(hub), "checkout", "--quiet", hub_ref], check=True)
    if auth == "copy-local":
        src = Path.home() / ".claude" / ".credentials.json"
        if not src.exists():
            raise SystemExit("--auth copy-local: ~/.claude/.credentials.json not found")
        (home / ".claude").mkdir(exist_ok=True)
        shutil.copy2(src, home / ".claude" / ".credentials.json")
        os.chmod(home / ".claude" / ".credentials.json", 0o600)
    return home, work, hub


def run_agent(task: dict, arm: str, cfg: dict, home: Path, work: Path, hub: Path, env: dict,
              attempt: Path) -> dict:
    cmd = ["claude", "-p", task["prompt"], "--output-format", "stream-json", "--verbose",
           "--dangerously-skip-permissions", "--model", cfg["model"],
           "--max-turns", str(cfg.get("max_turns", 80))]
    if arm == "with_plugin":
        cmd += ["--plugin-dir", str(hub)]
    t0 = time.monotonic()
    with (attempt / "transcript.jsonl").open("w") as out, (attempt / "agent.stderr").open("w") as err:
        try:
            proc = subprocess.run(cmd, cwd=str(work), env=env, stdout=out, stderr=err,
                                  stdin=subprocess.DEVNULL, timeout=task.get("timeout_s", 3600))
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    return {"agent_rc": rc, "wall_s": round(time.monotonic() - t0, 1)}


def post_verify(task: dict, hub: Path, env: dict, attempt: Path) -> None:
    out_dir = attempt / "post_verify"
    out_dir.mkdir(exist_ok=True)
    for target in (task.get("expect") or {}).get("targets") or []:
        cmd = f'source env.sh >/dev/null 2>&1; python3 scripts/setup_verify.py "{target}" --json --no-local-record'
        try:
            proc = subprocess.run(["bash", "-c", cmd], cwd=str(hub), env=env, capture_output=True,
                                  text=True, timeout=1800)
            text = proc.stdout
        except subprocess.TimeoutExpired:
            text = json.dumps({"pass": False, "reason": "post-verify timed out"})
        (out_dir / f"{target}.json").write_text(text)


def cleanup(home: Path) -> None:
    hub = home / ".oh-my-mlip"
    for sub in ("envs", "models"):
        d = hub / sub
        if d.is_dir():
            for child in d.iterdir():
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child, ignore_errors=True)
    shutil.rmtree(home / ".cache", ignore_errors=True)
    shutil.rmtree(home / ".claude", ignore_errors=True)


def run_one(task: dict, arm: str, k: int, cfg: dict, args) -> dict:
    attempt = args.root / task["id"] / arm / str(k)
    if attempt.exists():
        shutil.rmtree(attempt)
    attempt.mkdir(parents=True)
    home, work, hub = prepare_home(attempt, args.hub_ref, args.auth)
    env = isolated_env(home, hub, args.auth)
    meta = run_agent(task, arm, cfg, home, work, hub, env, attempt)
    post_verify(task, hub, env, attempt)
    result = grader.grade(attempt, task)
    result.update(arm=arm, attempt=k, model=cfg["model"], agent=cfg.get("agent", "claude-code"),
                  hub_ref=subprocess.run(["git", "-C", str(hub), "rev-parse", "--short", "HEAD"],
                                         capture_output=True, text=True).stdout.strip(),
                  finished_utc=_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **meta)
    (attempt / "result.json").write_text(json.dumps(result, indent=1))
    if not args.keep:
        cleanup(home)
    return result


def _mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return statistics.mean(xs) if xs else None


def _fmt(x, nd=0):
    return "-" if x is None else (f"{x:.{nd}f}" if nd else f"{x:,.0f}")


def benchmark_md(skill: str, rows: list[dict], tasks: dict) -> str:
    rows = [r for r in rows if r.get("task") in tasks]
    lines = [f"# Skill evals: {skill}", "",
             "Generated by `evals/run_evals.py`; do not edit by hand. Each task runs in two arms from the same "
             "isolated HOME and fresh hub clone: **with_plugin** (`claude --plugin-dir <hub>`) and "
             "**without_plugin**. Success is judged by `evals/grader.py` from artifacts: an independent "
             "`setup_verify.py` after the session (energy and forces on the GPU) and the command trace.", ""]
    if not rows:
        lines += ["No runs recorded yet.", ""]
        return "\n".join(lines)
    models = sorted({r.get("model", "?") for r in rows})
    refs = sorted({r.get("hub_ref", "?") for r in rows})
    dates = sorted(r.get("finished_utc", "") for r in rows)
    lines += [f"Agent: Claude Code, model {', '.join(models)}; hub {', '.join(refs)}; runs {dates[0][:10]} to {dates[-1][:10]}.", "",
              "| Task | Kind | Arm | n | Success | Tool calls | Tokens | Wall (min) |",
              "|---|---|---|---|---|---|---|---|"]
    overall: dict[str, list[bool]] = {}
    for tid, task in tasks.items():
        for arm in ARMS:
            rs = [r for r in rows if r["task"] == tid and r["arm"] == arm]
            if not rs:
                continue
            ok = sum(1 for r in rs if r["success"])
            overall.setdefault(arm, []).extend(r["success"] for r in rs)
            wall = _mean([r.get("wall_s") for r in rs])
            lines.append(f"| {tid} | {task.get('kind')} | {arm} | {len(rs)} | {ok}/{len(rs)} | "
                         f"{_fmt(_mean([r['tool_calls'] for r in rs]), 1)} | {_fmt(_mean([r['tokens'] for r in rs]))} | "
                         f"{_fmt(wall / 60 if wall else None, 1)} |")
    lines += ["", "| Arm | Success (all tasks) |", "|---|---|"]
    for arm, oks in overall.items():
        lines.append(f"| {arm} | {sum(oks)}/{len(oks)} ({100 * sum(oks) / len(oks):.0f} %) |")
    lines += ["", "Per-check pass rate, over the attempts whose task gates on that check:", "",
              "| Arm | " + " | ".join(grader.CHECKS) + " |", "|---|" + "---|" * len(grader.CHECKS)]
    for arm in ARMS:
        rs = [r for r in rows if r["arm"] == arm]
        if rs:
            cells = []
            for c in grader.CHECKS:
                gated = [r for r in rs if c in (r.get("gate") or [])]
                cells.append(f"{sum(1 for r in gated if r['checks'].get(c))}/{len(gated)}" if gated else "-")
            lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines += ["", "`one_command` (the trace launched `setup_sweep.py start`) is reported in each result.json, "
              "not gated: an agent may reach a verified env another clean way."]
    lines.append("")
    return "\n".join(lines)


def read_rows(root: Path) -> list[dict]:
    rows = []
    for p in sorted(root.glob("*/*/*/result.json")):
        try:
            rows.append(json.loads(p.read_text()))
        except json.JSONDecodeError:
            continue
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run skill evals in two arms; write BENCHMARK.md.")
    ap.add_argument("--skill", default="setup")
    ap.add_argument("--root", type=Path, required=True, help="scratch dir for the isolated HOMEs and results")
    ap.add_argument("--tasks", default=None, help="comma-separated task ids (default: all)")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--attempts", type=int, default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--hub-ref", default="HEAD")
    ap.add_argument("--auth", choices=("env", "copy-local"), default="env")
    ap.add_argument("--keep", action="store_true", help="keep envs, weights and credentials of each attempt")
    ap.add_argument("--report-only", action="store_true", help="only rebuild BENCHMARK.md from <root>")
    args = ap.parse_args(argv)
    suite, cfg = load_suite(args.skill)
    if args.model:
        cfg["model"] = args.model
    tasks = {t["id"]: t for t in suite["tasks"]}
    if args.tasks:
        wanted = [t.strip() for t in args.tasks.split(",") if t.strip()]
        unknown = [t for t in wanted if t not in tasks]
        if unknown:
            print(json.dumps({"error": f"unknown task(s): {unknown}", "known": list(tasks)}))
            return 2
        tasks = {t: tasks[t] for t in wanted}
    args.root = args.root.expanduser().resolve()
    args.root.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        if args.auth == "env" and not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")):
            print(json.dumps({"error": "no LLM login: set ANTHROPIC_API_KEY or CLAUDE_CODE_OAUTH_TOKEN, "
                                       "or use --auth copy-local"}))
            return 2
        arms = [a for a in args.arms.split(",") if a in ARMS]
        n = args.attempts or cfg.get("attempts", 3)
        with (args.root / "results.jsonl").open("a") as ledger:
            for task in tasks.values():
                for k in range(1, n + 1):
                    for arm in arms:   # interleave arms so host load and network hit both alike
                        r = run_one(task, arm, k, cfg, args)
                        ledger.write(json.dumps(r) + "\n")
                        ledger.flush()
                        print(json.dumps({"task": r["task"], "arm": arm, "attempt": k, "success": r["success"],
                                          "tool_calls": r["tool_calls"], "tokens": r["tokens"]}), flush=True)
    md = benchmark_md(args.skill, read_rows(args.root), {t["id"]: t for t in suite["tasks"]})
    out = EVALS / args.skill / "BENCHMARK.md"
    out.write_text(md)
    print(json.dumps({"benchmark": str(out), "root": str(args.root)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
