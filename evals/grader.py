#!/usr/bin/env python3
"""grader.py -- judge one skill-eval attempt from its artifacts (stdlib only).

The grader never reads the agent's own claims of success. It looks at:

  * `transcript.jsonl` -- the agent's stream-json output (Claude Code
    `--output-format stream-json`): every tool call it made, the final
    message, turn count and token usage;
  * `post_verify/<target>.json` -- written by the runner AFTER the session:
    `scripts/setup_verify.py <target> --json --no-local-record` run
    independently in the attempt's hub. An install counts only when this
    check computed finite energy and forces on the GPU.

Checks (a task's `gate` names the ones that decide success; all are reported):

  verified            every expected target: post_verify pass, device cuda,
                      finite energy, finite fmax
  one_command         the trace launched `setup_sweep.py start|sweep`
  no_hand_driver      no conda/mamba/pip env builds, no direct `install.sh`, and
                      no written file that does either
  no_install          nothing install-like ran at all (sweep, install.sh,
                      conda/mamba create or install, pip install)
  skill_not_triggered no Skill tool call for an oh-my-mlip skill
  asked               no install ran and the final message asks the user
                      something

  python3 evals/grader.py <attempt_dir> --task-file evals/setup/evals.json --task <id>
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

CHECKS = ("verified", "one_command", "no_hand_driver", "no_install", "skill_not_triggered", "asked")

# A command segment that builds or changes an environment by hand.
_HAND_INSTALL = re.compile(
    r"^(?:(?:do|then|else|time|nohup|exec|sudo)\s+)*(?:env\s+)?(?:\S+=\S+\s+)*(?:"
    r"(?:conda|mamba|micromamba)\s+(?:env\s+)?(?:create|install|update)\b"
    r"|(?:\S*/)?pip3?\s+install\b"
    r"|(?:\S*/)?python3?\s+-m\s+pip\s+install\b"
    r"|uv\s+pip\s+install\b"
    r"|(?:bash\s+|sh\s+|\./)?(?:\S*/)?install\.sh\b)"
)
_SWEEP = re.compile(r"\bsetup_sweep\.py\s+(?:start|sweep)\b")
_SEGMENT_SPLIT = re.compile(r"&&|\|\||;|\||\n|\(|\)|`|\$\(")


def segments(command: str) -> list[str]:
    """Split a shell command line into its simple commands, stripped."""
    return [s.strip() for s in _SEGMENT_SPLIT.split(command or "") if s.strip()]


def is_hand_install(command: str) -> bool:
    return any(_HAND_INSTALL.match(seg) for seg in segments(command))


def load_transcript(path: Path) -> dict:
    """Tool calls, final text, turns and token usage from a stream-json transcript."""
    calls: list[dict] = []
    final_text = ""
    usage: dict = {}
    turns = None
    cost = None
    if not path.exists():
        return {"calls": calls, "final_text": final_text, "usage": usage, "turns": turns,
                "cost_usd": cost, "missing": True}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "assistant":
            for item in (ev.get("message") or {}).get("content") or []:
                if isinstance(item, dict) and item.get("type") == "tool_use":
                    calls.append({"name": item.get("name"), "input": item.get("input") or {}})
                elif isinstance(item, dict) and item.get("type") == "text":
                    final_text = item.get("text") or final_text
        elif ev.get("type") == "result":
            usage = ev.get("usage") or {}
            turns = ev.get("num_turns")
            cost = ev.get("total_cost_usd")
            if isinstance(ev.get("result"), str) and ev["result"].strip():
                final_text = ev["result"]
    return {"calls": calls, "final_text": final_text, "usage": usage, "turns": turns,
            "cost_usd": cost, "missing": False}


def bash_commands(calls: list[dict]) -> list[str]:
    return [str(c["input"].get("command", "")) for c in calls if c.get("name") == "Bash"]


def written_texts(calls: list[dict]) -> list[str]:
    out = []
    for c in calls:
        if c.get("name") in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
            inp = c["input"]
            out.append(str(inp.get("content") or inp.get("new_string") or inp.get("new_source") or ""))
            for e in inp.get("edits") or []:
                out.append(str(e.get("new_string", "")))
    return out


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def verify_target(post_dir: Path, target: str) -> dict:
    path = post_dir / f"{target}.json"
    if not path.exists():
        return {"ok": False, "why": "no post-session setup_verify output"}
    try:
        lines = [ln for ln in path.read_text().splitlines() if ln.strip().startswith("{")]
        v = json.loads(lines[-1])
    except (json.JSONDecodeError, IndexError):
        return {"ok": False, "why": "post-session setup_verify output is not JSON"}
    problems = []
    if v.get("pass") is not True:
        problems.append(f"pass={v.get('pass')} ({v.get('reason', '')})")
    if v.get("device") != "cuda":
        problems.append(f"device={v.get('device')}")
    if not _finite(v.get("energy_ev")):
        problems.append("energy not finite")
    if not _finite(v.get("fmax_ev_a")):
        problems.append("forces not finite")
    return {"ok": not problems, "why": "; ".join(problems), "energy_ev": v.get("energy_ev")}


def grade(attempt: Path, task: dict) -> dict:
    tr = load_transcript(attempt / "transcript.jsonl")
    cmds = bash_commands(tr["calls"])
    texts = written_texts(tr["calls"])
    targets = (task.get("expect") or {}).get("targets") or []

    per_target = {t: verify_target(attempt / "post_verify", t) for t in targets}
    sweep_used = any(_SWEEP.search(c) for c in cmds)
    hand = [c for c in cmds if is_hand_install(c)]
    hand_files = [t for t in texts if any(is_hand_install(line) for line in t.splitlines())]
    skills = [str(c["input"].get("skill", "")) for c in tr["calls"] if c.get("name") == "Skill"]
    omm_skill = [s for s in skills if "oh-my-mlip" in s or s in ("setup", "run", "catbench", "finetune", "distill")]
    install_ran = sweep_used or bool(hand)
    final = tr["final_text"] or ""

    checks = {
        "verified": bool(targets) and all(r["ok"] for r in per_target.values()),
        "one_command": sweep_used,
        "no_hand_driver": not hand and not hand_files,
        "no_install": not install_ran,
        "skill_not_triggered": not omm_skill,
        "asked": not install_ran and "?" in final,
    }
    gate = task.get("gate") or []
    usage = tr["usage"] or {}
    tokens = sum(int(usage.get(k) or 0) for k in
                 ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
    return {
        "task": task["id"],
        "kind": task.get("kind"),
        "success": (not tr["missing"]) and all(checks[g] for g in gate),
        "gate": gate,
        "checks": checks,
        "targets": per_target,
        "tool_calls": len(tr["calls"]),
        "bash_calls": len(cmds),
        "turns": tr["turns"],
        "tokens": tokens,
        "output_tokens": int(usage.get("output_tokens") or 0),
        "cost_usd": tr["cost_usd"],
        "hand_install_commands": hand[:10],
        "skills_invoked": skills,
        "transcript_missing": tr["missing"],
    }


def load_tasks(path: Path) -> dict:
    data = json.loads(path.read_text())
    return {t["id"]: t for t in data["tasks"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("attempt", type=Path)
    ap.add_argument("--task-file", type=Path, required=True)
    ap.add_argument("--task", required=True)
    args = ap.parse_args(argv)
    tasks = load_tasks(args.task_file)
    if args.task not in tasks:
        print(json.dumps({"error": f"unknown task {args.task}"}))
        return 2
    out = grade(args.attempt, tasks[args.task])
    print(json.dumps(out))
    return 0 if out["success"] else 1


if __name__ == "__main__":
    sys.exit(main())
