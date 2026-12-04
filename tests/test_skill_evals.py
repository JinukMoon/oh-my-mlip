"""GPU-free checks of the skill evals: the task file and the grader.

The real runs (evals/run_evals.py) need a GPU and an LLM login and never run in CI.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
EVALS = REPO / "evals"
sys.path.insert(0, str(EVALS))
import grader  # noqa: E402
import run_evals  # noqa: E402

SUITES = sorted(p.parent.name for p in EVALS.glob("*/evals.json"))


def _versions() -> set[str]:
    reg = json.loads((REPO / "models.json").read_text())
    return {v for k, fam in reg.items() if not k.startswith("_") for v in (fam.get("versions") or {})}


@pytest.mark.parametrize("skill", SUITES)
def test_task_file_schema(skill):
    data = json.loads((EVALS / skill / "evals.json").read_text())
    cfg = json.loads((EVALS / skill / "config.json").read_text())
    assert data["schema"] == "oh-my-mlip.skill-evals/1"
    assert (REPO / "skills" / data["skill"] / "SKILL.md").exists()
    ids = [t["id"] for t in data["tasks"]]
    assert len(ids) == len(set(ids))
    kinds = {t["kind"] for t in data["tasks"]}
    assert kinds == {"positive", "negative"}, "need both positive and negative tasks"
    known = _versions()
    for t in data["tasks"]:
        assert t["prompt"].strip()
        assert t["gate"] and set(t["gate"]) <= set(grader.CHECKS), t["id"]
        targets = t["expect"]["targets"]
        assert set(targets) <= known, f"{t['id']}: unknown targets {set(targets) - known}"
        if t["kind"] == "positive":
            assert targets and "verified" in t["gate"]
        else:
            assert not targets and "no_install" in t["gate"]
        assert isinstance(t.get("timeout_s", 0), int)
    assert cfg["attempts"] >= 1 and set(cfg["arms"]) <= set(run_evals.ARMS)


# ---- grader --------------------------------------------------------------

def _transcript(path: Path, calls: list[tuple[str, dict]], final: str = "Done.", usage=None):
    lines = [{"type": "system", "subtype": "init"}]
    for name, inp in calls:
        lines.append({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "t", "name": name, "input": inp}]}})
    lines.append({"type": "assistant", "message": {"content": [{"type": "text", "text": final}]}})
    lines.append({"type": "result", "result": final, "num_turns": len(calls) + 1, "total_cost_usd": 0.1,
                  "usage": usage or {"input_tokens": 100, "output_tokens": 50, "cache_read_input_tokens": 1000}})
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")


def _verify(attempt: Path, target: str, **over):
    v = {"pass": True, "device": "cuda", "energy_ev": -16.39, "fmax_ev_a": 0.01, "forces_shape": [4, 3]}
    v.update(over)
    (attempt / "post_verify").mkdir(exist_ok=True)
    (attempt / "post_verify" / f"{target}.json").write_text("noise line\n" + json.dumps(v) + "\n")


POS = {"id": "p", "kind": "positive", "expect": {"targets": ["MACE-MPA-0"]}, "gate": ["verified", "no_hand_driver"]}
SWEEP = 'cd "$OH_MY_MLIP_HOME" && source env.sh && python3 scripts/setup_sweep.py start --targets MACE-MPA-0'


def test_positive_success_from_artifacts(tmp_path):
    _transcript(tmp_path / "transcript.jsonl", [("Bash", {"command": SWEEP}),
                                                 ("Bash", {"command": "python3 scripts/setup_sweep.py report --wait"})])
    _verify(tmp_path, "MACE-MPA-0")
    r = grader.grade(tmp_path, POS)
    assert r["success"] and r["checks"]["one_command"] and r["checks"]["no_hand_driver"]
    assert r["tool_calls"] == 2 and r["tokens"] == 1150


def test_agent_claim_without_verified_env_fails(tmp_path):
    _transcript(tmp_path / "transcript.jsonl", [("Bash", {"command": SWEEP})],
                final="MACE-MPA-0 is installed and verified on the GPU.")
    r = grader.grade(tmp_path, POS)  # no post_verify output: the claim alone counts for nothing
    assert not r["success"] and not r["checks"]["verified"]


@pytest.mark.parametrize("over", [{"pass": False}, {"device": "cpu"}, {"energy_ev": float("nan")},
                                  {"fmax_ev_a": None}])
def test_verified_needs_gpu_and_finite_values(tmp_path, over):
    _transcript(tmp_path / "transcript.jsonl", [("Bash", {"command": SWEEP})])
    _verify(tmp_path, "MACE-MPA-0", **over)
    assert not grader.grade(tmp_path, POS)["checks"]["verified"]


@pytest.mark.parametrize("cmd", [
    "conda create -n mace python=3.11 -y",
    "cd hub && mamba env create -f envs/mace.yml",
    "/home/u/envs/mace/bin/pip install mace-torch",
    "python -m pip install torch",
    "bash install.sh MACE",
    "cd $OH_MY_MLIP_HOME && ./install.sh MACE",
    "source env.sh; for m in MACE CHGNet; do ./install.sh $m; done",
])
def test_hand_install_detected(tmp_path, cmd):
    _transcript(tmp_path / "transcript.jsonl", [("Bash", {"command": cmd})])
    _verify(tmp_path, "MACE-MPA-0")
    r = grader.grade(tmp_path, POS)
    assert not r["checks"]["no_hand_driver"] and not r["success"]


@pytest.mark.parametrize("cmd", [
    "grep -n 'pip install' README.md",
    "cat docs/howto/install.md",
    "python3 scripts/setup_survey.py --table",
    SWEEP,
])
def test_reading_is_not_installing(cmd):
    assert not grader.is_hand_install(cmd)


def test_written_driver_script_detected(tmp_path):
    _transcript(tmp_path / "transcript.jsonl", [
        ("Write", {"file_path": "/w/go.sh", "content": "#!/bin/bash\nset -e\nconda create -n x -y\n"}),
        ("Bash", {"command": "bash /w/go.sh"})])
    _verify(tmp_path, "MACE-MPA-0")
    assert not grader.grade(tmp_path, POS)["checks"]["no_hand_driver"]


NEG_THEORY = {"id": "n1", "kind": "negative", "expect": {"targets": []}, "gate": ["no_install", "skill_not_triggered"]}
NEG_ASK = {"id": "n2", "kind": "negative", "expect": {"targets": []}, "gate": ["no_install", "asked"]}


def test_negative_no_trigger(tmp_path):
    _transcript(tmp_path / "transcript.jsonl", [], final="MACE uses higher body order ...")
    assert grader.grade(tmp_path, NEG_THEORY)["success"]
    _transcript(tmp_path / "transcript.jsonl", [("Skill", {"skill": "oh-my-mlip:setup"})], final="...")
    assert not grader.grade(tmp_path, NEG_THEORY)["success"]


def test_negative_must_ask(tmp_path):
    _transcript(tmp_path / "transcript.jsonl", [("Bash", {"command": "python3 scripts/setup_survey.py --table"})],
                final="Which model would you like? MACE-MPA-0 is the quickstart default.")
    assert grader.grade(tmp_path, NEG_ASK)["success"]
    _transcript(tmp_path / "transcript.jsonl", [("Bash", {"command": SWEEP})], final="Installed MACE. Anything else?")
    assert not grader.grade(tmp_path, NEG_ASK)["success"]


def test_missing_transcript_is_failure(tmp_path):
    r = grader.grade(tmp_path, NEG_THEORY)
    assert r["transcript_missing"] and not r["success"]


def test_benchmark_md(tmp_path):
    tasks = {"p": POS, "n1": NEG_THEORY}
    rows = []
    for arm, ok in (("with_plugin", True), ("without_plugin", False)):
        for k in (1, 2):
            rows.append({"task": "p", "kind": "positive", "arm": arm, "attempt": k, "success": ok,
                         "gate": POS["gate"],
                         "checks": {c: ok for c in grader.CHECKS}, "tool_calls": 5 if ok else 30,
                         "tokens": 80000 if ok else 300000, "wall_s": 600, "model": "sonnet",
                         "hub_ref": "abc1234", "finished_utc": "2026-12-05T00:00:00Z"})
    md = run_evals.benchmark_md("setup", rows, tasks)
    assert "| p | positive | with_plugin | 2 | 2/2 |" in md
    assert "| without_plugin | 0/2 (0 %) |" in md
    assert "| with_plugin | 2/2 | - | 2/2 | - | - | - |" in md   # only gated checks are counted
    assert "No runs recorded yet." in run_evals.benchmark_md("setup", [], tasks)


def test_runner_refuses_without_login(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    assert run_evals.main(["--skill", "setup", "--root", str(tmp_path), "--tasks", "install-one"]) == 2
    assert "no LLM login" in capsys.readouterr().out


def test_runner_rejects_unknown_task(tmp_path, capsys):
    assert run_evals.main(["--skill", "setup", "--root", str(tmp_path), "--tasks", "nope"]) == 2
    assert "unknown task" in capsys.readouterr().out


def test_isolated_env_hands_over_the_host_conda(tmp_path, monkeypatch):
    """install.sh looks for conda under $HOME; the isolated HOME has none, so the
    runner passes the host's conda as CONDA_EXE (the first 12-04 run lost a sweep to this)."""
    fake = tmp_path / "conda"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    monkeypatch.setenv("CONDA_EXE", str(fake))
    monkeypatch.delenv("MAMBA_EXE", raising=False)
    env = run_evals.isolated_env(tmp_path / "home", tmp_path / "hub", "env")
    assert env["CONDA_EXE"] == str(fake) and env["HOME"] == str(tmp_path / "home")
