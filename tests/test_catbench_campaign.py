"""scripts/catbench_campaign.py: the one CatBench command. GPU-free: a temp hub
with fake quickstart / jobgen / report scripts; jobs are tiny shell scripts."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import catbench_campaign as cc  # noqa: E402

QUICKSTART = r'''
import json, sys, pathlib
args = sys.argv[1:]
out = pathlib.Path.cwd()
(out / "argv.json").write_text(json.dumps(args))
jobs = out / "jobs"; jobs.mkdir(exist_ok=True)
for name, body in {"Good-1": "echo ok", "Bad-1": "echo 'boom' >&2; exit 1",
                   "Oom-1": "if [ -f calc1 ]; then echo fine; else echo 'torch.OutOfMemoryError: CUDA out of memory'; exit 1; fi"}.items():
    (jobs / f"run_catbench_{name}.sh").write_text(body + "\n")
    (jobs / f"catbench_{name}.meta.json").write_text(json.dumps({"mlip_name": name, "d3": False}))
if "--versions" in args:
    (jobs / "skipped_versions.json").write_text(json.dumps({"Off-1": "catbench false"}))
'''
JOBGEN = r'''
import sys, pathlib
args = sys.argv[1:]
assert "--calc-num" in args and args[args.index("--calc-num") + 1] == "1" and "--regenerate" in args
pathlib.Path(args[args.index("--workdir") + 1], "calc1").write_text(" ".join(args))
'''
REPORT = r'''
import sys, pathlib
args = sys.argv[1:]
out = pathlib.Path(args[args.index("--out") + 1]); out.mkdir(parents=True, exist_ok=True)
(out / "mae_table.md").write_text("models: " + args[args.index("--expect-models") + 1])
'''


def _hub(tmp_path: Path) -> Path:
    hub = tmp_path / "hub"
    (hub / "run_examples").mkdir(parents=True)
    (hub / "scripts").mkdir()
    (hub / "run_examples" / "catbench_quickstart.py").write_text(QUICKSTART)
    (hub / "scripts" / "catbench_jobgen.py").write_text(JOBGEN)
    (hub / "scripts" / "catbench_report.py").write_text(REPORT)
    (hub / "install.sh").write_text('CATBENCH_PIN="${OMM_CATBENCH_VERSION:-1.1.7}"\n')
    (hub / "models.json").write_text(json.dumps({"_meta": {}, "Oom": {"versions": {"Oom-1": {}}}}))
    return hub


def test_campaign_runs_every_model_retries_oom_once_and_reports(tmp_path, monkeypatch, capsys):
    hub = _hub(tmp_path)
    monkeypatch.setattr(cc, "HOME", hub)
    monkeypatch.delenv("OMM_CATBENCH_VERSION", raising=False)
    data = tmp_path / "MyData_adsorption.json"
    data.write_text("{}")
    out = tmp_path / "camp"
    orig = cc.Campaign.__init__
    monkeypatch.setattr(cc.Campaign, "__init__", lambda self, o, **k: orig(self, o, home=hub, **k))
    monkeypatch.setattr(cc, "catbench_pin", lambda home=hub: "1.1.7")
    assert cc.main(["--dataset", str(data), "--models", "all", "--d3", "--out", str(out)]) == 0
    final = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert final["finished"] is True
    assert final["counts"] == {"ok": 1, "failed": 1, "oom_retried_ok": 1}
    assert (out / "raw_data" / "MyData_adsorption.json").resolve() == data.resolve()
    argv = json.loads((out / "argv.json").read_text())
    assert argv[0] == "MyData" and "--emit-only" in argv and "--only" not in argv and "--d3" in argv
    assert argv[argv.index("--catbench-version") + 1] == "1.1.7"
    status = json.loads((out / ".campaign" / "status.json").read_text())
    assert status["models"]["Bad-1"]["note"] == "boom"
    assert status["models"]["Oom-1"]["retried_with"] == "calc_num 1"
    assert "--model Oom --version Oom-1" in (out / "calc1").read_text()
    # the report covers exactly the models that finished
    assert (out / "report" / "mae_table.md").read_text() == "models: Good-1,Oom-1"
    assert final["mae_table"] == str(out / "report" / "mae_table.md")


def test_report_mode_and_wait(tmp_path, capsys):
    out = tmp_path / "camp"
    assert cc.main(["report", "--out", str(out), "--wait", "0.2"]) == 0
    assert json.loads(capsys.readouterr().out.strip())["started"] is False
    (out / ".campaign").mkdir(parents=True)
    (out / ".campaign" / "status.json").write_text(json.dumps(
        {"finished": True, "counts": {"ok": 1}, "models": {"A": {"status": "ok", "note": ""}}, "steps": {}}))
    assert cc.main(["report", "--out", str(out), "--wait"]) == 0
    last = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert last["finished"] is True and last["counts"] == {"ok": 1}


def test_models_selection_and_missing_inputs(tmp_path, capsys):
    assert cc.main(["--out", str(tmp_path / "x")]) == 2
    camp = cc.Campaign(tmp_path / "c", home=_hub(tmp_path))
    class A:  # noqa: D401 - minimal args
        catbench_version, calc_num, all_versions, d3 = "1.1.7", 3, True, False
    camp.quickstart("T", "MACE,ORB", A)
    argv = json.loads((tmp_path / "c" / "argv.json").read_text())
    assert argv[argv.index("--only") + 1] == "MACE,ORB" and "--all-versions" in argv



def test_stale_jobs_other_settings_and_driver_death(tmp_path, monkeypatch, capsys):
    hub = _hub(tmp_path)
    out = tmp_path / "camp"
    (out / "jobs").mkdir(parents=True)
    (out / "jobs" / "run_catbench_Old-1.sh").write_text("echo old\n")
    monkeypatch.setattr(cc, "catbench_pin", lambda home=None: "1.1.7")
    assert cc.main(["--dataset", "T", "--models", "A", "--out", str(out)]) == 2
    assert "another run" in json.loads(capsys.readouterr().out)["error"]
    (out / "jobs" / "run_catbench_Old-1.sh").unlink()
    (out / ".campaign").mkdir(exist_ok=True)
    (out / ".campaign" / "status.json").write_text(json.dumps(
        {"dataset": "T", "models_arg": "B", "finished": False, "driver_pid": 999999999, "models": {}}))
    assert cc.main(["--dataset", "T", "--models", "A", "--out", str(out)]) == 2
    assert "other settings" in json.loads(capsys.readouterr().out)["error"]
    assert cc.main(["report", "--out", str(out)]) == 0
    last = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert last["finished"] is True and "no longer running" in last["error"]


def test_failed_jobgen_runs_nothing(tmp_path, monkeypatch):
    hub = _hub(tmp_path)
    (hub / "run_examples" / "catbench_quickstart.py").write_text(QUICKSTART + "\nraise SystemExit('fetch failed')\n")
    camp = cc.Campaign(tmp_path / "c", home=hub)
    class A:  # noqa: D401
        catbench_version, calc_num, all_versions, d3 = "1.1.7", 3, False, False
    assert camp.quickstart("T", "all", A) == []
    assert camp.state["models"] == {"(jobgen)": {"status": "failed", "note": "fetch failed",
                                                "log": str(tmp_path / "c" / ".campaign" / "quickstart.log")}}


def test_second_campaign_on_the_same_out_is_refused(tmp_path, capsys):
    import _campaign_lock as lk
    out = tmp_path / "camp"
    held = lk.acquire(out / ".campaign")
    try:
        assert cc.main(["--dataset", "T", "--models", "A", "--out", str(out), "--catbench-version", "1"]) == 2
        assert "another campaign" in json.loads(capsys.readouterr().out)["error"]
    finally:
        held.close()


RANK = """import sys, json, pathlib
a = sys.argv
out = pathlib.Path(a[a.index('--out') + 1])
(out / 'rank.md').write_text('models ' + a[a.index('--models') + 1] + ' table ' + pathlib.Path(a[a.index('--mae-table') + 1]).name)
(out / 'rank.json').write_text(json.dumps({'datasets': [{'line': 'MyData: use Good-1 (stub)'}]}))
sys.stderr.write('a warning that lands first in the shared log\\n'); sys.stderr.flush()
print('MyData: use Good-1 (stub)')
"""


def test_rank_runs_after_the_report_and_prints_the_recommendation(tmp_path, monkeypatch, capsys):
    hub = _hub(tmp_path)
    (hub / "scripts" / "catbench_rank.py").write_text(RANK)
    monkeypatch.setattr(cc, "HOME", hub)
    data = tmp_path / "MyData_adsorption.json"
    data.write_text("{}")
    out = tmp_path / "camp"
    orig = cc.Campaign.__init__
    monkeypatch.setattr(cc.Campaign, "__init__", lambda self, o, **k: orig(self, o, home=hub, **k))
    monkeypatch.setattr(cc, "catbench_pin", lambda home=hub: "1.1.7")
    assert cc.main(["--dataset", str(data), "--models", "all", "--rank", "--out", str(out)]) == 0
    final = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert final["recommendation"] == "MyData: use Good-1 (stub)"
    assert (out / "report" / "rank.md").read_text() == "models Good-1,Oom-1 table mae_table.csv"


def test_version_roster_from_json_and_dropped_variants_are_reported(tmp_path, monkeypatch, capsys):
    hub = _hub(tmp_path)
    (hub / "models.json").write_text(json.dumps({"_meta": {}, "Fam": {"versions": {
        "Good-1": {}, "Bad-1": {}, "Oom-1": {}, "Off-1": {"catbench": False}}}}))
    monkeypatch.setattr(cc, "HOME", hub)
    data = tmp_path / "MyData_adsorption.json"
    data.write_text("{}")
    roster = tmp_path / "roster.json"
    roster.write_text(json.dumps({"description": "x", "variants": {"Good-1": {}, "Bad-1": {}, "Oom-1": {}, "Off-1": {}}}))
    out = tmp_path / "camp"
    orig = cc.Campaign.__init__
    monkeypatch.setattr(cc.Campaign, "__init__", lambda self, o, **k: orig(self, o, home=hub, **k))
    monkeypatch.setattr(cc, "catbench_pin", lambda home=hub: "1.1.7")
    assert cc.main(["--dataset", str(data), "--models-file", str(roster), "--out", str(out)]) == 0
    argv = json.loads((out / "argv.json").read_text())
    assert argv[argv.index("--versions") + 1] == "Good-1,Bad-1,Oom-1,Off-1" and "--only" not in argv
    status = json.loads((out / ".campaign" / "status.json").read_text())
    assert status["models"]["Off-1"]["status"] == "skipped_catbench_false"


def test_families_and_versions_mixed_are_refused(tmp_path, monkeypatch, capsys):
    hub = _hub(tmp_path)
    monkeypatch.setattr(cc, "HOME", hub)
    data = tmp_path / "MyData_adsorption.json"
    data.write_text("{}")
    out = tmp_path / "camp"
    orig = cc.Campaign.__init__
    monkeypatch.setattr(cc.Campaign, "__init__", lambda self, o, **k: orig(self, o, home=hub, **k))
    monkeypatch.setattr(cc, "catbench_pin", lambda home=hub: "1.1.7")
    cc.main(["--dataset", str(data), "--models", "Oom,Oom-1", "--out", str(out)])
    status = json.loads((out / ".campaign" / "status.json").read_text())
    assert "not both" in status["models"]["(jobgen)"]["note"]
    assert not (out / "argv.json").exists()
