"""scripts/ft_campaign.py: shared split, per-model zero-shot / train / fine-tuned
eval, equal budget, results table. GPU-free: fake ft_run / ft_verify in a temp hub."""
import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import ft_campaign as fc  # noqa: E402

FT_RUN = r'''
import sys, pathlib, time
BUILDERS = {"Alpha": None, "Beta": None, "Slow": None}
a = sys.argv[1:]
model, out = a[0], pathlib.Path(a[a.index("--out") + 1])
out.mkdir(parents=True, exist_ok=True)
(out / "argv.txt").write_text(" ".join(a))
if model == "Beta":
    sys.exit("trainer crashed")
if model == "Slow":
    (out / "early.pt").write_text("x"); time.sleep(30)
(out / "model.pt").write_text("ckpt")
'''
FT_VERIFY = r'''
import sys, json
a = sys.argv[1:]
ck = a[0] if not a[0].startswith("--") else None
print(json.dumps({"ok": True, "energy_mae_mev_per_atom": 5.0 if ck else 50.0,
                  "force_mae_mev_per_a": 20.0 if ck else 90.0, "seconds_per_frame": 0.01, "ckpt": ck,
                  "eval_file": a[a.index("--eval") + 1]}))
'''


def _frames(n):
    return "".join(f"1\nProperties=species:S:1:pos:R:3 energy={i}.0\nCu 0 0 {i}.0\n" for i in range(n))


def _hub(tmp_path):
    hub = tmp_path / "hub"
    (hub / "scripts").mkdir(parents=True)
    (hub / "scripts" / "ft_run.py").write_text(FT_RUN)
    (hub / "scripts" / "ft_verify.py").write_text(FT_VERIFY)
    ok, blocked = {"finetune": {"runnable_as_installed": True}}, {"finetune": {"runnable_as_installed": False}}
    (hub / "models.json").write_text(json.dumps({
        "_schema": {}, "Alpha": {"versions": {"Alpha": ok}}, "Beta": {"versions": {"Beta": ok}},
        "Slow": {"versions": {"Slow": ok, "Slow-blocked": blocked}},
        "NoBuilder": {"versions": {"NB-1": ok}}}))
    return hub


def test_split_is_shared_seeded_and_recorded(tmp_path):
    data = tmp_path / "d.extxyz"
    data.write_text(_frames(20))
    a = fc.split_dataset(data, tmp_path / "a", 0.25, seed=7)
    b = fc.split_dataset(data, tmp_path / "b", 0.25, seed=7)
    assert a["n_test"] == 5 and a["n_train"] == 15 and a["test_indices"] == b["test_indices"]
    assert a["test_sha256"] == b["test_sha256"]
    assert len(fc.extxyz_frames(Path(a["test"]).read_text())) == 5
    c = fc.split_dataset(data, tmp_path / "c", 0.25, seed=8)
    assert c["test_indices"] != a["test_indices"]


def test_campaign_rows_budget_cap_and_tables(tmp_path, monkeypatch, capsys):
    hub = _hub(tmp_path)
    monkeypatch.setattr(fc, "HOME", hub)
    orig = fc.Campaign.__init__
    monkeypatch.setattr(fc.Campaign, "__init__", lambda self, o, **k: orig(self, o, home=hub, **k))
    data = tmp_path / "d.extxyz"
    data.write_text(_frames(10))
    out = tmp_path / "camp"
    assert fc.builder_families(hub) == ["Alpha", "Beta", "Slow"]
    rc = fc.main(["--dataset", str(data), "--models", "all", "--out", str(out),
                  "--gpu-hours-cap", str(2 / 3600), "--split-seed", "3"])
    assert rc == 0
    final = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert final["finished"] is True and final["counts"] == {"ok": 2, "failed": 1}
    st = json.loads((out / ".campaign" / "status.json").read_text())
    alpha = st["models"]["Alpha"]
    assert alpha["zero_shot"]["energy_mae_mev_per_atom"] == 50.0 and alpha["fine_tuned"]["energy_mae_mev_per_atom"] == 5.0
    assert alpha["fine_tuned"]["eval_file"] == st["split"]["test"]
    argv = (out / "models" / "Alpha" / "argv.txt").read_text()
    assert "--seed 3" in argv and "--allow-partial-seed" in argv   # NequIP/Allegro would exit 5 without it
    assert st["models"]["Beta"]["status"] == "failed" and st["models"]["Beta"]["note"].startswith("ft_run exited 1: trainer crashed; see ")
    slow = st["models"]["Slow"]
    assert slow["train"]["stopped_at_cap"] is True and slow["train"]["ckpt"].endswith("early.pt")
    md = (out / "results.md").read_text()
    assert "| Alpha | ok | 50.00 | 90.00 | 5.00 | 20.00 |" in md and "seed 3" in md
    assert (out / "results.csv").read_text().splitlines()[0].startswith("model,status,")


def test_report_and_inputs(tmp_path, capsys):
    assert fc.main(["report", "--out", str(tmp_path / "x"), "--wait", "0.1"]) == 0
    assert json.loads(capsys.readouterr().out)["started"] is False
    assert fc.main(["--out", str(tmp_path / "y"), "--dataset", str(tmp_path / "d.traj"), "--models", "A"]) == 2



def test_bad_splits_are_refused(tmp_path, capsys):
    import pytest
    one = tmp_path / "one.extxyz"
    one.write_text(_frames(1))
    with pytest.raises(ValueError):
        fc.split_dataset(one, tmp_path / "a", 0.1, 0)
    many = tmp_path / "many.extxyz"
    many.write_text(_frames(4))
    for frac in (0, 1, -0.2, 1.5):
        with pytest.raises(ValueError):
            fc.split_dataset(many, tmp_path / "b", frac, 0)
    assert fc.split_dataset(many, tmp_path / "c", 0.99, 0)["n_train"] == 1
    assert fc.main(["--dataset", str(one), "--models", "A", "--out", str(tmp_path / "o")]) == 2
    assert "at least 2" in json.loads(capsys.readouterr().out)["error"]


def test_row_status_needs_every_stage():
    good = {"zero_shot": {"ok": True}, "train": {"ckpt": "c", "returncode": 0}, "fine_tuned": {"ok": True}}
    assert fc.row_status(good) == ("ok", "")
    assert fc.row_status({**good, "zero_shot": {"ok": False, "reason": "x"}})[0] == "failed"
    assert fc.row_status({**good, "train": {"ckpt": "c", "returncode": 1}})[0] == "failed"
    assert fc.row_status({**good, "train": {"ckpt": "c", "returncode": -15, "stopped_at_cap": True}}) == \
        ("ok", "stopped at the budget cap")


def test_stop_group_waits_for_descendants(tmp_path):
    import subprocess
    import time
    marker = tmp_path / "child.pid"
    # the leader exits on SIGTERM, a descendant ignores SIGTERM
    proc = subprocess.Popen(["bash", "-c", f"(trap '' TERM; echo $BASHPID > {marker}; sleep 60) & wait"],
                            start_new_session=True)
    deadline = time.monotonic() + 5
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    child = int(marker.read_text())
    fc.stop_group(proc, grace=1.0)
    time.sleep(0.2)
    assert not fc._group_alive(proc.pid)
    import os
    try:
        os.kill(child, 0)
        alive = fc._alive(child)
    except ProcessLookupError:
        alive = False
    assert not alive


def test_models_all_is_the_finetune_eligible_versions(tmp_path):
    """`all` = versions marked runnable_as_installed whose family has a builder:
    not the builder families (which named blocked UMA/ORB and missed SevenNet-Omni)."""
    hub = _hub(tmp_path)
    assert fc.finetune_eligible(hub) == ["Alpha", "Beta", "Slow"]
    real = fc.finetune_eligible(REPO)
    reg = json.loads((REPO / "models.json").read_text())
    for fam, spec in reg.items():
        for ver, vs in (spec.get("versions") or {}).items() if not fam.startswith("_") else ():
            runnable = ((vs or {}).get("finetune") or {}).get("runnable_as_installed") is True
            assert (ver in real) == (runnable and fam in fc.builder_families(REPO)), ver
    assert "MACE-MH-1-OMAT" not in real and "SevenNet-Omni" in real


def test_ft_dataset_runs_from_an_interpreter_without_ase(tmp_path):
    """`python3 scripts/ft_dataset.py` (AGENTS.md) from a python without numpy/ase
    re-runs itself in a hub env that has them, or stops with one clear line."""
    import subprocess
    xyz = tmp_path / "f.extxyz"
    xyz.write_text("".join(f"1\nProperties=species:S:1:pos:R:3:forces:R:3 energy={-i}.0 pbc=\"F F F\"\n"
                           f"Cu 0 0 {i}.0 0 0 0\n" for i in range(3)))
    proc = subprocess.run([sys.executable, "-S", str(REPO / "scripts" / "ft_dataset.py"), "--input", str(xyz),
                           "--split", "1.0", "--to", "extxyz-canonical", "--out", str(tmp_path / "o")],
                          capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "OH_MY_MLIP_HOME": str(REPO)})
    if proc.returncode == 0:   # a hub env was found and the conversion ran there
        assert json.loads(proc.stdout.strip().splitlines()[-1])["n_frames_total"] == 3
    else:                      # CI: no env installed
        assert "needs numpy and ase" in proc.stderr + proc.stdout


def test_hub_python_with_ase_without_a_hub(tmp_path):
    sys.path.insert(0, str(REPO / "scripts"))
    import ft_dataset
    assert ft_dataset.hub_python_with_ase(tmp_path) is None


REEXEC_WRAPPER = r'''
import runpy, sys
scripts, full_python, script = sys.argv[1:4]
sys.path.insert(0, scripts)
import _hub_python
_hub_python.hub_python_with = lambda modules, home=None: full_python   # the "hub env"
sys.argv = [script, *sys.argv[4:]]
runpy.run_path(script, run_name="__main__")
'''


@pytest.mark.parametrize("script", ["ft_run.py", "ft_dataset.py"])
def test_campaign_children_run_from_a_stdlib_only_python3(tmp_path, script):
    """A fresh pod's `python3` has only the standard library (no PyYAML, numpy, ase):
    the scripts ft_campaign starts with it re-run themselves under a hub env."""
    import subprocess
    wrapper = tmp_path / "wrap.py"
    wrapper.write_text(REEXEC_WRAPPER)
    env = {"PATH": "/usr/bin:/bin", "OH_MY_MLIP_HOME": str(REPO)}
    bare = subprocess.run([sys.executable, "-S", "-c", "import yaml"], capture_output=True)
    assert bare.returncode != 0   # -S really is a python without site-packages
    proc = subprocess.run([sys.executable, "-S", str(wrapper), str(REPO / "scripts"), sys.executable,
                           str(REPO / "scripts" / script), "--help"], capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr
    assert "usage" in proc.stdout.lower()


def test_ft_run_without_yaml_and_no_hub_env_stops_with_one_line(tmp_path):
    import subprocess
    proc = subprocess.run([sys.executable, "-S", str(REPO / "scripts" / "ft_run.py"), "--help"], capture_output=True,
                          text=True, env={"PATH": "/usr/bin:/bin", "OH_MY_MLIP_HOME": str(tmp_path)})
    assert proc.returncode != 0 and "ft_run.py needs yaml" in proc.stderr


def test_eval_children_get_the_env_bin_first_on_path(tmp_path, monkeypatch):
    """NequIP/SevenNet zero-shot eval JIT-loads OpenEquivariance, which runs `ninja`
    from PATH; the env has its own ninja and the host none."""
    sys.path.insert(0, str(REPO / "scripts"))
    import ft_verify
    env_bin = tmp_path / "envs" / "nequip" / "bin"
    env_bin.mkdir(parents=True)
    (env_bin / "python").write_text("")
    (env_bin / "ninja").write_text("")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    child = ft_verify._child_env({"python": str(env_bin / "python"), "env_run": {}}, "cuda")
    assert child["PATH"].split(os.pathsep)[0] == str(env_bin)


FT_RUN_LATE = r'''
import sys, pathlib, time
BUILDERS = {"Late": None, "DeePMD": None}
a = sys.argv[1:]
model, out = a[0], pathlib.Path(a[a.index("--out") + 1])
out.mkdir(parents=True, exist_ok=True)
(out / "argv.txt").write_text(" ".join(a))
if model == "Late":
    # like gracemaker / mtt train: only a periodic checkpoint until the end, plus the
    # export script ft_run writes next to the training script
    (out / "periodic.ckpt-state").write_text("x")
    (out / "export_after_stop_Late.sh").write_text("echo exported > final.pt\n")
    time.sleep(30)
(out / "model.pt").write_text("ckpt")
'''


def test_a_cap_stop_exports_the_newest_checkpoint_and_deepmd_gets_a_length(tmp_path, monkeypatch, capsys):
    hub = _hub(tmp_path)
    (hub / "scripts" / "ft_run.py").write_text(FT_RUN_LATE)
    ok = {"finetune": {"runnable_as_installed": True}}
    (hub / "models.json").write_text(json.dumps({"_schema": {}, "Late": {"versions": {"Late": ok}},
                                                 "DeePMD": {"versions": {"DeePMD": ok}}}))
    monkeypatch.setattr(fc, "HOME", hub)
    orig = fc.Campaign.__init__
    monkeypatch.setattr(fc.Campaign, "__init__", lambda self, o, **k: orig(self, o, home=hub, **k))
    data = tmp_path / "d.extxyz"
    data.write_text(_frames(10))
    out = tmp_path / "camp"
    rc = fc.main(["--dataset", str(data), "--models", "Late,DeePMD", "--out", str(out),
                  "--gpu-hours-cap", str(2 / 3600), "--ft-args", "DeePMD=--lr 0.002"])
    assert rc == 0
    st = json.loads((out / ".campaign" / "status.json").read_text())
    late = st["models"]["Late"]
    assert late["status"] == "ok" and late["note"] == "stopped at the budget cap"
    assert late["train"]["stopped_at_cap"] and late["train"]["ckpt"].endswith("final.pt")
    assert late["train"]["exported_after_stop"]["returncode"] == 0
    dp = (out / "models" / "DeePMD" / "argv.txt").read_text()
    assert "--max-steps 1000000" in dp and dp.endswith("--lr 0.002")
    assert st["models"]["DeePMD"]["train"]["length"].startswith("--max-steps 1000000")
    assert st["ft_args"] == {"DeePMD": ["--lr", "0.002"]}


def test_ft_args_must_name_a_model(tmp_path):
    data = tmp_path / "d.extxyz"
    data.write_text(_frames(10))
    assert fc.main(["--dataset", str(data), "--models", "A", "--out", str(tmp_path / "o"),
                    "--ft-args", "--lr 1"]) == 2


FT_RUN_RATE = r'''
import sys, pathlib
BUILDERS = {"DeePMD": None}
a = sys.argv[1:]
out = pathlib.Path(a[a.index("--out") + 1])
out.mkdir(parents=True, exist_ok=True)
(out / "argv.txt").write_text(" ".join(a))
print("DEEPMD INFO    average training time: 0.0100 s/batch")
(out / "model.pt").write_text("ckpt")
'''


def test_deepmd_under_a_cap_gets_a_step_count_sized_from_a_probe(tmp_path, monkeypatch):
    hub = _hub(tmp_path)
    (hub / "scripts" / "ft_run.py").write_text(FT_RUN_RATE)
    ok = {"finetune": {"runnable_as_installed": True}}
    (hub / "models.json").write_text(json.dumps({"_schema": {}, "DeePMD": {"versions": {"DeePMD": ok}}}))
    monkeypatch.setattr(fc, "HOME", hub)
    orig = fc.Campaign.__init__
    monkeypatch.setattr(fc.Campaign, "__init__", lambda self, o, **k: orig(self, o, home=hub, **k))
    data = tmp_path / "d.extxyz"
    data.write_text(_frames(10))
    out = tmp_path / "camp"
    assert fc.main(["--dataset", str(data), "--models", "DeePMD", "--out", str(out),
                    "--gpu-hours-cap", str(60 / 3600)]) == 0
    probe = (out / "models" / "DeePMD.steps_probe" / "argv.txt").read_text()
    assert probe.endswith(f"--max-steps {fc.PROBE_STEPS}")
    real = (out / "models" / "DeePMD" / "argv.txt").read_text().split()
    steps = int(real[real.index("--max-steps") + 1])
    assert 3000 < steps < int(0.85 * 60 / 0.01) + 1          # ~85% of what is left of 60 s at 0.01 s/step
    st = json.loads((out / ".campaign" / "status.json").read_text())
    assert "sized to the cap" in st["models"]["DeePMD"]["train"]["length"]
    assert not st["models"]["DeePMD"]["train"]["stopped_at_cap"]
