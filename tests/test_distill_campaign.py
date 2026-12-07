"""scripts/distill_campaign.py: bootstrap, detached chain, report --wait. GPU-free:
a fake bootstrap writes a run_distill.sh that only touches run/.al_status."""
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import distill_campaign as dc  # noqa: E402

BOOT = r'''
import sys, pathlib
a = sys.argv[1:]
w = pathlib.Path(a[a.index("--work") + 1]); w.mkdir(parents=True, exist_ok=True)
(w / "argv.txt").write_text(" ".join(a))
(w / "run_distill.sh").write_text("mkdir -p run; sleep 0.5; echo 'done: target reached' > run/.al_status\n")
(w / "acceptance.json").write_text("{}")
'''
VERIFY = 'import json; print(json.dumps({"pass": True}))\n'


def _hub(tmp_path):
    hub = tmp_path / "hub"
    (hub / "scripts").mkdir(parents=True)
    (hub / "scripts" / "distill_verify.py").write_text(VERIFY)
    boot = tmp_path / "boot.py"
    boot.write_text(BOOT)
    lmp = tmp_path / "lmp"
    lmp.write_text("")
    return hub, boot, lmp


def _wait_done(work, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snap = dc.snapshot(work)
        if snap["finished"]:
            return snap
        time.sleep(0.1)
    raise AssertionError("chain did not finish")


def test_start_bootstraps_runs_the_loop_and_verifies(tmp_path, capsys):
    hub, boot, lmp = _hub(tmp_path)
    work = tmp_path / "work"
    rc = dc.start(["--teacher", "MACE-MPA-0", "--structure", "s.xyz", "--work", str(work), "--target-ps", "5"],
                  home=hub, lmp=lmp, bootstrap_cmd=[sys.executable, str(boot)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["started"] is True
    assert "--teacher MACE-MPA-0" in (work / "argv.txt").read_text() and "--target-ps 5" in (work / "argv.txt").read_text()
    snap = _wait_done(work)
    assert snap["al_status"] == "done: target reached" and snap["verify"] == {"pass": True}
    assert snap["ok"] is True and snap["result"]["loop_rc"] == 0 and snap["result"]["verify_rc"] == 0
    # a second start resumes without bootstrapping again
    (work / "argv.txt").unlink()
    assert dc.start(["--work", str(work)], home=hub, lmp=lmp, bootstrap_cmd=[sys.executable, str(boot)]) == 0
    assert not (work / "argv.txt").exists()
    _wait_done(work)
    assert json.loads((work / ".campaign" / "status.json").read_text())["resumed"] is True


def test_running_chain_is_not_started_twice(tmp_path, capsys):
    work = tmp_path / "w"
    (work / ".campaign").mkdir(parents=True)
    (work / ".campaign" / "status.json").write_text(json.dumps({"pid": os.getpid()}))
    assert dc.start(["--work", str(work)]) == 0
    assert json.loads(capsys.readouterr().out)["running"] is True


def test_missing_lmp_builds_first_or_stops(tmp_path):
    script = dc.chain_script(tmp_path, "/engine", tmp_path / "nope", home=Path("/hub"))
    assert "build_lammps_nnmtp.sh --repo /engine; build_rc=$?" in script and "publish; exit 10" in script
    assert "no --repo to build it" in dc.chain_script(tmp_path, None, tmp_path / "nope", home=Path("/hub"))
    assert "build_lammps" not in dc.chain_script(tmp_path, "/e", Path(__file__), home=Path("/hub"))


def test_report_wait_returns_when_the_chain_ends(tmp_path, capsys):
    hub, boot, lmp = _hub(tmp_path)
    work = tmp_path / "work"
    dc.start(["--teacher", "T", "--structure", "s", "--work", str(work)], home=hub, lmp=lmp,
             bootstrap_cmd=[sys.executable, str(boot)])
    capsys.readouterr()
    t0 = time.monotonic()
    assert dc.report(work, 20) == 0
    last = json.loads(capsys.readouterr().out.strip())
    assert time.monotonic() - t0 < 15
    assert last["finished"] is True or last["al_status"] is not None


def test_bootstrap_failure_is_one_json_line(tmp_path, capsys):
    bad = tmp_path / "bad.py"
    bad.write_text("import sys; print('more than 4 species', file=sys.stderr); sys.exit(2)")
    rc = dc.start(["--work", str(tmp_path / "w")], bootstrap_cmd=[sys.executable, str(bad)])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 2 and out["step"] == "bootstrap" and "4 species" in out["error"]



def test_failed_build_and_stale_verify_are_reported_honestly(tmp_path, capsys):
    hub, boot, _lmp = _hub(tmp_path)
    work = tmp_path / "work"
    (work / ".campaign").mkdir(parents=True)
    (work / ".campaign" / "verify.json").write_text('{"pass": true}\n')   # left by an earlier run
    dc.start(["--teacher", "T", "--structure", "s", "--work", str(work)], home=hub, lmp=tmp_path / "missing-lmp",
             bootstrap_cmd=[sys.executable, str(boot)])
    snap = _wait_done(work)
    assert snap["ok"] is False and "no --repo" not in snap["error"] and "build failed (rc 10)" in snap["error"]
    assert snap["verify"] is None and not (work / ".campaign" / "verify.json").exists()


def test_concurrent_start_is_refused_by_the_lock(tmp_path, capsys):
    import _campaign_lock as lk
    work = tmp_path / "w"
    held = lk.acquire(work / ".campaign", "start.lock")
    try:
        assert dc.start(["--work", str(work)]) == 0
        assert json.loads(capsys.readouterr().out)["note"] == "another start is in progress"
    finally:
        held.close()


def test_lammps_build_names_the_missing_host_tools_before_cloning(tmp_path):
    """With --system-tools the LAMMPS build uses the machine's own cmake, make,
    git and C++ compiler. On a minimal system (a fresh container has none) it must
    say so at once and leave nothing behind, not die later inside cmake.log."""
    import shutil
    import subprocess

    import pytest
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash")
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("nproc", "mkdir", "cp", "tail", "grep", "dirname", "basename", "cat"):
        found = shutil.which(name)
        if found:
            (tools / name).symlink_to(found)
    engine = tmp_path / "engine" / "lammps" / "src"
    engine.mkdir(parents=True)
    (engine / "pair_nnmtp.cpp").write_text("")
    prefix = tmp_path / "build"
    script = Path(__file__).resolve().parent.parent / "scripts" / "build_lammps_nnmtp.sh"
    r = subprocess.run([bash, str(script), "--repo", str(tmp_path / "engine"), "--prefix", str(prefix),
                        "--system-tools"],
                       capture_output=True, text=True, env={"PATH": str(tools), "HOME": str(tmp_path / "home")})
    assert r.returncode == 1, r.stderr
    for word in ("cmake", "git", "make", "C++ compiler", "Nothing was cloned or built"):
        assert word in r.stderr, (word, r.stderr)
    assert not prefix.exists()


def _bare_tools(tmp_path):
    import shutil
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("nproc", "mkdir", "cp", "tail", "grep", "dirname", "basename", "cat", "rm", "printf"):
        found = shutil.which(name)
        if found:
            (tools / name).symlink_to(found)
    engine = tmp_path / "engine" / "lammps" / "src"
    engine.mkdir(parents=True)
    (engine / "pair_nnmtp.cpp").write_text("")
    return tools


def test_lammps_build_takes_its_tools_from_a_pinned_conda_env(tmp_path):
    """By default the build tools come from conda (no apt on a bare Pod): the
    pinned specs reach `conda create`, and a failed create stops before cloning."""
    import shutil
    import subprocess

    import pytest
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash")
    tools = _bare_tools(tmp_path)
    record = tmp_path / "conda_args.txt"
    conda = tools / "conda"
    conda.write_text(f'#!{bash}\necho "$@" > {record}\necho "solver failed" >&2\nexit 1\n')
    conda.chmod(0o755)
    prefix = tmp_path / "build"
    script = Path(__file__).resolve().parent.parent / "scripts" / "build_lammps_nnmtp.sh"
    r = subprocess.run([bash, str(script), "--repo", str(tmp_path / "engine"), "--prefix", str(prefix)],
                       capture_output=True, text=True, env={"PATH": str(tools), "HOME": str(tmp_path / "home")})
    assert r.returncode == 1 and "conda create failed" in r.stderr and "solver failed" in r.stderr, r.stderr
    args = record.read_text()
    for spec in ("cmake=3.31.8", "make=4.4.1", "git=2.56.1", "gxx=13.3.0", "sysroot_linux-64=2.17",
                 "--override-channels -c conda-forge", f"--prefix {prefix / 'lammps_buildtools'}"):
        assert spec in args, (spec, args)
    assert not (prefix / "lammps").exists()

    (tools / "conda").unlink()
    r = subprocess.run([bash, str(script), "--repo", str(tmp_path / "engine"), "--prefix", str(prefix)],
                       capture_output=True, text=True, env={"PATH": str(tools), "HOME": str(tmp_path / "home")})
    assert r.returncode == 1 and "no conda or mamba found" in r.stderr and "--system-tools" in r.stderr


def _engine(tmp_path, magic="NNMTPF"):
    repo = tmp_path / "engine"
    (repo / "ontheflydistill").mkdir(parents=True)
    (repo / "ontheflydistill" / "common.py").write_text(f'MAGIC = b"{magic}"\n')
    return repo


def test_a_stale_default_lammps_is_kept_aside_and_rebuilt(tmp_path, capsys):
    """The default binary predates the engine's model format (reads NNMTP1, the
    engine writes NNMTPF): bootstrap would refuse it, so the campaign renames it
    and the chain rebuilds it (found on a real run, 2026-12-07)."""
    hub, boot, lmp = _hub(tmp_path)
    lmp.write_bytes(b"...pair nnmtp NNMTP1...")
    repo = _engine(tmp_path)
    work = tmp_path / "work"
    assert dc.start(["--teacher", "T", "--structure", "s", "--work", str(work), "--repo", str(repo)],
                    home=hub, lmp=lmp, bootstrap_cmd=[sys.executable, str(boot)]) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["started"] is True and "NNMTPF" in out["lammps"]
    assert not lmp.exists() and len(list(tmp_path.glob("lmp.stale-*"))) == 1
    assert f"build_lammps_nnmtp.sh --repo {repo}" in (work / ".campaign" / "chain.sh").read_text()
    _wait_done(work)


def test_a_current_lammps_is_used_as_is(tmp_path, capsys):
    hub, boot, lmp = _hub(tmp_path)
    lmp.write_bytes(b"...NNMTP1 NNMTPF...")
    work = tmp_path / "work"
    dc.start(["--teacher", "T", "--structure", "s", "--work", str(work), "--repo", str(_engine(tmp_path))],
             home=hub, lmp=lmp, bootstrap_cmd=[sys.executable, str(boot)])
    assert "lammps" not in json.loads(capsys.readouterr().out.strip().splitlines()[-1]) and lmp.exists()
    assert "build_lammps" not in (work / ".campaign" / "chain.sh").read_text()
    _wait_done(work)


def test_a_users_lmp_bin_is_never_touched(tmp_path, capsys):
    hub, boot, lmp = _hub(tmp_path)
    mine = tmp_path / "my_lmp"
    mine.write_bytes(b"NNMTP1")
    repo = _engine(tmp_path)
    for path in (mine, tmp_path / "missing"):
        rc = dc.start(["--teacher", "T", "--structure", "s", "--work", str(tmp_path / f"w_{path.name}"),
                       "--repo", str(repo), "--lmp-bin", str(path)],
                      home=hub, lmp=lmp, bootstrap_cmd=[sys.executable, str(boot)])
        out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert rc == 2 and out["step"] == "lammps" and "--lmp-bin" in out["error"]
    assert mine.read_bytes() == b"NNMTP1" and not (tmp_path / "w_my_lmp" / "run_distill.sh").exists()
    # a current one of the user's is passed through to bootstrap and used by the chain
    mine.write_bytes(b"NNMTPF")
    work = tmp_path / "w_ok"
    dc.start(["--teacher", "T", "--structure", "s", "--work", str(work), "--repo", str(repo), "--lmp-bin", str(mine)],
             home=hub, lmp=lmp, bootstrap_cmd=[sys.executable, str(boot)])
    assert f"--lmp-bin {mine}" in (work / "argv.txt").read_text()
    _wait_done(work)


def test_bootstrap_and_verify_run_in_the_teacher_env(tmp_path, monkeypatch):
    """AGENTS.md runs the campaign with `python3`, which need not have numpy/ase;
    bootstrap and verify need them, so both run with the teacher env's interpreter."""
    py = tmp_path / "envs" / "t" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.symlink_to(sys.executable)
    import oh_my_mlip
    monkeypatch.setattr(oh_my_mlip, "resolve", lambda v: {"python": str(py)} if v == "T" else 1 / 0)
    assert dc.teacher_python("T") == str(py)
    assert dc.teacher_python("unknown") == sys.executable and dc.teacher_python(None) == sys.executable
    assert f"then {py} " in dc.chain_script(tmp_path, "/e", Path(__file__), home=Path("/hub"), python=str(py))


STRICT_BOOT = r'''
import sys, pathlib
sys.path.insert(0, sys.argv[1])
import distill_bootstrap as db
fail = pathlib.Path(sys.argv[2])
a = sys.argv[3:]
w = pathlib.Path(a[a.index("--work") + 1])
db.refuse_unowned_work(w, structure_abs=pathlib.Path("/nonexistent/s.xyz"), heldout_abs=None)  # the real rule
if fail.exists():
    fail.unlink()
    raise SystemExit("teacher env broke")
w.mkdir(parents=True, exist_ok=True)
(w / "run_distill.sh").write_text("mkdir -p run; echo 'done: target reached' > run/.al_status\n")
'''


def test_a_new_work_dir_passes_the_real_bootstrap_rule_and_a_failed_start_can_be_retried(tmp_path, capsys):
    # the campaign's own .campaign/start.lock sits in --work before bootstrap runs
    hub, _, lmp = _hub(tmp_path)
    boot = tmp_path / "strict_boot.py"
    boot.write_text(STRICT_BOOT)
    work = tmp_path / "new_work"
    fail = tmp_path / "fail_once"
    fail.write_text("")
    cmd = [sys.executable, str(boot), str(REPO / "scripts"), str(fail)]
    assert dc.start(["--teacher", "X", "--structure", "s.xyz", "--work", str(work)],
                    home=hub, lmp=lmp, bootstrap_cmd=cmd) == 1
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["step"] == "bootstrap" and "teacher env broke" in out["error"]
    assert sorted(os.listdir(work)) == [".campaign"]
    # the retry, in the same process, takes the lock and bootstraps into the same --work
    assert dc.start(["--teacher", "X", "--structure", "s.xyz", "--work", str(work)],
                    home=hub, lmp=lmp, bootstrap_cmd=cmd) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["started"] is True
    assert _wait_done(work)["al_status"] == "done: target reached"
