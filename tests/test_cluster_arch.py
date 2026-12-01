"""scripts/cluster_arch.py: the GPU arch for a login-node install, read from SLURM
(fake sinfo output), and the GPU-job path of setup_sweep. GPU-free."""
import importlib.util
import json
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import cluster_arch  # noqa: E402

_SPEC = importlib.util.spec_from_file_location("setup_sweep", REPO / "scripts" / "setup_sweep.py")
sweep_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sweep_mod)


def _detect(sinfo_text, partition=None, gpu_arch=None, env=None, local=None, slurm=True):
    calls = []

    def run(cmd, **_kw):
        calls.append(cmd)
        return SimpleNamespace(stdout=sinfo_text, returncode=0)
    out = cluster_arch.detect(partition, gpu_arch, env=env or {}, run=run,
                              which=lambda n: "/usr/bin/sinfo" if slurm else None, host_arch=lambda: local)
    return out, calls


def test_type_names_map_to_archs():
    cases = {"a100": "sm80", "A100_80GB": "sm80", "nvidia_a100-sxm4-40gb": "sm80", "h100": "sm90",
             "gh200": "sm90", "a6000": "sm86", "rtx_a5000": "sm86", "a40": "sm86", "a10": "sm86",
             "l40s": "sm89", "l40": "sm89", "l4": "sm89", "rtx4090": "sm89", "a4000": "sm86",
             "v100": "sm70", "b200": "sm100", "rtx_pro_6000": "sm120", "mi250": None}
    for name, sm in cases.items():
        assert cluster_arch.type_to_sm(name) == sm, name


def test_parse_sinfo_gres():
    text = ("gpu*|gpu:a100:4(S:0-1)\nbig|gpu:h100:8,shard:h100:16\ncpu|(null)\nold|gpu:2\n")
    assert cluster_arch.parse_sinfo(text) == {"a100": ["gpu"], "h100": ["big"], "": ["old"]}


def test_single_gpu_type_is_used_and_recorded():
    out, calls = _detect("gpu*|gpu:a100:4(S:0-1)\ngpu2|gpu:a100:8\ncpu|(null)\n")
    assert out["state"] == "single" and out["arch"] == "sm80" and out["gpu_job"] is True
    assert out["gres_type"] == "a100" and out["partition"] is None   # two partitions: none forced
    assert calls == [["sinfo", "-h", "-o", "%P|%G"]]


def test_several_types_or_unknown_or_untyped_ask_one_question():
    for text in ("a|gpu:a100:4\nb|gpu:h100:4\n", "a|gpu:mi250:4\n", "a|gpu:4\n", ""):
        out, _ = _detect(text)
        assert out["state"] == "choice" and out["arch"] is None, text
        assert "question" in out["question"] and "--gpu-arch" in out["question"]["answer_with"]
    out, _ = _detect("a|gpu:a100:4\nb|gpu:h100:4\n")
    assert [c["arch"] for c in out["question"]["choices"]] == ["sm80", "sm90"]


def test_partition_narrows_sinfo():
    out, calls = _detect("big|gpu:h100:8\n", partition="big")
    assert calls == [["sinfo", "-h", "-o", "%P|%G", "-p", "big"]]
    assert out["state"] == "single" and out["arch"] == "sm90" and out["partition"] == "big"


def test_explicit_local_and_no_gpu():
    out, calls = _detect("x|gpu:a100:1\n", gpu_arch="sm_90")
    assert out == {"state": "given", "arch": "sm90", "gpu_job": True, "partition": None, "source": "--gpu-arch"}
    assert calls == []
    out, _ = _detect("", env={"OMM_INSTALL_ARCH": "sm86"}, slurm=False)
    assert out["state"] == "given" and out["gpu_job"] is False
    out, _ = _detect("", gpu_arch="ampere")
    assert out["state"] == "invalid"
    out, _ = _detect("x|gpu:a100:1\n", local="sm89")
    assert out["state"] == "local" and out["gpu_job"] is False
    out, _ = _detect("", slurm=False)
    assert out["state"] == "no_gpu"


# --- setup_sweep on a login node --------------------------------------------

def _script(path: Path, body: str) -> str:
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def test_login_node_sweep_installs_then_writes_the_gpu_verify_job(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_fake-token-for-gating-only")
    monkeypatch.setenv("OMM_SHARED_CACHE_ROOT", "/proj/cache")
    home = tmp_path
    (home / "models.json").write_text(json.dumps({
        "_meta": {}, "NequIP": {"env": "nequip", "versions": {"N-1": {}}},
        "MACE": {"env": "mace", "versions": {"M-1": {}}}}))
    calls = tmp_path / "calls.txt"
    install = _script(tmp_path / "i.sh", f'echo "install $1" >> {calls}; '
                      'if [ "$1" = nequip ]; then echo "  no usable GPU on this host: e.g. as the first step of the GPU job:"; '
                      'echo "    /envs/nequip/bin/python /hub/scripts/prepare_nequip_weights.py --target-root /hub/models/nequip"; fi')
    verify = _script(tmp_path / "v.sh", f'echo "verify $*" >> {calls}')
    structure = tmp_path / "Cu4.vasp"
    structure.write_text("x\n")
    gpu = {"state": "single", "arch": "sm80", "gpu_job": True, "gres_type": "a100", "partition": "gpu"}
    ledger = tmp_path / "l.jsonl"
    sweep_mod.sweep(["N-1", "M-1"], home, ledger, [install], [verify], min_free_gb=0, structure=structure,
                    gpu=gpu, account="proj123")
    assert calls.read_text().splitlines() == ["install nequip", "install mace"]   # nothing verified here
    summary = json.loads((tmp_path / "l" / "summary.json").read_text())
    assert summary["counts"] == {"awaiting_gpu_job": 2} and summary["finished"] is True
    job = tmp_path / "l" / "gpu_verify_job.sh"
    assert summary["next"][0] == f"sbatch {job}"
    assert summary["next"][1].endswith(f"report --wait --ledger {tmp_path / 'l' / 'gpu_verify.jsonl'}")
    text = job.read_text()
    assert "#SBATCH --gres=gpu:a100:1" in text and "#SBATCH --partition=gpu" in text
    assert "#SBATCH --account=proj123" in text
    assert "export OMM_SHARED_CACHE_ROOT=/proj/cache" in text and f"export OH_MY_MLIP_HOME={home}" in text
    body = text.splitlines()
    compile_at = body.index("/envs/nequip/bin/python /hub/scripts/prepare_nequip_weights.py --target-root /hub/models/nequip")
    verify_line = next(i for i, ln in enumerate(body) if "--verify-only" in ln)
    assert compile_at < verify_line and "--targets N-1,M-1" in body[verify_line]
    assert f"--structure {structure}" in body[verify_line]
    assert subprocess.run(["bash", "-n", str(job)]).returncode == 0
    prov = json.loads((tmp_path / "l" / "provenance.json").read_text())
    assert prov["gpu_arch"]["arch"] == "sm80"
    last = json.loads(sweep_mod.report(ledger).splitlines()[-1])
    assert last["next"] == summary["next"]


def test_verify_only_skips_install(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_fake-token-for-gating-only")
    (tmp_path / "models.json").write_text(json.dumps({"_meta": {}, "MACE": {"env": "mace", "versions": {"M-1": {}}}}))
    calls = tmp_path / "calls.txt"
    install = _script(tmp_path / "i.sh", f'echo "install $1" >> {calls}')
    verify = _script(tmp_path / "v.sh", f'echo "verify $*" >> {calls}; echo \'{{"pass": true, "degraded": false}}\'')
    sweep_mod.sweep(["M-1"], tmp_path, tmp_path / "g.jsonl", [install], [verify], min_free_gb=0, verify_only=True)
    assert calls.read_text().splitlines() == ["verify M-1 --json"]
    assert json.loads((tmp_path / "g" / "summary.json").read_text())["counts"] == {"verified": 1}


def test_cli_stops_with_one_question_when_the_arch_is_ambiguous(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OH_MY_MLIP_HOME", str(tmp_path))
    (tmp_path / "models.json").write_text(json.dumps({"_meta": {}, "MACE": {"env": "mace", "versions": {"M-1": {}}}}))
    choice = {"state": "choice", "arch": None, "gpu_job": True, "types": {"a100": {}, "h100": {}},
              "question": {"question": "which?", "choices": [], "answer_with": "--gpu-arch smNN"}}
    monkeypatch.setattr(sweep_mod.cluster_arch, "detect", lambda *a, **k: choice)
    monkeypatch.setattr(sys, "argv", ["setup_sweep.py", "--targets", "M-1"])
    assert sweep_mod.main() == 3
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["needs_answer"] is True and out["question"] == "which?"
    assert not (tmp_path / ".sweep").exists() or not list((tmp_path / ".sweep").glob("*.jsonl"))
