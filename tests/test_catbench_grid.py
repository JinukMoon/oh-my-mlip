"""catbench_grid.py: plan -> per-dataset materialisation + campaign (D3 per dataset), resume,
one ranking over all datasets. GPU-free: stub campaign and rank scripts in a temp hub."""
import gzip
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import catbench_grid as cg  # noqa: E402

CAMPAIGN = r'''
import json, sys, pathlib
a = sys.argv[1:]
out = pathlib.Path(a[a.index("--out") + 1])
calls = pathlib.Path(out.parent, "calls.jsonl")
with calls.open("a") as f:
    f.write(json.dumps(a) + "\n")
models = a[a.index("--models") + 1].split(",")
(out / ".campaign").mkdir(parents=True, exist_ok=True)
(out / "report").mkdir(exist_ok=True)
(out / "report" / "mae_table.csv").write_text("MLIP_name,MAE_total\n")
st = {"finished": True, "models": {m: {"status": "ok"} for m in models},
      "steps": {"report": {"returncode": 0}}}
(out / ".campaign" / "status.json").write_text(json.dumps(st))
'''
RANK = r'''
import json, sys, pathlib
a = sys.argv[1:]
out = pathlib.Path(a[a.index("--out") + 1]); out.mkdir(parents=True, exist_ok=True)
(out / "rank.md").write_text(json.dumps([a[i + 1] for i, x in enumerate(a) if x == "--result"]))
'''


def rxn(ads):
    return {"raw": {"star": {"stoi": -1}, f"{ads}star": {"stoi": 1}, "H2gas": {"stoi": -0.5}}}


def test_grid_runs_plan_resumes_and_ranks(tmp_path, monkeypatch, capsys):
    hub = tmp_path / "hub"
    (hub / "scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "catbench_index.py", hub / "scripts")
    (hub / "scripts" / "catbench_campaign.py").write_text(CAMPAIGN)
    (hub / "scripts" / "catbench_rank.py").write_text(RANK)
    monkeypatch.setattr(cg, "HOME", hub)
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("OMM_CATHUB_CACHE", str(cache))
    (cache / "Whole.json.gz").write_bytes(gzip.compress(json.dumps({"Pt16_x -> H*": rxn("H")}).encode()))
    (cache / "Mixed.json.gz").write_bytes(gzip.compress(json.dumps(
        {"Pt16_x -> H*": rxn("H"), "Ru4O8_x -> O*": rxn("O")}).encode()))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"query": {"material": ["metal", "alloy"]}, "selected": [
        {"pubId": "Whole", "d3": False, "action": "use as is"},
        {"pubId": "Mixed", "d3": True, "action": "python3 scripts/catbench_index.py filter ..."}]}))
    out = tmp_path / "grid"
    assert cg.main(["--plan", str(plan), "--models", "A,B", "--out", str(out)]) == 0
    final = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert final["datasets"] == {"Whole": "done", "Mixed_metal_alloy": "done"}
    mixed = json.loads((out / "Mixed_metal_alloy" / "raw_data" / "Mixed_metal_alloy_adsorption.json").read_text())
    assert list(mixed) == ["Pt16_x -> H*"]                     # filtered to metal reactions
    calls = [json.loads(ln) for ln in (out / "calls.jsonl").read_text().splitlines()]
    assert ["--d3" in c for c in calls] == [False, True]
    assert len(json.loads((out / "report" / "rank.md").read_text())) == 2
    # a rerun reuses both datasets and their campaigns
    assert cg.main(["--plan", str(plan), "--models", "A,B", "--out", str(out)]) == 0
    final = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert set(final["datasets"].values()) == {"cached"}
    assert len((out / "calls.jsonl").read_text().splitlines()) == 2
    cg.main(["report", "--out", str(out)])
    table = capsys.readouterr().out
    assert "| Mixed_metal_alloy | on | ok | ok |" in table
