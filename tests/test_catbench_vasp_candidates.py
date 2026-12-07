"""catbench_vasp_candidates.py: grouping by cell/settings/composition, slab rule, scoping,
prefer and explicit picks; never a silent choice."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import catbench_vasp_candidates as vc  # noqa: E402


def calc(root: Path, rel: str, species: dict, e0: float, cell=10.0, incar="ENCUT = 400\nISPIN = 2\n"):
    d = root / rel
    d.mkdir(parents=True)
    names, counts = " ".join(species), " ".join(str(v) for v in species.values())
    (d / "CONTCAR").write_text(f"x\n1.0\n{cell} 0 0\n0 {cell} 0\n0 0 30\n{names}\n{counts}\nDirect\n")
    (d / "OSZICAR").write_text(f"   1 F= {e0} E0= {e0}  d E =0  mag= 1.0\n")
    if incar is not None:
        (d / "INCAR").write_text(incar)


def tree(tmp_path):
    src = tmp_path / "raw"
    calc(src, "final/bare", {"Pt": 16}, -100.0)
    calc(src, "final/OH", {"Pt": 16, "O": 1, "H": 1}, -110.0)
    calc(src, "final/O", {"Pt": 16, "O": 1}, -105.0)
    calc(src, "old/bare", {"Pt": 16}, -100.1)                       # a repeat of the clean slab
    calc(src, "other_cell/bare", {"Pt": 16}, -99.0, cell=11.0)      # same formula, other cell
    calc(src, "other_cell/O", {"Pt": 16, "O": 1}, -104.0, cell=11.0)
    calc(src, "final/O_rpbe", {"Pt": 16, "O": 1}, -104.5, incar="ENCUT = 400\nISPIN = 2\nGGA = RP\n")
    calc(src, "gas/H2O", {"H": 2, "O": 1}, -14.2)
    calc(src, "gas/H2O_zpe", {"H": 2, "O": 1}, -14.1)
    return src


def run(tmp_path, *extra):
    out = tmp_path / f"c{len(list(tmp_path.glob('c*.json')))}.json"
    rc = vc.main(["--source", str(tmp_path / "raw"), "--out", str(out), *extra])
    return rc, json.loads(out.read_text())


def test_groups_cells_settings_and_repeats(tmp_path):
    tree(tmp_path)
    rc, r = run(tmp_path, "--slab", "/bare$")
    assert rc == 0
    keyed = {(g["slab_formula"], g["adsorbate"], len(g["slab_candidates"])): g for g in r["groups"]}
    # Pt16 + O in the 10 A cell: two clean-slab candidates (final, old) -> needs a pick
    g = next(g for g in r["groups"] if g["adsorbate"] == "O" and len(g["slab_candidates"]) == 2)
    assert g["needs_pick"] and {c["path"] for c in g["slab_candidates"]} == {"final/bare", "old/bare"}
    # the other cell is its own group, never mixed with the 10 A one
    assert any(g["adsorbate"] == "O" and [c["path"] for c in g["slab_candidates"]] == ["other_cell/bare"]
               for g in r["groups"])
    # a different GGA is never paired, only listed
    assert any(m["adslab"] == "final/O_rpbe" and "GGA" in m["differ"] for m in r["settings_differ"])
    assert ("Pt16", "OH", 2) in keyed
    assert r["gas_groups"][0]["needs_pick"] and r["counts"]["gas_needs_pick"] == 1


def test_without_a_slab_rule_sequential_steps_are_listed(tmp_path):
    tree(tmp_path)
    _, r = run(tmp_path)
    assert any(g["slab_formula"] == "OPt16" and g["adsorbate"] == "H" for g in r["groups"])   # O* -> OH*


def test_within_prefer_and_picks(tmp_path):
    tree(tmp_path)
    _, r = run(tmp_path, "--slab", "/bare$", "--within", "final", "--within", "gas")
    assert r["counts"]["needs_pick"] == 0 and r["counts"]["groups"] == 2
    _, r = run(tmp_path, "--slab", "/bare$", "--prefer", "final/")
    assert all(g.get("picked", {}).get("slab", "final/bare") == "final/bare" for g in r["groups"]
               if g["needs_pick"])
    gid = next(g["id"] for g in r["groups"] if g["needs_pick"])
    picks = tmp_path / "p.json"
    picks.write_text(json.dumps({gid: {"slab": "old/bare", "adslab": "final/O"}, "gas:H2O": "gas/H2O"}))
    rc, r = run(tmp_path, "--slab", "/bare$", "--pick", str(picks))
    assert rc == 0 and r["counts"]["gas_needs_pick"] == 0
    picks.write_text(json.dumps({gid: {"slab": "nowhere", "adslab": "final/O"}}))
    rc, r = run(tmp_path, "--slab", "/bare$", "--pick", str(picks))
    assert rc == 1 and "not one of its candidates" in r["pick_errors"][0]


def test_u_is_compared_per_element(tmp_path):
    src = tmp_path / "raw"
    calc(src, "a/bare", {"O": 32, "Ru": 16}, -1.0, incar="LDAU = .TRUE.\nLDAUU = 0 0\n")
    calc(src, "a/OH", {"O": 33, "Ru": 16, "H": 1}, -2.0, incar="LDAU = .TRUE.\nLDAUU = 0 0 0\n")
    calc(src, "b/bare", {"O": 32, "Ru": 16}, -1.0, incar="LDAU = .TRUE.\nLDAUU = 0 2\n")
    _, r = run(tmp_path, "--slab", "/bare$")
    g = next(g for g in r["groups"] if g["adsorbate"] == "OH")
    assert [c["path"] for c in g["slab_candidates"]] == ["a/bare"]      # U on Ru differs: not paired
    assert any(m["slab"] == "b/bare" and m["differ"]["U"] == ["Ru:2", "-"] for m in r["settings_differ"])


def test_symlinks_are_not_followed_and_out_is_not_overwritten(tmp_path):
    src = tree(tmp_path)
    (src / "link").symlink_to(src / "final")
    rc, r = run(tmp_path, "--slab", "/bare$")
    assert not any(c["path"].startswith("link") for g in r["groups"] for c in g["slab_candidates"])
    out = tmp_path / "taken.json"
    out.write_text("{}")
    assert vc.main(["--source", str(src), "--out", str(out)]) == 2


def test_energy_from_outcar_and_calcs_without_energy_are_listed(tmp_path):
    src = tmp_path / "raw"
    calc(src, "a/bare", {"Pt": 16}, -100.0)
    calc(src, "a/H", {"Pt": 16, "H": 1}, -104.0)
    (src / "a/H/OSZICAR").unlink()
    (src / "a/H/OUTCAR").write_text(
        "  energy  without entropy=     -103.9  energy(sigma->0) =     -103.95\n"
        " number of electron     177.0 magnetization       0.5\n"
        "  energy  without entropy=     -104.1  energy(sigma->0) =     -104.05\n")
    calc(src, "a/OH", {"Pt": 16, "O": 1, "H": 1}, -110.0)
    (src / "a/OH/OSZICAR").unlink()
    _, r = run(tmp_path, "--slab", "/bare$")
    g = next(g for g in r["groups"] if g["adsorbate"] == "H")
    assert g["adslab_candidates"][0]["E0"] == -104.05
    assert {"path": "a/OH", "reason": "no OSZICAR or OUTCAR (no energy)"} in r["skipped"]


def test_any_nonmetal_or_foreign_adsorbate_pairs_and_large_molecules_are_gases(tmp_path):
    src = tmp_path / "raw"
    calc(src, "s/bare", {"Rh": 36}, -200.0)
    calc(src, "s/C3H7", {"Rh": 36, "C": 3, "H": 7}, -260.0)
    calc(src, "s/Li2S4", {"Rh": 36, "Li": 2, "S": 4}, -230.0)
    calc(src, "s/Rh_more", {"Rh": 37}, -205.0)                 # a Rh adatom on Rh: not an adsorbate
    calc(src, "gas/C3H8", {"C": 3, "H": 8}, -55.0, cell=20.0)
    _, r = run(tmp_path, "--slab", "/bare$")
    assert {g["adsorbate"] for g in r["groups"]} == {"C3H7", "Li2S4"}
    assert [g["formula"] for g in r["gas_groups"]] == ["C3H8"]


def test_references_with_a_slab_rule_include_molecules_with_metals_foreign_to_the_slab(tmp_path):
    src = tmp_path / "raw"
    calc(src, "s/bare", {"Pt": 16}, -100.0)
    calc(src, "s/Li2S4", {"Pt": 16, "Li": 2, "S": 4}, -130.0)
    calc(src, "ref/Li2S4", {"Li": 2, "S": 4}, -25.0, cell=20.0)
    calc(src, "ref/S8", {"S": 8}, -33.0, cell=20.0)
    _, r = run(tmp_path, "--slab", "/bare$")
    assert sorted(g["formula"] for g in r["gas_groups"]) == ["Li2S4", "S8"]
    assert [g["adsorbate"] for g in r["groups"]] == ["Li2S4"]


def test_energy_from_an_archived_outcar_summary(tmp_path):
    src = tmp_path / "raw"
    calc(src, "a/bare", {"Pt": 16}, -100.0)
    calc(src, "a/H", {"Pt": 16, "H": 1}, -104.0)
    (src / "a/H/OSZICAR").unlink()
    (src / "a/H" / vc.SUMMARY).write_text(json.dumps({"E0": -104.5, "mag": 0.0, "sha256": "x"}))
    _, r = run(tmp_path, "--slab", "/bare$")
    g = next(g for g in r["groups"] if g["adsorbate"] == "H")
    assert g["adslab_candidates"][0]["E0"] == -104.5


def test_kpoints_and_smearing_are_part_of_the_pairing(tmp_path):
    src = tmp_path / "raw"
    calc(src, "a/bare", {"Pt": 16}, -100.0)
    calc(src, "a/H", {"Pt": 16, "H": 1}, -104.0)
    calc(src, "b/bare", {"Pt": 16}, -100.2)                        # same cell, other k-mesh
    calc(src, "a/H_smear", {"Pt": 16, "H": 1}, -104.1, incar="ENCUT = 400\nISPIN = 2\nISMEAR = 1\nSIGMA = 0.2\n")
    for rel, mesh in (("a/bare", "4 4 1"), ("a/H", "4 4 1"), ("b/bare", "3 3 1"), ("a/H_smear", "4 4 1")):
        (src / rel / "KPOINTS").write_text(f"k\n0\nGamma\n{mesh}\n")
    _, r = run(tmp_path, "--slab", "/bare$")
    h = [g for g in r["groups"] if g["adsorbate"] == "H"]
    # b/bare (3x3x1) never pairs with a 4x4x1 adslab; ISMEAR/SIGMA differences are listed, not paired
    assert [[c["path"] for c in g["slab_candidates"]] for g in h] == [["a/bare"]]
    assert [c["path"] for c in h[0]["adslab_candidates"]] == ["a/H"]
    differ = {(m["slab"], m["adslab"]): set(m["differ"]) for m in r["settings_differ"]}
    assert differ[("b/bare", "a/H")] == {"KPOINTS"}
    assert {"ISMEAR", "SIGMA"} <= differ[("a/bare", "a/H_smear")]


def test_within_and_prefer_match_whole_folders(tmp_path):
    src = tmp_path / "raw"
    calc(src, "final/bare", {"Pt": 16}, -100.0)
    calc(src, "final/H", {"Pt": 16, "H": 1}, -104.0)
    calc(src, "final_old/H", {"Pt": 16, "H": 1}, -104.2)
    _, r = run(tmp_path, "--slab", "/bare$", "--within", "final")
    assert r["counts"]["calcs"] == 2                                  # final_old/ is not under final
    _, r = run(tmp_path, "--slab", "/bare$", "--prefer", "final")
    g = next(g for g in r["groups"] if g["adsorbate"] == "H")
    assert g["picked"]["adslab"] == "final/H"


def test_every_candidate_says_how_its_run_ended(tmp_path):
    src = tmp_path / "raw"
    calc(src, "s/bare", {"Pt": 16}, -100.0, incar="ENCUT = 400\nNSW = 100\nIBRION = 2\n")   # 1 step < NSW
    calc(src, "s/H", {"Pt": 16, "H": 1}, -104.0, incar="ENCUT = 400\nNSW = 1\nIBRION = 2\n")  # 1 step = NSW
    calc(src, "s/O", {"Pt": 16, "O": 1}, -105.0, incar="ENCUT = 400\nNSW = 0\n")
    calc(src, "s/OH", {"Pt": 16, "O": 1, "H": 1}, -110.0, incar="ENCUT = 400\nNSW = 300\nIBRION = 2\n")
    (src / "s/OH/OSZICAR").unlink()
    (src / "s/OH" / vc.SUMMARY).write_text(json.dumps({"E0": -110.0, "mag": 0.0, "reached_required_accuracy": False}))
    calc(src, "s/CO", {"Pt": 16, "C": 1, "O": 1}, -120.0, incar="ENCUT = 400\nNSW = 300\nIBRION = 2\n")
    (src / "s/CO/OSZICAR").unlink()
    (src / "s/CO/OUTCAR").write_text("  energy(sigma->0) =     -120.0\n reached required accuracy - stopping\n")
    calcs, _ = vc.scan(src)
    assert {c["path"]: c["run"] for c in calcs} == {"s/bare": "stopped_before_NSW", "s/H": "single_point",
                                                     "s/O": "single_point", "s/OH": "hit_NSW", "s/CO": "converged"}


def test_kspacing_splits_pairs_only_when_set(tmp_path):
    src = tmp_path / "raw"
    calc(src, "s/bare", {"Pt": 16}, -100.0, incar="ENCUT = 400\nKSPACING = 0.3\n")
    calc(src, "s/H", {"Pt": 16, "H": 1}, -104.0, incar="ENCUT = 400\nKSPACING = 0.5\n")
    _, r = run(tmp_path, "--slab", "/bare$")
    assert not r["groups"] and r["settings_differ"][0]["differ"] == {"KSPACING": ["0.3", "0.5"]}
    assert "KSPACING" not in vc.settings_sig({"ENCUT": "400"})   # absent: ids unchanged
