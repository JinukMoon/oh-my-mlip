"""catbench_vasp_build.py: exact gas balance, refusals (unresolved, unbalanced, dependent
basis), energies from the candidates record, a JSON that loads under catbench."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
np = pytest.importorskip("numpy")
import catbench_vasp_build as vb  # noqa: E402
import catbench_vasp_candidates as vc  # noqa: E402


def test_balance_is_exact_and_unique():
    basis = {"gas:H2": {"H": 2}, "gas:H2O": {"H": 2, "O": 1}}
    assert vb.solve_coeffs({"H": 1}, basis) == ({"gas:H2": -0.5}, None)
    assert vb.solve_coeffs({"O": 1, "H": 1}, basis) == ({"gas:H2": 0.5, "gas:H2O": -1.0}, None)
    assert vb.solve_coeffs({"O": -1}, basis) == ({"gas:H2": -1.0, "gas:H2O": 1.0}, None)   # O vacancy
    c, why = vb.solve_coeffs({"C": 1, "O": 1}, basis)
    assert c is None and "cannot balance" in why
    c, why = vb.solve_coeffs({"H": 1}, {**basis, "gas:H4O2": {"H": 4, "O": 2}})
    assert c is None and "not independent" in why


def calc(root, rel, symbols, positions, e0, oszicar=True):
    d = root / rel
    d.mkdir(parents=True)
    names = list(dict.fromkeys(symbols))
    counts = [symbols.count(s) for s in names]
    lines = ["x", "1.0", "10 0 0", "0 10 0", "0 0 30", " ".join(names), " ".join(map(str, counts)), "Cartesian"]
    for s in names:
        lines += [" ".join(map(str, p)) for sym, p in zip(symbols, positions) if sym == s]
    (d / "CONTCAR").write_text("\n".join(lines) + "\n")
    if oszicar:
        (d / "OSZICAR").write_text(f"   1 F= {e0} E0= {e0}  d E =0  mag= 0.0\n")
    else:
        (d / vc.SUMMARY).write_text(json.dumps({"E0": e0, "mag": 0.0}))


def tree(tmp_path):
    src = tmp_path / "raw"
    slab = [(0, 0, 10), (2.5, 0, 10), (0, 2.5, 10), (2.5, 2.5, 10)]
    calc(src, "s/bare", ["Pt"] * 4, slab, -20.0)
    calc(src, "s/OH", ["Pt"] * 4 + ["O", "H"], slab + [(0, 0, 12), (0, 0, 13)], -30.0, oszicar=False)
    calc(src, "s/H", ["Pt"] * 4 + ["H"], slab + [(1, 1, 11.5)], -24.0)
    calc(src, "s/H_again", ["Pt"] * 4 + ["H"], slab + [(1.2, 1, 11.5)], -24.1)
    calc(src, "gas/H2", ["H", "H"], [(5, 5, 5), (5, 5, 5.74)], -6.8)
    calc(src, "gas/H2O", ["O", "H", "H"], [(5, 5, 5), (5.76, 5, 5.59), (4.24, 5, 5.59)], -14.2)
    out = tmp_path / "cand.json"
    assert vc.main(["--source", str(src), "--slab", "/bare$", "--out", str(out)]) == 0
    return out


def test_builds_a_loadable_json_and_refuses_unresolved(tmp_path):
    pytest.importorskip("ase")
    pytest.importorskip("catbench")
    from catbench.utils.data_utils import load_catbench_json
    cand = tree(tmp_path)
    args = ["--candidates", str(cand), "--basis", "gas:H2", "--basis", "gas:H2O", "--name", "t"]
    # the H group has two adslab candidates and no pick: refused, nothing written
    assert vb.main(args + ["--out", str(tmp_path / "a" / "t.json")]) == 1
    assert not (tmp_path / "a").exists()
    out = tmp_path / "b" / "t.json"
    assert vb.main(args + ["--out", str(out), "--skip-unresolved"]) == 0
    data = load_catbench_json(str(out))
    (tag, rxn), = [(k, v) for k, v in data.items() if not k.startswith("_")]
    assert tag == "Pt4_H2O(g) + * -> OH* + 0.5H2(g)"
    assert {k: v["stoi"] for k, v in rxn["raw"].items()} == {"star": -1, "OHstar": 1, "H2gas": 0.5, "H2Ogas": -1.0}
    # the OH energy came from OUTCAR.summary.json (no OSZICAR in that folder)
    assert rxn["ref_ads_eng"] == pytest.approx(-30.0 + 20.0 + 0.5 * -6.8 + 14.2)
    assert sorted(rxn["adsorbate_indices"]) == [4, 5]
    prov = json.loads((tmp_path / "b" / "t.provenance.json").read_text())
    assert prov["reactions"][tag]["adslab"] == "s/OH" and "slab_mag" in prov["reactions"][tag]
    assert prov["reactions"][tag]["adslab"] == "s/OH" and len(prov["skipped_unresolved"]) == 1
    # never overwrites
    assert vb.main(args + ["--out", str(out), "--skip-unresolved"]) == 2


def test_a_reference_with_other_settings_is_refused(tmp_path):
    pytest.importorskip("ase")
    pytest.importorskip("catbench")
    cand = tree(tmp_path)
    r = json.loads(cand.read_text())
    for gg in r["gas_groups"]:
        if gg["id"] == "gas:H2O":
            gg["candidates"][0]["settings"] = {**gg["candidates"][0]["settings"], "IVDW": "11"}   # a D3 run
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(r))
    args = ["--candidates", str(bad), "--basis", "gas:H2", "--basis", "gas:H2O", "--name", "t", "--skip-unresolved"]
    assert vb.main(args + ["--out", str(tmp_path / "x" / "t.json")]) == 1
    assert not (tmp_path / "x").exists()


def test_reference_settings_rule():
    rxn = {"ENCUT": "400", "GGA": "PE", "ISPIN": "2", "IVDW": "12", "U": "Mn:3.9"}
    assert vb.ref_mismatch(rxn, {**rxn, "ISPIN": "1", "U": "-"}, {"H": 2}) == {}          # H2: no spin, no U
    assert "IVDW" in vb.ref_mismatch(rxn, {**rxn, "IVDW": "0"}, {"H": 2})
    assert "U[Mn]" in vb.ref_mismatch(rxn, {**rxn, "U": "-"}, {"Mn": 1, "O": 2})       # a Mn reference needs the same U


def test_a_pick_from_another_group_is_refused_everywhere(tmp_path):
    pytest.importorskip("ase")
    pytest.importorskip("catbench")
    cand = tree(tmp_path)
    r = json.loads(cand.read_text())
    h = next(g for g in r["groups"] if g["adsorbate"] == "H")
    # through the candidates step: the cross-group pick is an error and is not stored
    picks = tmp_path / "picks.json"
    picks.write_text(json.dumps({h["id"]: {"slab": "s/bare", "adslab": "s/OH"}}))
    out = tmp_path / "c_bad.json"
    assert vc.main(["--source", str(tmp_path / "raw"), "--slab", "/bare$", "--pick", str(picks), "--out", str(out)]) == 1
    bad = json.loads(out.read_text())
    assert bad["pick_errors"] and not next(g for g in bad["groups"] if g["id"] == h["id"]).get("picked")
    args = ["--basis", "gas:H2", "--basis", "gas:H2O", "--name", "t", "--skip-unresolved"]
    assert vb.main(["--candidates", str(out), *args, "--out", str(tmp_path / "a" / "t.json")]) == 1
    assert not (tmp_path / "a").exists()
    # a hand-edited candidates file that skips that check: the builder checks the pick itself
    h["picked"] = {"slab": "s/bare", "adslab": "s/OH"}
    edited = tmp_path / "c_edited.json"
    edited.write_text(json.dumps(r))
    assert vb.main(["--candidates", str(edited), *args, "--out", str(tmp_path / "b" / "t.json")]) == 1
    assert not (tmp_path / "b").exists()


def test_reaction_names_carry_the_adsorbate_for_the_category_tables(tmp_path):
    pytest.importorskip("ase")
    pytest.importorskip("catbench")
    import catbench_index as ci
    cand = tree(tmp_path)
    r = json.loads(cand.read_text())
    h = next(g for g in r["groups"] if g["adsorbate"] == "H")
    picks = tmp_path / "picks.json"
    picks.write_text(json.dumps({h["id"]: {"slab": "s/bare", "adslab": "s/H"}}))
    good = tmp_path / "c_good.json"
    assert vc.main(["--source", str(tmp_path / "raw"), "--slab", "/bare$", "--pick", str(picks), "--out", str(good)]) == 0
    out = tmp_path / "o" / "t.json"
    assert vb.main(["--candidates", str(good), "--basis", "gas:H2", "--basis", "gas:H2O", "--name", "t",
                    "--out", str(out)]) == 0
    keys = sorted(k for k in json.loads(out.read_text()) if not k.startswith("_"))
    assert keys == ["Pt4_0.5H2(g) + * -> H*", "Pt4_H2O(g) + * -> OH* + 0.5H2(g)"]
    assert [ci.fields_from_key(k)["family"] for k in keys] == ["H", "O"]
    assert vb.reaction_name("Ru16O32", "vac_O", {"gas:H2": -1.0, "gas:H2O": 1.0}) == "Ru16O32_H2(g) + * -> vac_O* + H2O(g)"


def test_reaction_names_put_released_gases_on_the_product_side():
    import catbench_index as ci
    cases = {("Pt16", "OH", (("gas:H2", 0.5), ("gas:H2O", -1.0))): ("Pt16_H2O(g) + * -> OH* + 0.5H2(g)", "O"),
             ("Ru16O32", "vac_O", (("gas:H2", -1.0), ("gas:H2O", 1.0))): ("Ru16O32_H2(g) + * -> vac_O* + H2O(g)", "vacancy"),
             ("Pt60", "C2H4", (("gas:CH4", -2.0), ("gas:H2", 2.0))): ("Pt60_2CH4(g) + * -> C2H4* + 2H2(g)", "C2+")}
    for (slab, ads, coeff), (name, fam) in cases.items():
        assert vb.reaction_name(slab, ads, dict(coeff)) == name
        assert ci.fields_from_key(name)["adsorbate"] == ads and ci.fields_from_key(name)["family"] == fam
        assert ci.fields_from_key(name + "_1")["family"] == fam
