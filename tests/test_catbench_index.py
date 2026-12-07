"""catbench_index.py: field parsing, category rule, search, filter, deterministic build."""
import gzip
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import catbench_index as ci  # noqa: E402


def rxn(ads_key, gases=("H2",)):
    raw = {"star": {"stoi": -1, "ref": "a"}, f"{ads_key}star": {"stoi": 1, "ref": "b"}}
    for g in gases:
        raw[f"{g}gas"] = {"stoi": -0.5, "ref": "c"}
    return {"raw": raw, "ref_ads_eng": 0.1, "adsorbate_indices": [0]}


DATA = {
    "Pt16_0.5H2(g) + * -> H*": rxn("H"),
    "Cu12Pt4_H2O(g) - 0.5H2(g) + * -> OH*": rxn("OH", ("H2O", "H2")),
    "Ru4O8_H2O(g) - H2(g) + * -> O*": rxn("O", ("H2O", "H2")),
    "Ru4O8_2H2O(g) - 1.5H2(g) + * -> HO2*": rxn("HO2", ("H2O", "H2")),
    "Ni9S8_H2S(g) - 0.5H2(g) + * -> HS*": rxn("HS", ("H2S", "H2")),
    "Cu16_CO(g) + * -> CO*": rxn("CO", ("CO",)),
    "Cu16_2CO(g) + * -> C2O2*": rxn("C2O2", ("CO",)),
    "Ag16_0.5N2(g) + * -> N*": rxn("N", ("N2",)),
    "Pt16_Pt(g) + * -> Pt*": rxn("Pt", ()),
    "Pt16_O2(g) + * -> OstarO*": rxn("OstarO", ("O2",)),
}


def test_parse_formula_rejects_names():
    assert ci.parse_formula("Cu12Pt4O8") == {"Cu": 12, "Pt": 4, "O": 8}
    assert ci.parse_formula("bridge") == {}
    assert ci.parse_formula("") == {}


@pytest.mark.parametrize("key,material,ads,fam", [
    ("Pt16_0.5H2(g) + * -> H*", "metal", "H", "H"),
    ("Cu12Pt4_H2O(g) - 0.5H2(g) + * -> OH*", "alloy", "OH", "O"),
    ("Ru4O8_2H2O(g) - 1.5H2(g) + * -> HO2*", "oxide", "OOH", "O"),
    ("Ni9S8_H2S(g) - 0.5H2(g) + * -> HS*", "sulfide", "HS", "S"),
    ("Cu16_CO(g) + * -> CO*", "metal", "CO", "C1"),
    ("Cu16_2CO(g) + * -> C2O2*", "metal", "C2O2", "C2+"),
    ("Ag16_0.5N2(g) + * -> N*", "metal", "N", "N"),
    ("Pt16_Pt(g) + * -> Pt*", "metal", "Pt", "adatom"),
    ("Pt16_O2(g) + * -> OstarO*", "metal", "O2", "O"),
])
def test_reaction_fields(key, material, ads, fam):
    f = ci.reaction_fields(key, DATA[key])
    assert (f["material"], f["adsorbate"], f["family"]) == (material, ads, fam)


def test_oh_and_ho_are_one_adsorbate():
    assert ci.adsorbate_name(ci.parse_formula("OH")) == ci.adsorbate_name(ci.parse_formula("HO")) == "OH"


def test_material_class_rules():
    assert ci.material_class(ci.parse_formula("Pt16H4")) == "metal+H"
    assert ci.material_class(ci.parse_formula("H81Ti36")) == "metal+H"
    assert ci.material_class(ci.parse_formula("Cu3Pt")) == "alloy"
    assert ci.material_class(ci.parse_formula("Mo4S4N2")) == "mixed-anion"
    assert ci.material_class(ci.parse_formula("C44N3OSc")) == "mixed-anion"


@pytest.fixture
def cache(tmp_path):
    c = tmp_path / "cache"
    c.mkdir()
    (c / "PubA.json.gz").write_bytes(gzip.compress(json.dumps(DATA).encode()))
    (c / "PubB.json.gz").write_bytes(gzip.compress(json.dumps(
        {k: v for k, v in DATA.items() if k.startswith("Ru4O8")}).encode()))
    ids = tmp_path / "ids.txt"
    ids.write_text("PubB\nPubA\nPubMissing\n")
    return c, ids


def test_build_is_deterministic_and_records_missing(cache, tmp_path):
    c, ids = cache
    out = tmp_path / "idx.json"
    assert ci.main(["build", "--pubids", str(ids), "--cache", str(c), "--out", str(out)]) == 0
    first = out.read_bytes()
    assert ci.main(["check", "--pubids", str(ids), "--cache", str(c), "--index", str(out)]) == 0
    idx = json.loads(first)
    assert idx["missing"] == ["PubMissing"]
    assert [d["pubId"] for d in idx["datasets"]] == ["PubB", "PubA"]
    assert all(len(d["source"]["sha256"]) == 64 for d in idx["datasets"])
    out.write_text(first.decode().replace('"n_reactions": 2', '"n_reactions": 3'))
    assert ci.main(["check", "--pubids", str(ids), "--cache", str(c), "--index", str(out)]) == 1


def test_search_ranks_by_fields(cache, tmp_path, capsys):
    c, ids = cache
    out = tmp_path / "idx.json"
    ci.main(["build", "--pubids", str(ids), "--cache", str(c), "--out", str(out)])
    capsys.readouterr()
    ci.main(["search", "--index", str(out), "--elements", "Ru,O", "--adsorbates", "O,OOH", "--json"])
    res = json.loads(capsys.readouterr().out)
    assert res["weights"] == ci.WEIGHTS
    # both match every field; PubA (10 reactions) outranks PubB (2) on size
    assert [r["pubId"] for r in res["results"]] == ["PubA", "PubB"]
    assert all(r["fields"]["elements"] == r["fields"]["adsorbates"] == 1.0 for r in res["results"])


def test_filter_keeps_drops_with_reasons(cache, tmp_path, capsys):
    c, _ = cache
    work = tmp_path / "work"
    assert ci.main(["filter", "--dataset", "PubA", "--cache", str(c), "--out", str(work), "--tag", "oer",
                    "--family", "O", "--material", "oxide"]) == 0
    sub = json.loads((work / "raw_data" / "oer_adsorption.json").read_text())
    assert sorted(sub) == sorted(k for k in DATA if k.startswith("Ru4O8"))
    prov = json.loads((work / "raw_data" / "oer_adsorption.provenance.json").read_text())
    assert prov["n_kept"] == 2 and prov["n_source"] == len(DATA)
    assert all(d["reason"] for d in prov["dropped"])
    # never overwrites
    assert ci.main(["filter", "--dataset", "PubA", "--cache", str(c), "--out", str(work), "--tag", "oer",
                    "--family", "O"]) == 2


def test_filter_that_keeps_nothing_fails(cache, tmp_path):
    c, _ = cache
    assert ci.main(["filter", "--dataset", "PubA", "--cache", str(c), "--out", str(tmp_path / "w"),
                    "--tag", "x", "--elements", "Au"]) == 1


@pytest.mark.parametrize("raw,base,flags", [
    (["beef-vdW"], ["BEEF-vdW"], []),
    (["PBE+U+D3+VASPsol"], ["PBE"], ["U", "dispersion", "solvation"]),
    (["GGA-RPBE"], ["RPBE"], []),
    (["PBEsol"], ["PBEsol"], []),
    (["PBE_D3", "PBE"], ["PBE"], ["dispersion"]),
])
def test_functional_family(raw, base, flags):
    assert ci.functional_family(raw) == {"base": base, "flags": flags}


def test_select_rule_overrides_and_actions():
    def ds(pub, base, flags, materials):
        return {"pubId": pub, "n_reactions": sum(materials.values()), "materials": materials,
                "dft": {"base": base, "flags": flags, "functional": base}}
    idx = {"rule_version": "1", "datasets": [
        ds("Pure", ["RPBE"], [], {"metal": 5}),
        ds("Mixed", ["PBE"], ["dispersion"], {"metal": 2, "oxide": 3}),
        ds("PlusU", ["PBE"], ["U"], {"metal": 4}),
        ds("Beef", ["BEEF-vdW"], [], {"alloy": 9}),
        ds("Oxide", ["PBE"], [], {"oxide": 4}),
        ds("Drop", ["PBE"], [], {"metal": 1}),
    ]}
    res = ci.select(idx, ["PBE", "RPBE"], ["U", "solvation"], ["metal", "alloy"], ["Beef"], ["Drop"])
    got = {r["pubId"]: r for r in res["selected"]}
    assert set(got) == {"Pure", "Mixed", "Beef"}
    assert got["Pure"]["action"] == "use as is" and not got["Pure"]["d3"]
    assert got["Mixed"]["n_kept"] == 2 and got["Mixed"]["d3"] and "filter --dataset Mixed" in got["Mixed"]["action"]
    assert got["Beef"]["rule"] == "include override"
    reasons = {r["pubId"]: r["reason"] for r in res["rejected"]}
    assert reasons["PlusU"].startswith("flags") and reasons["Drop"].startswith("excluded")
    assert reasons["Oxide"].startswith("no metal/alloy")


def test_si_is_an_alloying_element():
    assert ci.material_class(ci.parse_formula("Ni12Si4")) == "alloy"
