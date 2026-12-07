#!/usr/bin/env python3
"""catbench_vasp_build.py -- write a catbench adsorption JSON from a resolved
catbench_vasp_candidates.py result, reading the original tree without changing it.

Upstream `vasp_preprocessing` needs a copied tree laid out as <slab>/<rxn>/ with an
OSZICAR in every folder (catbench_vasp_stage.py prepares that). A published lab tree
often has no such layout, and some uploads keep the energy only in OUTCAR (or the
OUTCAR was archived and only OUTCAR.summary.json is left). This builder takes the
energies the candidates step already read and recorded, the CONTCARs from the
original tree, and writes the same JSON with upstream's own helpers
(`detect_adsorbate_indices`, `save_catbench_json`), so the result loads with
`load_catbench_json` like any upstream conversion.

Every group used must be resolved: a single slab and adslab candidate, or a pick.
A reference whose functional, ENCUT, IVDW, LSOL or U on its own elements differs from the
reaction's is
refused for that reaction. Unresolved groups are refused, never chosen here (`--skip-unresolved` leaves them
out and lists them). Gas coefficients follow the upstream sign convention
(adslab - slab - sum of gas terms): for each adsorbate the coefficients of the
`--basis` gases are solved so the atoms balance exactly; an adsorbate the basis
cannot balance exactly, or balances in more than one way, is refused and listed.

  <python with catbench> scripts/catbench_vasp_build.py --candidates resolved.json \\
      --basis gas:H2 --basis gas:H2O --name my_dataset --out raw_data/my_dataset_adsorption.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TOL = 1e-8
sys.path.insert(0, str(Path(__file__).resolve().parent))
import catbench_vasp_candidates as vc  # noqa: E402


def resolved_pair(g: dict) -> dict | None:
    """The group's (slab, adslab) paths: its pick, which must name this group's own
    candidates in both roles, or its only candidates. None when unresolved; a pick that is
    not this group's raises ValueError (never built)."""
    p = g.get("picked")
    if p:
        if not isinstance(p, dict) or any(p.get(role) not in {c["path"] for c in g[key]} for role, key in
                                          (("slab", "slab_candidates"), ("adslab", "adslab_candidates"))):
            raise ValueError(f"group {g['id']}: pick {p!r} is not one of this group's candidates")
        return {"slab": p["slab"], "adslab": p["adslab"]}
    if len(g["slab_candidates"]) == 1 and len(g["adslab_candidates"]) == 1:
        return {"slab": g["slab_candidates"][0]["path"], "adslab": g["adslab_candidates"][0]["path"]}
    return None


def gas_choice(gg: dict) -> dict | None:
    if gg.get("picked"):
        hit = [c for c in gg["candidates"] if c["path"] == gg["picked"]]
        if not hit:
            raise ValueError(f"{gg['id']}: pick {gg['picked']!r} is not one of its candidates")
        return hit[0]
    return gg["candidates"][0] if len(gg["candidates"]) == 1 else None


def _num(x: float) -> str:
    return "" if abs(x - 1) < 1e-9 else f"{round(x, 6):g}"


def reaction_name(slab_formula: str, ads_name: str, coeff: dict) -> str:
    """CatHub-style key, `<slab>_<consumed gases> + * -> <ads>* [+ <released gases>]`, e.g.
    `Pt16_H2O(g) + * -> OH* + 0.5H2(g)` or `Ru16O32_H2(g) + * -> vac_O* + H2O(g)`: a gas
    consumed (catbench stoi < 0) goes left, a released one (stoi > 0) right, so the index and
    rank tools read the adsorbate from the * term after `->` exactly as for CatHub data."""
    def terms(sign):
        return [_num(abs(x)) + gid.split(":", 1)[1] + "(g)" for gid, x in sorted(coeff.items())
                if (x > 0) == (sign > 0) and abs(x) > 1e-12]
    lhs = " + ".join(terms(-1) + ["*"])
    rhs = " + ".join([f"{ads_name}*"] + terms(+1))
    return f"{slab_formula}_{lhs} -> {rhs}"


REF_KEYS = ("ENCUT", "GGA", "METAGGA", "IVDW", "LSOL")   # must match between a reaction and its references


def _u(s: dict) -> dict:
    u = s.get("U", "-")
    return {} if u in ("-", "", None) else dict(x.split(":", 1) for x in u.split(","))


def ref_mismatch(rxn: dict, ref: dict, ref_comp: dict) -> dict:
    """Settings that make a reference energy unusable for a reaction: the functional, cutoff,
    dispersion and solvation keys, and U on elements the reference itself contains. ISPIN is
    not compared (a closed-shell molecule run without spin is the same energy)."""
    bad = {k: [rxn.get(k), ref.get(k)] for k in REF_KEYS if rxn.get(k) != ref.get(k)}
    ur, uf = _u(rxn), _u(ref)
    for el in ref_comp:
        if ur.get(el) != uf.get(el):
            bad[f"U[{el}]"] = [ur.get(el), uf.get(el)]
    return bad


def solve_coeffs(ads: dict, basis: dict[str, dict]) -> tuple[dict | None, str | None]:
    """Gas coefficients x with sum_g x_g comp_g = -ads (upstream sign), exact and unique."""
    import numpy as np
    names = sorted(basis)
    els = sorted(set(ads) | {e for n in names for e in basis[n]})
    if not names:
        return (None, "no basis gases") if ads else ({}, None)
    A = np.array([[basis[n].get(e, 0) for n in names] for e in els], float)
    b = -np.array([ads.get(e, 0) for e in els], float)
    if np.linalg.matrix_rank(A) < len(names):
        return None, f"basis {names} is not independent: a balance would not be unique"
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    if np.abs(A @ x - b).max() > TOL:
        return None, f"basis {names} cannot balance {ads}"
    used = [i for i, v in enumerate(x) if abs(v) > TOL]
    return {names[i]: float(round(x[i], 10)) for i in used}, None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--basis", action="append", default=[], help="gas group id (gas:<formula>), repeatable")
    ap.add_argument("--name", required=True, help="dataset name (recorded only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-unresolved", action="store_true")
    ap.add_argument("--only", action="append", default=[], help="only these group ids (repeatable)")
    args = ap.parse_args(argv)
    try:
        from ase.io import read
        from catbench.utils.data_utils import detect_adsorbate_indices, save_catbench_json
        import catbench
    except ImportError as exc:
        print(f"catbench_vasp_build: needs an interpreter with catbench and ase ({exc})", file=sys.stderr)
        return 3
    out = Path(args.out)
    prov_path = out.with_name(out.stem + ".provenance.json")
    for p in (out, prov_path):
        if p.exists():
            print(f"catbench_vasp_build: {p} exists; pick a new --out", file=sys.stderr)
            return 2
    res = json.loads(Path(args.candidates).read_text())
    src = Path(res["source"])
    if res.get("pick_errors"):
        print(json.dumps({"ok": False, "problems": ["the candidates file has pick errors; fix the picks and "
                                                     "rerun catbench_vasp_candidates.py"] + res["pick_errors"]},
                         indent=1), file=sys.stderr)
        return 1
    gas_by_id = {gg["id"]: gg for gg in res.get("gas_groups", [])}
    basis, problems = {}, []
    for gid in args.basis:
        gg = gas_by_id.get(gid)
        try:
            c = gas_choice(gg) if gg else None
        except ValueError as exc:
            problems.append(str(exc))
            continue
        if c is None:
            problems.append(f"{gid}: {'no such gas group' if gg is None else 'several candidates, no pick'}")
            continue
        basis[gid] = c
    comp_of = {}
    for gid, c in basis.items():
        comp_of[gid] = {k: v for k, v in _comp(src / c["path"]).items()}
    groups = [g for g in res["groups"] if not args.only or g["id"] in set(args.only)]
    unresolved, unbalanced, data, prov, tags = [], [], {}, {}, []
    atoms_cache = {}

    def atoms(path: str):
        if path not in atoms_cache:
            atoms_cache[path] = read(str(src / path / "CONTCAR"), format="vasp")
        return atoms_cache[path]

    energy, run_of = {}, {}
    for g in groups:
        for c in g["slab_candidates"] + g["adslab_candidates"]:
            energy[c["path"]] = c["E0"]
            run_of[c["path"]] = {"mag": c.get("mag"), "run": c.get("run")}
    for gid, c in basis.items():
        energy[c["path"]] = c["E0"]
    for g in groups:
        try:
            pair = resolved_pair(g)
        except ValueError as exc:
            problems.append(str(exc))
            continue
        if pair is None:
            unresolved.append(g["id"])
            continue
        s_comp, a_comp = _comp(src / pair["slab"]), _comp(src / pair["adslab"])
        ads = {k: a_comp.get(k, 0) - s_comp.get(k, 0) for k in set(s_comp) | set(a_comp)
               if a_comp.get(k, 0) != s_comp.get(k, 0)}
        off = [gid for gid in basis if ref_mismatch(g["settings"], basis[gid].get("settings", {}), comp_of[gid])]
        if off:
            unbalanced.append({"group": g["id"], "adsorbate": g["adsorbate"],
                               "why": "reference settings differ from the reaction's: " + "; ".join(
                                   f"{gid} {ref_mismatch(g['settings'], basis[gid].get('settings', {}), comp_of[gid])}" for gid in off)})
            continue
        coeff, why = solve_coeffs(ads, {k: comp_of[k] for k in basis})
        if coeff is None:
            unbalanced.append({"group": g["id"], "adsorbate": g["adsorbate"], "why": why})
            continue
        ads_name = g["adsorbate"]
        tag = reaction_name(g["slab_formula"], ads_name, coeff)
        n = tags.count(tag)
        tags.append(tag)
        if n:
            tag = f"{tag}_{n}"
        raw = {"star": {"stoi": -1, "atoms": atoms(pair["slab"]), "energy_ref": energy[pair["slab"]]},
               f"{ads_name}star": {"stoi": 1, "atoms": atoms(pair["adslab"]), "energy_ref": energy[pair["adslab"]]}}
        for gid, x in coeff.items():
            key = gid.split(":", 1)[1] + "gas"
            raw[key] = {"stoi": x, "atoms": atoms(basis[gid]["path"]), "energy_ref": energy[basis[gid]["path"]]}
        data[tag] = {"raw": raw, "ref_ads_eng": sum(v["stoi"] * v["energy_ref"] for v in raw.values()),
                     "adsorbate_indices": detect_adsorbate_indices(raw["star"]["atoms"],
                                                                   raw[f"{ads_name}star"]["atoms"])}
        prov[tag] = {"group": g["id"], "slab": pair["slab"], "adslab": pair["adslab"],
                     "gas": {gid.split(":", 1)[1] + "gas": basis[gid]["path"] for gid in coeff},
                     "coeff": coeff,
                     # magnetisation and how each run ended, so a large slab/adslab moment change is visible
                     "slab_mag": run_of[pair["slab"]]["mag"], "adslab_mag": run_of[pair["adslab"]]["mag"],
                     "slab_run": run_of[pair["slab"]]["run"], "adslab_run": run_of[pair["adslab"]]["run"],
                     "picked_by": g.get("picked_by") or ("pick" if g.get("picked") else "only candidate")}
    if unresolved and not args.skip_unresolved:
        problems.append(f"{len(unresolved)} groups unresolved (pick them, or --skip-unresolved): {unresolved}")
    if problems or unbalanced:
        print(json.dumps({"ok": False, "problems": problems, "unbalanced": unbalanced}, indent=1), file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    save_catbench_json(data, str(out))
    prov_path.write_text(json.dumps({"dataset": args.name, "candidates": str(Path(args.candidates).resolve()),
                                     "source": str(src), "catbench_version": catbench.__version__,
                                     "basis": {k: v["path"] for k, v in basis.items()},
                                     "skipped_unresolved": unresolved, "reactions": prov}, indent=1) + "\n")
    print(json.dumps({"ok": True, "out": str(out), "reactions": len(data), "skipped_unresolved": len(unresolved)}))
    return 0


def _comp(calc_dir: Path) -> dict:
    lines = (calc_dir / "CONTCAR").read_text().splitlines()
    syms, counts = lines[5].split(), [int(x) for x in lines[6].split()]
    out: dict = {}
    for s, n in zip(syms, counts):
        s = s.split("/")[0].split("_")[0]
        out[s] = out.get(s, 0) + n
    return out


if __name__ == "__main__":
    sys.exit(main())
