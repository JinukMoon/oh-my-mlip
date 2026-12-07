#!/usr/bin/env python3
"""catbench_vasp_candidates.py -- list the adsorption reactions a raw VASP tree can give,
with every candidate calculation and its settings; never pick one silently.

A published group's tree (an uploader's own folders: repeats, re-runs, tests, other
settings) is read WITHOUT following symlinks and without writing anything to it. For
every directory with CONTCAR + OSZICAR (or OUTCAR) it records the composition and cell (CONTCAR),
the last E0 and magnetisation (OSZICAR, OUTCAR or OUTCAR.summary.json), how the run ended
(`run`: converged / stopped_before_NSW / hit_NSW / single_point / frequency / unknown) and the
settings that decide whether two energies can be subtracted (INCAR: ENCUT, ISPIN, GGA,
METAGGA, LDAU/LDAUU, IVDW, LSOL, PREC, LASPH, ISMEAR, SIGMA; the KPOINTS scheme and mesh; the
POTCAR variant labels a CONTCAR carries -- an upload without POTCAR files cannot show more).

A reaction candidate is a (slab, adslab) pair that
  * shares the cell (lattice vectors equal to CELL_TOL),
  * shares the settings signature (a pair that differs is listed under `settings_differ`,
    never paired), and
  * differs in composition by added atoms that are non-metals or foreign to the slab (an
    adsorbate, named from ADSORBATES when it is a common species, else by formula), or by
    one removed lattice O (an O vacancy, `vac_O`).
Gas / reference candidates: with --slab, every calc holding none of the clean slabs' elements
(H2, a C12 organic, S8, Li2S4); without it, molecules of non-metal elements only.

Each reaction group (slab formula, cell, adsorbate, settings) lists ALL slab and ALL
adslab candidates. A group with more than one of either is `needs_pick`; `--pick F`
(a json {group_id: {"slab": path, "adslab": path}}) resolves it and is checked against
the candidates. Nothing is written to the tree: catbench_vasp_build.py turns the resolved
list into the catbench JSON after the user confirms it.

  python3 scripts/catbench_vasp_candidates.py --source <raw tree> [--pick picks.json] --out candidates.json [--md report.md]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

RULE_VERSION = "1"
CELL_TOL = 1e-3          # Angstrom, per lattice-vector component
SETTING_KEYS = ("ENCUT", "ISPIN", "GGA", "METAGGA", "LDAU", "LDAUU", "IVDW", "LSOL", "PREC", "LASPH",
                "ISMEAR", "SIGMA", "KSPACING", "KGAMMA", "NSW", "IBRION")   # read from INCAR
# compared between a slab and an adslab (U per element; KPOINTS = scheme + mesh; POTCAR = the
# species labels a CONTCAR carries, e.g. Pt_pv, on the slab's elements only -- uploads without
# POTCAR files cannot show more)
SIG_KEYS = ("ENCUT", "ISPIN", "GGA", "METAGGA", "U", "IVDW", "LSOL", "PREC", "LASPH", "ISMEAR", "SIGMA",
            "KPOINTS", "POTCAR")
# compared too, but written into the signature only when set, so group ids of data that
# never sets them stay what they were before these keys were added (picks keep matching)
SIG_KEYS_IF_SET = ("KSPACING", "KGAMMA")
# adsorbate compositions (element counts); the name is what catbench calls the adsorbate
ADSORBATES = {
    "H": {"H": 1}, "O": {"O": 1}, "OH": {"O": 1, "H": 1}, "OOH": {"O": 2, "H": 1}, "O2": {"O": 2},
    "H2O": {"H": 2, "O": 1}, "N": {"N": 1}, "NH": {"N": 1, "H": 1}, "NH2": {"N": 1, "H": 2},
    "NH3": {"N": 1, "H": 3}, "N2": {"N": 2}, "NO": {"N": 1, "O": 1}, "C": {"C": 1}, "CH": {"C": 1, "H": 1},
    "CH2": {"C": 1, "H": 2}, "CH3": {"C": 1, "H": 3}, "CO": {"C": 1, "O": 1}, "CHO": {"C": 1, "H": 1, "O": 1},
    "COOH": {"C": 1, "O": 2, "H": 1}, "CO2": {"C": 1, "O": 2}, "Cl": {"Cl": 1}, "S": {"S": 1},
}
NONMETAL = {"H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl", "Ar", "Se", "Br", "Kr", "I", "Xe"}


def read_contcar(path: Path) -> tuple[Counter, list[list[float]], list[str]]:
    lines = path.read_text(errors="replace").splitlines()
    scale = float(lines[1].split()[0])
    cell = [[float(x) * scale for x in lines[i].split()[:3]] for i in (2, 3, 4)]
    names, counts = lines[5].split(), lines[6].split()
    if not all(c.isdigit() for c in counts):          # VASP4 (no element line): unusable
        raise ValueError("CONTCAR has no element-name line")
    comp: Counter = Counter()
    order = []
    for n, c in zip(names, counts):
        el = n.split("_")[0].split("/")[0]
        comp[el] += int(c)
        order.append(el)
    return comp, cell, order


def potcar_labels(path: Path) -> dict:
    """Species labels with a POTCAR variant suffix (Pt_pv) on the CONTCAR element line."""
    names = path.read_text(errors="replace").splitlines()[5].split()
    return {n.split("/")[0].split("_")[0]: n.split("/")[0] for n in names if "_" in n.split("/")[0]}


def normalise_u(settings: dict, order: list[str]) -> dict:
    """LDAUU is one value per species, so adding an adsorbate species appends a value.
    Replace LDAU/LDAUU by U = 'El:value,...' over the non-zero values (no U = '-')."""
    s = dict(settings)
    vals = s.pop("LDAUU", "").split()
    on = s.pop("LDAU", ".FALSE.").strip(".").startswith("T")
    us = {}
    if on:
        for el, v in zip(order, vals):
            try:
                if abs(float(v)) > 1e-9:
                    us[el] = f"{float(v):g}"
            except ValueError:
                us[el] = v
    s["U"] = ",".join(f"{k}:{v}" for k, v in sorted(us.items())) or "-"
    return s


def oszicar_info(path: Path) -> dict:
    """Last E0 and mag of an OSZICAR, and the number of ionic steps it printed."""
    out = {"E0": None, "mag": None, "steps": 0, "reached": None}
    for line in path.read_text(errors="replace").splitlines():
        m = re.search(r"E0=\s*([-+0-9.Ee]+)", line)
        if m:
            out["steps"] += 1
            out["E0"] = float(m.group(1))
            g = re.search(r"mag=\s*([-+0-9.Ee]+)", line)
            out["mag"] = float(g.group(1)) if g else None
    return out


def outcar_info(path: Path) -> dict:
    """The same numbers from OUTCAR, for uploads without OSZICAR: the last
    `energy(sigma->0) =` (what OSZICAR prints as E0), the last total magnetisation, and
    whether VASP wrote 'reached required accuracy'."""
    out = {"E0": None, "mag": None, "steps": None, "reached": False}
    with path.open(errors="replace") as fh:
        for line in fh:
            if "reached required accuracy" in line:
                out["reached"] = True
            elif "energy(sigma->0)" in line:
                m = re.search(r"energy\(sigma->0\)\s*=\s*([-+0-9.Ee]+)", line)
                if m:
                    out["E0"] = float(m.group(1))
            elif "number of electron" in line and "magnetization" in line:
                m = re.search(r"magnetization\s+([-+0-9.Ee]+)", line)
                if m:
                    out["mag"] = float(m.group(1))
    return out


SUMMARY = "OUTCAR.summary.json"   # written when the OUTCAR itself was archived elsewhere


def summary_info(path: Path) -> dict:
    """E0, magnetisation and 'reached required accuracy' read from an OUTCAR before it was
    moved off this machine (with its sha256, size and new location, so it can be traced back)."""
    d = json.loads(path.read_text())
    return {"E0": d.get("E0"), "mag": d.get("mag"), "steps": None, "reached": d.get("reached_required_accuracy")}


def read_oszicar(path: Path) -> tuple[float | None, float | None]:
    i = oszicar_info(path)
    return i["E0"], i["mag"]


def read_outcar(path: Path) -> tuple[float | None, float | None]:
    i = outcar_info(path)
    return i["E0"], i["mag"]


READERS = {"OSZICAR": oszicar_info, "OUTCAR": outcar_info, SUMMARY: summary_info}


def run_status(settings: dict, source_file: str, steps: int | None, reached: bool | None) -> str:
    """single_point (NSW 0/1 or IBRION -1), frequency (IBRION 5-8), converged (the OUTCAR says
    'reached required accuracy'), stopped_before_NSW (only an OSZICAR: fewer ionic steps than
    NSW, which is what a converged run looks like but also a job killed early), hit_NSW, or
    unknown."""
    def num(k, default):
        try:
            return int(float(settings.get(k, default)))
        except ValueError:
            return None
    nsw, ibrion = num("NSW", 0), num("IBRION", -1 if num("NSW", 0) in (0, 1) else 0)
    if nsw in (0, 1) or ibrion == -1:
        return "single_point"
    if ibrion in (5, 6, 7, 8):
        return "frequency"
    if reached is not None and source_file != "OSZICAR":
        return "converged" if reached else "hit_NSW"
    if source_file == "OSZICAR" and steps is not None and nsw is not None:
        return "stopped_before_NSW" if steps < nsw else "hit_NSW"
    return "unknown"


def read_incar(path: Path) -> dict:
    out = {}
    if not path.is_file():
        return out
    for line in path.read_text(errors="replace").splitlines():
        line = line.split("#")[0].split("!")[0]
        for part in line.split(";"):
            if "=" in part:
                k, v = part.split("=", 1)
                k = k.strip().upper()
                if k in SETTING_KEYS:
                    out[k] = " ".join(v.split()).upper()
    if out.get("ENCUT"):
        try:
            out["ENCUT"] = str(float(out["ENCUT"]))
        except ValueError:
            pass
    return out


def hill(c: Counter) -> str:
    els = sorted(c)
    if "C" in c:
        els = ["C"] + (["H"] if "H" in c else []) + [e for e in els if e not in ("C", "H")]
    return "".join(e + (str(c[e]) if c[e] != 1 else "") for e in els)


def cell_key(cell) -> str:
    return ",".join(f"{round(x / CELL_TOL) * CELL_TOL:.3f}" for row in cell for x in row)


def settings_sig(s: dict, elements=None) -> str:
    """The pairing signature. POTCAR labels count only on `elements` (the slab's) when given:
    an adsorbate species adds a label of its own without changing the slab's."""
    def val(k):
        if k == "POTCAR" and elements is not None:
            return ",".join(x for x in s.get(k, "-").split(",") if x.split(":")[0] in elements) or "-"
        return s.get(k, "-")
    return ";".join([f"{k}={val(k)}" for k in SIG_KEYS] + [f"{k}={s[k]}" for k in SIG_KEYS_IF_SET if s.get(k) is not None])


def kpoints_key(kp: list[str] | None) -> str:
    """Scheme letter + mesh for an automatic KPOINTS (`G:4 4 1`); the raw lines otherwise."""
    if not kp:
        return "-"
    if len(kp) > 3 and kp[1].strip() in ("0", "") and kp[2].strip():
        return f"{kp[2].strip()[0].upper()}:{' '.join(kp[3].split()[:3])}"
    return "|".join(" ".join(k.split()) for k in kp[1:])


def scan(source: Path, within: list[str] | None = None) -> tuple[list[dict], list[dict]]:
    """within: only calculations whose path starts with one of these prefixes (the
    subtrees the user names as the paper's data); empty = the whole tree."""
    calcs, skipped = [], []
    for root, dirs, files in os.walk(source, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not (Path(root) / d).is_symlink())
        if "CONTCAR" not in files:
            continue
        d = Path(root)
        rel = str(d.relative_to(source))
        if within and not any(under(rel, w) for w in within):
            continue
        source_file = ("OSZICAR" if "OSZICAR" in files else "OUTCAR" if "OUTCAR" in files
                       else SUMMARY if SUMMARY in files else None)
        if source_file is None:
            skipped.append({"path": rel, "reason": "no OSZICAR or OUTCAR (no energy)"})
            continue
        try:
            comp, cell, order = read_contcar(d / "CONTCAR")
            info = READERS[source_file](d / source_file)
            e0, mag = info["E0"], info["mag"]
            labels = potcar_labels(d / "CONTCAR")
        except (ValueError, IndexError) as exc:
            skipped.append({"path": rel, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        if e0 is None:
            skipped.append({"path": rel, "reason": f"{source_file} has no final energy"})
            continue
        s = normalise_u(read_incar(d / "INCAR"), order)
        kp = (d / "KPOINTS").read_text(errors="replace").split("\n")[:4] if (d / "KPOINTS").is_file() else None
        s["KPOINTS"] = kpoints_key(kp)
        s["POTCAR"] = ",".join(f"{k}:{v}" for k, v in sorted(labels.items())) or "-"
        status = run_status(s, source_file, info["steps"], info["reached"])
        calcs.append({"path": rel, "formula": hill(comp), "comp": dict(comp), "natoms": sum(comp.values()),
                      "cell": cell_key(cell), "E0": e0, "mag": mag, "energy_from": source_file, "settings": s,
                      "run": status,
                      "incar": (d / "INCAR").is_file(), "kpoints": [k.strip() for k in kp] if kp else None})
    calcs.sort(key=lambda c: c["path"])
    return calcs, skipped


def under(path: str, prefix: str) -> bool:
    """`path` is `prefix` or inside it, by path component (`final` does not match `final_old/`)."""
    prefix = prefix.rstrip("/")
    return path == prefix or path.startswith(prefix + "/")


def _diff(a: dict, b: dict) -> dict:
    keys = set(a) | set(b)
    return {k: b.get(k, 0) - a.get(k, 0) for k in keys if b.get(k, 0) != a.get(k, 0)}


def group_reactions(calcs: list[dict], slab_re: str | None = None) -> tuple[list[dict], list[dict], list[dict]]:
    """slab_re: the user's rule for which folders hold clean slabs (regex searched in the
    path). Without it every composition difference in a cell is a candidate, including
    sequential steps (OOH from OH) -- formulas alone cannot say which structure is clean."""
    slab_ok = re.compile(slab_re).search if slab_re else (lambda p: True)
    # a reference (gas-phase molecule or other reference): with a slab rule, any calc that
    # holds none of the clean slabs' metals (H2, H2O on an oxide, a C12 organic, S8, Li2S4);
    # without one, any calc of non-metal elements only
    slab_elements = {el for c in calcs if slab_re and slab_ok(c["path"]) for el in c["comp"]} - NONMETAL
    if slab_elements:
        gases = [c for c in calcs if not set(c["comp"]) & slab_elements]
    else:
        gases = [c for c in calcs if set(c["comp"]) <= NONMETAL]
    surf = [c for c in calcs if c not in gases]
    by_cell = defaultdict(list)
    for c in surf:
        by_cell[c["cell"]].append(c)
    ads_of = {hill(Counter(v)): k for k, v in ADSORBATES.items()}
    groups, mismatch = {}, []
    for cell, members in by_cell.items():
        formulas = defaultdict(list)
        for c in members:
            formulas[c["formula"]].append(c)
        for fs, slabs in formulas.items():
            for fa, adslabs in formulas.items():
                if fa == fs:
                    continue
                d = _diff(slabs[0]["comp"], adslabs[0]["comp"])
                # an adsorbate: atoms added on top of the slab, each a non-metal or an
                # element the slab does not contain (Li2S8 on Pt, a Pd adatom on Ru);
                # named from the table when it is a common species, else by formula
                if all(v > 0 for v in d.values()) and all(
                        el in NONMETAL or el not in slabs[0]["comp"] for el in d):
                    ads = ads_of.get(hill(Counter(d)), hill(Counter(d)))
                elif d == {"O": -1}:
                    ads = "vac_O"
                else:
                    continue
                for s in slabs:
                    if not slab_ok(s["path"]):
                        continue
                    for a in adslabs:
                        els = set(s["comp"])
                        if settings_sig(s["settings"], els) != settings_sig(a["settings"], els):
                            mismatch.append({"slab": s["path"], "adslab": a["path"], "adsorbate": ads,
                                             "differ": {k: [s["settings"].get(k), a["settings"].get(k)]
                                                        for k in SIG_KEYS + SIG_KEYS_IF_SET
                                                        if s["settings"].get(k) != a["settings"].get(k)}})
                            continue
                        key = (fs, cell, ads, settings_sig(s["settings"], els))
                        g = groups.setdefault(key, {"slab_formula": fs, "adsorbate": ads,
                                                    "settings": s["settings"], "slab": {}, "adslab": {}})
                        g["slab"][s["path"]] = s
                        g["adslab"][a["path"]] = a
    out = []
    for key in sorted(groups, key=lambda k: (k[0], k[2], k[1], k[3])):
        g = groups[key]
        gid = hashlib.sha256("|".join(key).encode()).hexdigest()[:10]
        slabs = [_brief(c) for c in sorted(g["slab"].values(), key=lambda c: c["path"])]
        adslabs = [_brief(c) for c in sorted(g["adslab"].values(), key=lambda c: c["path"])]
        out.append({"id": gid, "slab_formula": g["slab_formula"], "adsorbate": g["adsorbate"],
                    "settings": g["settings"], "needs_pick": len(slabs) > 1 or len(adslabs) > 1,
                    "slab_candidates": slabs, "adslab_candidates": adslabs})
    return out, [_brief(c) for c in gases], mismatch


def _brief(c: dict) -> dict:
    return {"path": c["path"], "formula": c["formula"], "E0": c["E0"], "mag": c["mag"], "run": c["run"],
            "kpoints": c["kpoints"], "incar": c["incar"], "settings": c["settings"]}


def gas_groups(gases: list[dict]) -> list[dict]:
    by = defaultdict(list)
    for c in gases:
        by[c["formula"]].append(c)
    return [{"id": f"gas:{f}", "formula": f, "candidates": by[f], "needs_pick": len(by[f]) > 1}
            for f in sorted(by)]


def apply_picks(groups: list[dict], picks: dict, gas: list[dict] | None = None) -> list[str]:
    """picks: {group_id: {"slab": path, "adslab": path}, "gas:<formula>": path}. A pick is
    stored only when every role names one of THAT group's own candidates; anything else is an
    error and the group stays unpicked."""
    errors = []
    ids = {g["id"]: g for g in groups}
    gas_ids = {gg["id"]: gg for gg in gas or []}
    for gid, p in picks.items():
        if gid.startswith("gas:"):
            gg = gas_ids.get(gid)
            if gg is None:
                errors.append(f"pick {gid}: no such reference group")
            elif not isinstance(p, str) or p not in {c["path"] for c in gg["candidates"]}:
                errors.append(f"pick {gid}: {p!r} is not one of its candidates")
            else:
                gg["picked"] = p
            continue
        g = ids.get(gid)
        if g is None:
            errors.append(f"pick {gid}: no such group")
            continue
        if not isinstance(p, dict):
            errors.append(f"pick {gid}: expected {{'slab': path, 'adslab': path}}, got {p!r}")
            continue
        bad = [f"{role} {p.get(role)!r} is not one of its candidates"
               for role, key in (("slab", "slab_candidates"), ("adslab", "adslab_candidates"))
               if p.get(role) not in {c["path"] for c in g[key]}]
        if bad:
            errors += [f"pick {gid}: {b}" for b in bad]
            continue
        g["picked"] = {"slab": p["slab"], "adslab": p["adslab"]}
    return errors


def apply_prefer(groups: list[dict], prefixes: list[str]) -> None:
    """The user's stated folder preference, in order: in each group still unpicked, a role is
    resolved by the single candidate under the first prefix that holds any; two or more under
    that prefix leave the group unresolved (recorded), never a guess."""
    for g in groups:
        if g.get("picked") or not prefixes:
            continue
        pick, why = {}, {}
        for role, key in (("slab", "slab_candidates"), ("adslab", "adslab_candidates")):
            paths = [c["path"] for c in g[key]]
            if len(paths) == 1:
                pick[role], why[role] = paths[0], "only candidate"
                continue
            for pre in prefixes:
                hit = [p for p in paths if under(p, pre)]
                if len(hit) == 1:
                    pick[role], why[role] = hit[0], f"prefer {pre}"
                    break
                if len(hit) > 1:
                    why[role] = f"{len(hit)} candidates under {pre}"
                    break
        if len(pick) == 2:
            g["picked"], g["picked_by"] = pick, why
        else:
            g["prefer_unresolved"] = why


def report_md(res: dict) -> str:
    c = res["counts"]
    lines = [f"# VASP candidates: {res['source']}", "",
             f"{c['calcs']} calculations ({c['skipped']} unreadable), {c['groups']} reaction groups: "
             f"{c['unique']} unique, {c['needs_pick']} need a pick ({c['picked']} picked); "
             f"{c['gas']} gas candidates; {c['settings_differ']} pairs not paired because settings differ.", ""]
    lines += ["| id | slab | adsorbate | slab cands | adslab cands | picked |", "|---|---|---|---|---|---|"]
    for g in res["groups"]:
        lines.append(f"| {g['id']} | {g['slab_formula']} | {g['adsorbate']} | {len(g['slab_candidates'])} | "
                     f"{len(g['adslab_candidates'])} | {'yes' if g.get('picked') else ('-' if not g['needs_pick'] else 'NO')} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True)
    ap.add_argument("--pick", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", default=None)
    ap.add_argument("--slab", default=None,
                    help="regex: folders whose path matches hold clean slabs (e.g. '/0_bare$'); without it every "
                         "composition difference is listed")
    ap.add_argument("--within", action="append", default=[],
                    help="only calculations under this folder prefix (repeatable); include the gas folders")
    ap.add_argument("--prefer", action="append", default=[],
                    help="folder prefix preferred when a group has several candidates (repeatable, in order)")
    args = ap.parse_args(argv)
    src = Path(args.source).resolve()
    calcs, skipped = scan(src, args.within)
    groups, gases, mismatch = group_reactions(calcs, args.slab)
    gas = gas_groups(gases)
    errors = apply_picks(groups, json.loads(Path(args.pick).read_text()), gas) if args.pick else []
    apply_prefer(groups, args.prefer)
    res = {"rule_version": RULE_VERSION, "source": str(src), "cell_tol": CELL_TOL, "setting_keys": SIG_KEYS + SIG_KEYS_IF_SET,
           "counts": {"calcs": len(calcs), "skipped": len(skipped), "groups": len(groups),
                      "unique": sum(not g["needs_pick"] for g in groups),
                      "needs_pick": sum(g["needs_pick"] for g in groups),
                      "picked": sum(bool(g.get("picked")) for g in groups if g["needs_pick"]),
                      "resolved": sum(bool(g.get("picked")) or not g["needs_pick"] for g in groups),
                      "gas": len(gases), "gas_needs_pick": sum(g["needs_pick"] and not g.get("picked") for g in gas), "settings_differ": len(mismatch)},
           "within": args.within, "slab_rule": args.slab, "prefer": args.prefer, "groups": groups, "gas_groups": gas, "settings_differ": mismatch, "skipped": skipped,
           "pick_errors": errors}
    out = Path(args.out)
    if out.exists():
        print(f"catbench_vasp_candidates: {out} exists; pick a new --out", file=sys.stderr)
        return 2
    out.write_text(json.dumps(res, indent=1) + "\n")
    if args.md:
        Path(args.md).write_text(report_md(res))
    print(json.dumps({"out": str(out), **res["counts"], "pick_errors": errors}))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
