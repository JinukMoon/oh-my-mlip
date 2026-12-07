#!/usr/bin/env python3
"""catbench_index.py -- an index of CatHub adsorption datasets, built from the
preprocessed files catbench itself downloads, plus search and reaction filtering.

The datasets are the `<pubId>_adsorption.json` files catbench's
`cathub_preprocessing(pubId)` writes. catbench.org serves the same files as
`https://catbench.org/benchmark/<pubId>.json.gz` (catbench/adsorption/data/cathub.py
`download_from_mirror`), with no CatHub API key. Each reaction key is
`<clean-slab formula>_<CatHub equation>` and each reaction's `raw` names its species
(`star` = clean slab, `<ads>star` = the adsorbed state, `<gas>gas` = gas references),
so every index field below comes from the file itself (stdlib only):

  slab elements, metals and anions, material class (rule below), adsorbates (grouped
  by element composition: OH and HO are one adsorbate), adsorbate family, gas
  references, reaction count, and the sha256 of the decompressed json.

Publication fields (title, DOI, year, DFT code and functional) are not in those
files. They come from one CatHub `publications` query, saved as a json file and
passed with --publications; without it they are null.

Commands (all deterministic: the same inputs give the same bytes):

  python3 scripts/catbench_index.py fetch  --pubids data/catbench/cathub_pubids.txt [--cache DIR]
  python3 scripts/catbench_index.py build  --pubids ... [--cache DIR] [--raw-dir DIR] [--publications F] --out F
  python3 scripts/catbench_index.py check  --index data/catbench/cathub_index.json [--cache DIR] [--raw-dir DIR]
  python3 scripts/catbench_index.py search --index F [--elements Ru,O] [--adsorbates O,OH,OOH]
                                           [--family O] [--material oxide] [--functional PBE] [--json]
  python3 scripts/catbench_index.py filter --dataset <pubId or file> --out <dir> --tag <tag> [same fields]

`fetch` downloads missing files from the mirror (one request a second, never
CatHub). `build` reads the cache, and for a dataset the mirror does not serve, a
`<pubId>_adsorption.json` under --raw-dir (recorded as that source).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

HOME = Path(__file__).resolve().parent.parent
MIRROR = os.environ.get("CATBENCH_MIRROR_URL", "https://catbench.org/benchmark").rstrip("/")
DEFAULT_CACHE = Path(os.environ.get("OMM_CATHUB_CACHE", Path.home() / ".cache" / "oh-my-mlip" / "cathub_mirror"))
INDEX_SCHEMA = "oh-my-mlip.catbench.cathub_index/1"

# ── category rule (versioned; changing any table below bumps RULE_VERSION) ────
RULE_VERSION = "2"   # 2: Si is an alloying element (Ni3Si is an alloy), not an anion
# Elements that make a surface an oxide, nitride, ... when present in the clean slab.
# H in an otherwise metallic slab gives metal+H / alloy+H (H-covered surface or hydride).
ANIONS = {"O": "oxide", "N": "nitride", "S": "sulfide", "C": "carbide", "P": "phosphide",
          "Se": "selenide", "Te": "telluride", "F": "fluoride", "Cl": "chloride",
          "Br": "bromide", "I": "iodide", "B": "boride", "As": "arsenide"}
NOT_METAL = set(ANIONS) | {"H", "He", "Ne", "Ar", "Kr", "Xe"}
# Adsorbate family, first match wins, from the adsorbate's element counts.
FAMILY_RULES = [
    ("C2+", lambda c: c.get("C", 0) >= 2),
    ("C1", lambda c: c.get("C", 0) == 1),
    ("N", lambda c: c.get("N", 0) > 0),
    ("S", lambda c: c.get("S", 0) > 0),
    ("O", lambda c: c.get("O", 0) > 0 and set(c) <= {"O", "H"}),
    ("H", lambda c: set(c) == {"H"}),
    ("adatom", lambda c: len(c) == 1 and not set(c) & NOT_METAL),
    ("other", lambda c: True),
]
# The reaction class each family belongs to (what the adsorbates are intermediates of).
FAMILY_REACTION = {"O": "OER/ORR", "H": "HER", "N": "NRR", "C1": "CO2RR/C1",
                   "C2+": "C2+ chemistry", "S": "S chemistry", "adatom": "metal adatom",
                   "other": "other"}
# Display names for common compositions (Hill-ordered element counts -> name).
ADS_NAMES = {"H": "H", "O": "O", "HO": "OH", "HO2": "OOH", "O2": "O2", "H2O": "H2O", "N": "N",
             "C": "C", "CO": "CO", "CHO2": "COOH/OCHO", "CH": "CH", "CH2": "CH2", "CH3": "CH3",
             "HN": "NH", "H2N": "NH2", "H3N": "NH3", "N2": "N2", "HN2": "N2H"}

_ELEM = re.compile(r"([A-Z][a-z]?)(\d*(?:\.\d+)?)")


def parse_formula(text: str) -> Counter:
    """Element counts of a formula such as 'Cu12Pt4O8' or 'OOH'; empty if any part
    of the text is not a formula (CatHub names like 'bridge' never pass)."""
    if not text or _ELEM.sub("", text):
        return Counter()
    out: Counter = Counter()
    for el, n in _ELEM.findall(text):
        out[el] += float(n) if n else 1
    return out


def hill(counts: Counter) -> str:
    def part(el):
        n = counts[el]
        return el + ("" if n == 1 else (str(int(n)) if float(n).is_integer() else str(n)))
    els = sorted(counts)
    if "C" in counts:
        els = ["C"] + (["H"] if "H" in counts else []) + [e for e in els if e not in ("C", "H")]
    return "".join(part(e) for e in els)


def adsorbate_name(counts: Counter) -> str:
    h = hill(counts)
    return ADS_NAMES.get(h, h)


def family(counts: Counter) -> str:
    return next(name for name, rule in FAMILY_RULES if rule(counts))


def material_class(slab: Counter) -> str:
    anions = sorted({ANIONS[e] for e in slab if e in ANIONS})
    metals = [e for e in slab if e not in NOT_METAL]
    if len(anions) > 1:
        return "mixed-anion"
    if anions:
        return anions[0]
    if not metals:
        return "other"
    base = "metal" if len(metals) == 1 else "alloy"
    # H in the slab: an H-covered surface or a hydride; the formula cannot tell them apart,
    # so it is its own class and the caller decides (--material metal,alloy leaves it out).
    return base + "+H" if "H" in slab else base


def reaction_fields(key: str, entry: dict) -> dict:
    """The index fields of one reaction of a catbench adsorption json."""
    slab_formula = key.split("_", 1)[0]
    slab = parse_formula(slab_formula)
    species = list((entry.get("raw") or {}).keys())
    # CatHub names a multidentate adsorbate with an inner 'star' (OstarO = O*O*).
    ads_keys = [s[:-4].replace("star", "") for s in species if s.endswith("star") and s != "star"]
    ads = parse_formula(ads_keys[0]) if len(ads_keys) == 1 else Counter()
    gases = sorted(s[:-3] for s in species if s.endswith("gas"))
    return {
        "slab_elements": sorted(slab),
        "metals": sorted(e for e in slab if e not in NOT_METAL),
        "material": material_class(slab) if slab else "unknown",
        "adsorbate": adsorbate_name(ads) if ads else (ads_keys[0] if ads_keys else "unknown"),
        "family": "vacancy" if ads_keys and ads_keys[0].startswith("vac_") else (family(ads) if ads else "other"),
        "gases": gases,
    }


def fields_from_key(key: str) -> dict:
    """The category fields of a reaction from its key alone (`<slab>_<equation>`, as in
    catbench result files): the product side names the adsorbate (`-> HO2*`, `-> O*_2`)."""
    slab = parse_formula(key.split("_", 1)[0])
    side = re.sub(r"_\d+$", "", key.rsplit("->", 1)[-1].strip())
    # a product side may also release a gas (`-> OH* + 0.5H2(g)`): the adsorbate is the * term
    starred = [t.strip() for t in side.split(" + ") if "*" in t]
    prod = (starred[0] if len(starred) == 1 else side).replace("*", "")
    prod = re.sub(r"^\d*\.?\d+", "", prod)          # a leading coefficient (2H*)
    ads = parse_formula(prod)
    return {"material": material_class(slab) if slab else "unknown",
            "adsorbate": adsorbate_name(ads) if ads else prod or "unknown",
            "family": "vacancy" if prod.startswith("vac_") else (family(ads) if ads else "other")}


# ── sources ───────────────────────────────────────────────────────────────────
def read_pubids(path: Path) -> list[str]:
    ids = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
    return [i for i in ids if i and not i.startswith("#")]


def load_dataset(pub: str, cache: Path, raw_dir: Path | None) -> tuple[dict | None, dict]:
    """(data, source). The mirror copy in the cache first, then --raw-dir."""
    gz = cache / f"{pub}.json.gz"
    if gz.is_file():
        raw = gzip.decompress(gz.read_bytes())
        return json.loads(raw), {"kind": "catbench.org mirror", "url": f"{MIRROR}/{pub}.json.gz",
                                 "sha256": hashlib.sha256(raw).hexdigest()}
    if raw_dir is not None:
        f = raw_dir / pub / "raw_data" / f"{pub}_adsorption.json"
        f = f if f.is_file() else raw_dir / f"{pub}_adsorption.json"
        if f.is_file():
            raw = f.read_bytes()
            return json.loads(raw), {"kind": "local cathub_preprocessing output (not on the mirror)",
                                     "file": f.name, "sha256": hashlib.sha256(raw).hexdigest()}
    return None, {"kind": "missing", "note": "not on the catbench.org mirror and no local copy"}


def fetch(pubids: list[str], cache: Path, pause: float = 1.0) -> dict:
    cache.mkdir(parents=True, exist_ok=True)
    report = {}
    for pub in pubids:
        dest = cache / f"{pub}.json.gz"
        if dest.is_file():
            report[pub] = "cached"
            continue
        try:
            with urllib.request.urlopen(f"{MIRROR}/{pub}.json.gz", timeout=300, context=_tls()) as resp:
                body = resp.read()
            json.loads(gzip.decompress(body))   # a real gzip json, or nothing is written
            part = dest.with_suffix(f".part{os.getpid()}")
            part.write_bytes(body)
            part.replace(dest)
            report[pub] = "downloaded"
        except urllib.error.HTTPError as exc:
            report[pub] = f"HTTP {exc.code}"
        except Exception as exc:  # noqa: BLE001 - recorded per dataset, the rest go on
            report[pub] = f"{type(exc).__name__}: {exc}"
        time.sleep(pause)
    return report


# CatHub is reached only for publication fields, with the request bookkeeping that the
# user's other CatHub clients share (one account: 10 requests/min, suspension past 500/day).
CATHUB_GRAPHQL = os.environ.get("CATHUB_API_URL", "https://api-catalysis-hub.slac.stanford.edu").rstrip("/") + "/graphql"
CATHUB_KEYFILE = Path(os.environ.get("CATHUB_API_KEY_FILE", Path.home() / ".config" / "catbench" / "cathub_api_key"))
CATHUB_LOG = Path(os.environ.get("CATHUB_REQUEST_LOG", Path.home() / ".config" / "catbench" / "cathub_request_log.json"))
CATHUB_INTERVAL = 7.0
CATHUB_DAILY_CAP = 300


def _tls():
    """certifi's CA bundle when installed: CatHub's chain ends in an emSign cross-sign that
    some system stores do not verify."""
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _cathub_query(query: str) -> dict:
    today = time.strftime("%Y-%m-%d")
    try:
        log = json.loads(CATHUB_LOG.read_text())
    except (OSError, ValueError):
        log = {}
    if log.get(today, 0) >= CATHUB_DAILY_CAP:
        raise RuntimeError(f"CatHub daily cap reached ({log[today]} requests today in {CATHUB_LOG})")
    key = os.environ.get("CATHUB_API_KEY") or (CATHUB_KEYFILE.read_text().strip() if CATHUB_KEYFILE.is_file() else "")
    if not key:
        raise RuntimeError(f"no CatHub key: set CATHUB_API_KEY or write it to {CATHUB_KEYFILE}")
    req = urllib.request.Request(CATHUB_GRAPHQL, data=json.dumps({"query": query}).encode(),
                                 headers={"Content-Type": "application/json", "X-API-Key": key})
    try:
        with urllib.request.urlopen(req, timeout=120, context=_tls()) as resp:
            payload = json.loads(resp.read())
    finally:
        log[today] = log.get(today, 0) + 1
        CATHUB_LOG.parent.mkdir(parents=True, exist_ok=True)
        CATHUB_LOG.write_text(json.dumps(log))
        os.chmod(CATHUB_LOG, 0o600)
        time.sleep(CATHUB_INTERVAL)
    if payload.get("data") is None:
        raise RuntimeError(f"CatHub query returned no data: {payload.get('errors')}")
    return payload["data"]


def fetch_publications(out: Path, page: int = 200) -> int:
    """Every CatHub publication's title/DOI/year/journal, paged; returns requests used."""
    nodes, after, used = [], "", 0
    while True:
        cursor = f', after: "{after}"' if after else ""
        data = _cathub_query(f"{{ publications(first: {page}{cursor}) {{ totalCount pageInfo {{ hasNextPage endCursor }}"
                             " edges { node { pubId title doi year journal } } } }")
        used += 1
        pubs = data["publications"]
        nodes += [e["node"] for e in pubs["edges"]]
        if not pubs["pageInfo"]["hasNextPage"]:
            break
        after = pubs["pageInfo"]["endCursor"]
    nodes.sort(key=lambda n: n.get("pubId") or "")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source": CATHUB_GRAPHQL, "fetched": time.strftime("%Y-%m-%d"),
                               "n": len(nodes), "publications": nodes}, indent=1, sort_keys=True) + "\n")
    return used


def fetch_functionals(pubids: list[str], survey: Path | None, out: Path, sample: int = 3) -> int:
    """dftCode/dftFunctional per publication. Taken from a saved survey file
    ({pubId: {"code": [...], "functional": [...]}}, e.g. one made from a few sample
    reactions each) where it has the publication; one keyed request of `sample`
    reactions for each publication it lacks. Returns the requests used."""
    sv = json.loads(survey.read_text()) if survey else {}
    sv_src = {"kind": "survey file", "file": survey.name,
              "sha256": hashlib.sha256(survey.read_bytes()).hexdigest()} if survey else None
    rows, used = {}, 0
    for pub in pubids:
        if pub in sv:
            rows[pub] = {"code": sorted(set(sv[pub].get("code") or [])),
                         "functional": sorted(set(sv[pub].get("functional") or [])), "source": "survey"}
            continue
        q = pub.replace("\\", "").replace('"', '\\"')
        data = _cathub_query(f'{{ reactions(pubId: "{q}", first: {sample}) {{ edges {{ node {{ dftCode dftFunctional }} }} }} }}')
        used += 1
        nodes = [e["node"] for e in data["reactions"]["edges"]]
        rows[pub] = {"code": sorted({n["dftCode"] for n in nodes if n.get("dftCode")}),
                     "functional": sorted({n["dftFunctional"] for n in nodes if n.get("dftFunctional")}),
                     "source": f"cathub reactions first:{sample}"}
    out.write_text(json.dumps({"survey": sv_src, "fetched": time.strftime("%Y-%m-%d"), "functionals": rows},
                              indent=1, sort_keys=True) + "\n")
    return used


def functional_family(raw: list[str]) -> dict:
    """Base functional plus flags from CatHub's free-text dftFunctional
    ('beef-vdW', 'PBE+U+D3+VASPsol', 'GGA-RPBE', ...)."""
    bases, flags = set(), set()
    for f in raw:
        t = f.lower().replace("gga-", "")
        bases.add("BEEF-vdW" if t.startswith("beef") else "RPBE" if t.startswith("rpbe")
                  else "PBEsol" if t.startswith("pbesol") else "PBE" if t.startswith("pbe")
                  else "SCAN" if "scan" in t else f)
        if "+u" in t:
            flags.add("U")
        if "d3" in t or "d2" in t or "vdw" in t and not t.startswith("beef"):
            flags.add("dispersion")
        if "sol" in t and not t.startswith("pbesol"):
            flags.add("solvation")
    return {"base": sorted(bases), "flags": sorted(flags)}


def load_functionals(path: Path | None) -> dict:
    if path is None:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))["functionals"]


def load_publications(path: Path | None) -> dict:
    """pubId -> publication fields from a saved CatHub `publications` response
    ({"data": {"publications": {"edges": [{"node": {...}}]}}} or a list of nodes)."""
    if path is None:
        return {}
    doc = json.loads(path.read_text(encoding="utf-8"))
    nodes = doc if isinstance(doc, list) else doc.get("publications", [])
    if isinstance(nodes, dict):   # a raw GraphQL response
        nodes = [e["node"] for e in nodes.get("edges", [])]
    out = {}
    for n in nodes:
        if n.get("pubId"):
            out[n["pubId"]] = {k: n.get(k) for k in ("title", "doi", "year", "dftCode", "dftFunctional", "journal")}
    return out


# ── build / check ─────────────────────────────────────────────────────────────
def dataset_entry(pub: str, data: dict, source: dict, publication: dict | None,
                  dft: dict | None = None) -> dict:
    rows = [reaction_fields(k, v) for k, v in data.items() if not k.startswith("_")]
    ads = Counter(r["adsorbate"] for r in rows)
    fam = Counter(r["family"] for r in rows)
    mat = Counter(r["material"] for r in rows)
    return {
        "pubId": pub,
        "n_reactions": len(rows),
        "slab_elements": sorted({e for r in rows for e in r["slab_elements"]}),
        "metals": sorted({e for r in rows for e in r["metals"]}),
        "materials": dict(sorted(mat.items())),
        "adsorbates": dict(sorted(ads.items())),
        "families": dict(sorted(fam.items())),
        "reactions": sorted({FAMILY_REACTION[f] for f in fam}),
        "gases": sorted({g for r in rows for g in r["gases"]}),
        "publication": publication,
        "dft": ({"code": dft["code"], "functional": dft["functional"], "source": dft["source"],
                 **functional_family(dft["functional"])} if dft else None),
        "source": source,
    }


def build(pubids: list[str], cache: Path, raw_dir: Path | None, publications: dict,
          publications_file: Path | None, functionals: dict | None = None,
          functionals_file: Path | None = None) -> dict:
    datasets, missing = [], []
    for pub in pubids:
        data, source = load_dataset(pub, cache, raw_dir)
        if data is None:
            missing.append(pub)
            continue
        datasets.append(dataset_entry(pub, data, source, publications.get(pub), (functionals or {}).get(pub)))
    return {
        "schema": INDEX_SCHEMA,
        "rule_version": RULE_VERSION,
        "rule": {"anions": ANIONS, "families": [n for n, _ in FAMILY_RULES], "family_reaction": FAMILY_REACTION,
                 "material": "anion present -> its class (two anions: mixed-anion); else one metal: metal, "
                             "more: alloy; H in a metallic slab adds +H (metal+H, alloy+H)"},
        "publications_file_sha256": (hashlib.sha256(publications_file.read_bytes()).hexdigest()
                                     if publications_file else None),
        "functionals_file_sha256": (hashlib.sha256(functionals_file.read_bytes()).hexdigest()
                                    if functionals_file else None),
        "n_datasets": len(datasets),
        "missing": missing,
        "datasets": datasets,
    }


def dumps(index: dict) -> str:
    return json.dumps(index, indent=1, sort_keys=True, ensure_ascii=True) + "\n"


# ── search ────────────────────────────────────────────────────────────────────
WEIGHTS = {"elements": 4.0, "adsorbates": 3.0, "family": 2.0, "material": 2.0, "functional": 1.0,
           "size": 1.0}
SIZE_FLOOR = 20   # reactions; below it a dataset's ranking says little


def _split(text: str | None) -> list[str]:
    return [t.strip() for t in (text or "").split(",") if t.strip()]


def score(entry: dict, q: dict) -> dict:
    """Per-field score in [0, 1] times WEIGHTS; a field the query leaves out scores
    nothing and is not counted in the maximum."""
    parts = {}
    if q.get("elements"):
        want = set(q["elements"])
        parts["elements"] = len(want & set(entry["slab_elements"])) / len(want)
    if q.get("adsorbates"):
        want = {adsorbate_name(parse_formula(a)) if parse_formula(a) else a for a in q["adsorbates"]}
        parts["adsorbates"] = len(want & set(entry["adsorbates"])) / len(want)
    if q.get("family"):
        parts["family"] = sum(entry["families"].get(f, 0) for f in q["family"]) / max(entry["n_reactions"], 1)
    if q.get("material"):
        parts["material"] = sum(entry["materials"].get(m, 0) for m in q["material"]) / max(entry["n_reactions"], 1)
    if q.get("functional"):
        base = [b.upper() for b in ((entry.get("dft") or {}).get("base") or [])]
        parts["functional"] = 1.0 if q["functional"].upper() in base else 0.0
    parts["size"] = min(1.0, entry["n_reactions"] / SIZE_FLOOR)
    total = sum(WEIGHTS[k] * v for k, v in parts.items())
    best = sum(WEIGHTS[k] for k in parts)
    return {"score": round(total / best, 4) if best else 0.0,
            "fields": {k: round(v, 4) for k, v in parts.items()}}


def search(index: dict, q: dict, top: int) -> list[dict]:
    rows = []
    for e in index["datasets"]:
        s = score(e, q)
        rows.append({"pubId": e["pubId"], **s, "n_reactions": e["n_reactions"],
                     "slab_elements": e["slab_elements"], "adsorbates": e["adsorbates"],
                     "doi": (e.get("publication") or {}).get("doi")})
    rows.sort(key=lambda r: (-r["score"], -r["n_reactions"], r["pubId"]))
    return rows[:top]


# ── select (dataset-level rule) ───────────────────────────────────────────────
def select(index: dict, functional: list[str], exclude_flags: list[str], material: list[str],
           include: list[str], exclude: list[str]) -> dict:
    """Datasets whose every base functional is in `functional`, carrying none of
    `exclude_flags`, with at least one reaction of `material`; `include`/`exclude`
    override the rule by pubId and are reported as such. A dataset whose reactions
    are all `material` is used as is; a mixed one gets the filter command that keeps
    its `material` reactions. 'dispersion' in a dataset's flags means its labels
    include a dispersion correction, so it runs with D3 on."""
    want_f = {f.upper() for f in functional}
    rows, rejected = [], []
    for e in index["datasets"]:
        pub, dft = e["pubId"], e.get("dft") or {}
        bases, flags = dft.get("base") or [], dft.get("flags") or []
        n_mat = sum(e["materials"].get(m, 0) for m in material)
        why = None
        if pub in exclude:
            why = "excluded by --exclude"
        elif pub not in include:
            if not bases:
                why = "no functional recorded"
            elif not {b.upper() for b in bases} <= want_f:
                why = f"functional {bases}"
            elif set(flags) & set(exclude_flags):
                why = f"flags {sorted(set(flags) & set(exclude_flags))}"
            elif n_mat == 0:
                why = f"no {'/'.join(material)} reaction ({e['materials']})"
        if why:
            rejected.append({"pubId": pub, "reason": why})
            continue
        whole = n_mat == e["n_reactions"]
        rows.append({
            "pubId": pub, "n_reactions": e["n_reactions"], "n_kept": n_mat,
            "functional": dft.get("functional"), "d3": "dispersion" in flags,
            "rule": "include override" if pub in include else "rule",
            "action": "use as is" if whole else
            f"python3 scripts/catbench_index.py filter --dataset {pub} --material {','.join(material)} "
            f"--out <dir> --tag {pub}_{'_'.join(material)}",
        })
    return {"query": {"functional": functional, "exclude_flags": exclude_flags, "material": material,
                      "include": include, "exclude": exclude},
            "rule_version": index.get("rule_version"), "n_selected": len(rows),
            "n_reactions_kept": sum(r["n_kept"] for r in rows), "selected": rows, "rejected": rejected,
            "note": "a dataset's functional is what CatHub records for its first few reactions (or the saved "
                    "survey); a dataset that mixes functionals beyond those can pass unnoticed"}


# ── filter ────────────────────────────────────────────────────────────────────
def keep_reason(fields: dict, q: dict) -> str | None:
    """None to keep the reaction, else the reason it is dropped."""
    if q.get("elements"):
        need = set(q["elements"])
        if not need <= set(fields["slab_elements"]):
            return f"slab {fields['slab_elements']} lacks {sorted(need - set(fields['slab_elements']))}"
    if q.get("exclude_elements") and set(q["exclude_elements"]) & set(fields["slab_elements"]):
        return f"slab has excluded {sorted(set(q['exclude_elements']) & set(fields['slab_elements']))}"
    if q.get("adsorbates"):
        want = {adsorbate_name(parse_formula(a)) if parse_formula(a) else a for a in q["adsorbates"]}
        if fields["adsorbate"] not in want:
            return f"adsorbate {fields['adsorbate']} not in {sorted(want)}"
    if q.get("family") and fields["family"] not in q["family"]:
        return f"family {fields['family']} not in {q['family']}"
    if q.get("material") and fields["material"] not in q["material"]:
        return f"material {fields['material']} not in {q['material']}"
    return None


def filter_dataset(data: dict, q: dict) -> tuple[dict, list, list]:
    out, kept, dropped = {}, [], []
    for key, entry in data.items():
        if key.startswith("_"):
            continue
        fields = reaction_fields(key, entry)
        why = keep_reason(fields, q)
        if why is None:
            out[key] = entry
            kept.append(key)
        else:
            dropped.append({"reaction": key, "reason": why})
    # shared structures: keep only those the kept reactions reference
    if "_structures" in data and kept:
        refs = {s.get("ref") for k in kept for s in out[k]["raw"].values() if isinstance(s, dict)}
        out["_structures"] = {r: v for r, v in data["_structures"].items() if r in refs}
    for k, v in data.items():
        if k.startswith("_") and k != "_structures":
            out[k] = v
    return out, kept, dropped


def query_from(args) -> dict:
    return {"elements": _split(args.elements), "exclude_elements": _split(getattr(args, "exclude_elements", None)),
            "adsorbates": _split(args.adsorbates), "family": _split(args.family),
            "material": _split(args.material), "functional": getattr(args, "functional", None)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("publications", help="title/DOI/year of every CatHub publication (a few keyed requests)")
    pp.add_argument("--out", default=str(DEFAULT_CACHE / "cathub_publications.json"))
    fx = sub.add_parser("functionals", help="dftCode/dftFunctional per publication (survey file + keyed requests)")
    fx.add_argument("--pubids", default=str(HOME / "data" / "catbench" / "cathub_pubids.txt"))
    fx.add_argument("--survey", default=None)
    fx.add_argument("--only-loadable", action="store_true", help="skip publications with no cached dataset")
    fx.add_argument("--cache", default=str(DEFAULT_CACHE))
    fx.add_argument("--out", default=str(DEFAULT_CACHE / "cathub_functionals.json"))
    f = sub.add_parser("fetch")
    f.add_argument("--pubids", required=True)
    f.add_argument("--cache", default=str(DEFAULT_CACHE))
    for name in ("build", "check"):
        p = sub.add_parser(name)
        p.add_argument("--pubids", default=str(HOME / "data" / "catbench" / "cathub_pubids.txt"))
        p.add_argument("--cache", default=str(DEFAULT_CACHE))
        p.add_argument("--raw-dir", default=None)
        # the inputs the committed index was built from (title/DOI/year, functional per publication)
        p.add_argument("--publications", default=str(HOME / "data" / "catbench" / "cathub_publications.json"))
        p.add_argument("--functionals", default=str(HOME / "data" / "catbench" / "cathub_functionals.json"))
        p.add_argument("--out" if name == "build" else "--index",
                       default=str(HOME / "data" / "catbench" / "cathub_index.json"))
    sl = sub.add_parser("select", help="datasets passing a functional/material rule, with the filter command for mixed ones")
    sl.add_argument("--index", default=str(HOME / "data" / "catbench" / "cathub_index.json"))
    sl.add_argument("--functional", required=True, help="allowed base functionals, e.g. PBE,RPBE")
    sl.add_argument("--exclude-flags", default="", help="of U,dispersion,solvation")
    sl.add_argument("--material", required=True, help="e.g. metal,alloy")
    sl.add_argument("--include", default="", help="pubIds taken whatever the rule says")
    sl.add_argument("--exclude", default="", help="pubIds dropped whatever the rule says")
    sl.add_argument("--json", action="store_true")
    for name in ("search", "filter"):
        p = sub.add_parser(name)
        p.add_argument("--elements")
        p.add_argument("--adsorbates")
        p.add_argument("--family", help=f"comma-separated of {[n for n, _ in FAMILY_RULES]}")
        p.add_argument("--material", help="comma-separated, e.g. metal,alloy,oxide")
        if name == "search":
            p.add_argument("--index", default=str(HOME / "data" / "catbench" / "cathub_index.json"))
            p.add_argument("--functional")
            p.add_argument("--top", type=int, default=10)
            p.add_argument("--json", action="store_true")
        else:
            p.add_argument("--exclude-elements")
            p.add_argument("--dataset", required=True, help="a pubId (read from the cache) or an adsorption json")
            p.add_argument("--cache", default=str(DEFAULT_CACHE))
            p.add_argument("--raw-dir", default=None)
            p.add_argument("--out", required=True, help="directory for raw_data/<tag>_adsorption.json")
            p.add_argument("--tag", required=True)
    args = ap.parse_args(argv)

    if args.cmd == "publications":
        used = fetch_publications(Path(args.out))
        print(json.dumps({"out": args.out, "cathub_requests": used}))
        return 0
    if args.cmd == "functionals":
        ids = read_pubids(Path(args.pubids))
        if args.only_loadable:
            ids = [i for i in ids if (Path(args.cache) / f"{i}.json.gz").is_file()]
        used = fetch_functionals(ids, Path(args.survey) if args.survey else None, Path(args.out))
        print(json.dumps({"out": args.out, "cathub_requests": used}))
        return 0
    if args.cmd == "fetch":
        rep = fetch(read_pubids(Path(args.pubids)), Path(args.cache))
        counts = Counter(v if v in ("cached", "downloaded") else "failed" for v in rep.values())
        print(json.dumps({"counts": dict(counts), "failed": {k: v for k, v in rep.items()
                                                              if v not in ("cached", "downloaded")}}, indent=1))
        return 0
    if args.cmd in ("build", "check"):
        pubs = Path(args.publications) if args.publications else None
        funcs = Path(args.functionals) if args.functionals else None
        index = build(read_pubids(Path(args.pubids)), Path(args.cache), Path(args.raw_dir) if args.raw_dir else None,
                      load_publications(pubs), pubs, load_functionals(funcs), funcs)
        text = dumps(index)
        if args.cmd == "build":
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text, encoding="utf-8")
            print(json.dumps({"out": args.out, "n_datasets": index["n_datasets"], "missing": index["missing"]}))
            return 0
        old = Path(args.index).read_text(encoding="utf-8")
        if old != text:
            print(f"catbench_index: {args.index} differs from a rebuild of the cached sources", file=sys.stderr)
            return 1
        print(f"catbench_index: {args.index} matches a rebuild ({index['n_datasets']} datasets)")
        return 0
    if args.cmd == "select":
        index = json.loads(Path(args.index).read_text(encoding="utf-8"))
        res = select(index, _split(args.functional), _split(args.exclude_flags), _split(args.material),
                     _split(args.include), _split(args.exclude))
        if args.json:
            print(json.dumps(res, indent=1))
        else:
            print(f"{res['n_selected']} datasets, {res['n_reactions_kept']} reactions (rule v{res['rule_version']})")
            for r in res["selected"]:
                print(f"  {r['pubId']:<30} {r['n_kept']:>5}/{r['n_reactions']:<5} d3={'on ' if r['d3'] else 'off'} "
                      f"{','.join(r['functional'] or [])}  [{r['rule']}] {r['action']}")
        return 0
    q = query_from(args)
    if args.cmd == "search":
        index = json.loads(Path(args.index).read_text(encoding="utf-8"))
        rows = search(index, q, args.top)
        if args.json:
            print(json.dumps({"query": q, "weights": WEIGHTS, "rule_version": index.get("rule_version"),
                              "results": rows}, indent=1))
        else:
            print(f"weights {WEIGHTS} (rule v{index.get('rule_version')})")
            for r in rows:
                print(f"{r['score']:.3f}  {r['pubId']:<32} n={r['n_reactions']:<5} {r['fields']}")
        return 0
    # filter
    src = Path(args.dataset)
    if src.is_file():
        raw = src.read_bytes()
        data, source = json.loads(raw), {"kind": "file", "file": str(src), "sha256": hashlib.sha256(raw).hexdigest()}
    else:
        data, source = load_dataset(args.dataset, Path(args.cache), Path(args.raw_dir) if args.raw_dir else None)
        if data is None:
            print(f"catbench_index: no data for {args.dataset} ({source['note']}); run fetch first", file=sys.stderr)
            return 2
    out_data, kept, dropped = filter_dataset(data, q)
    if not kept:
        print(json.dumps({"kept": 0, "error": "the filter keeps no reaction", "query": q}))
        return 1
    out = Path(args.out) / "raw_data"
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{args.tag}_adsorption.json"
    if target.exists():
        print(f"catbench_index: {target} exists; pick a new --tag or --out", file=sys.stderr)
        return 2
    body = json.dumps(out_data).encode()
    target.write_bytes(body)
    prov = {"source_dataset": args.dataset, "source": source, "query": q, "rule_version": RULE_VERSION,
            "n_source": len(kept) + len(dropped), "n_kept": len(kept), "kept": kept, "dropped": dropped,
            "output": target.name, "output_sha256": hashlib.sha256(body).hexdigest()}
    (out / f"{args.tag}_adsorption.provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    print(json.dumps({"out": str(target), "kept": len(kept), "dropped": len(dropped)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
