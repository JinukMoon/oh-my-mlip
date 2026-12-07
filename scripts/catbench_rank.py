#!/usr/bin/env python3
"""catbench_rank.py -- rank models on one or more catbench results and say whether
there is a clear winner.

MAE is catbench's own number. A reaction's model value is the calculation catbench
uses (`final.median_num` of `<model>_result.json`), so the mean of the per-reaction
errors here IS catbench's MAE_total. When a catbench table is given (`--mae-table`,
the `mae_table.csv` catbench_report.py writes), every model's reconstruction is
checked against it and the script stops on a mismatch instead of ranking on numbers
catbench did not produce.

Per dataset: models ranked by MAE_total, with catbench's anomaly counts. Over several
datasets: the macro MAE (mean of per-dataset MAEs, so one large dataset does not
decide the ranking) next to the pooled one.

A model run with D3 on a D3 dataset is stored by catbench as `<version>_D3`; it is ranked
under its version name (marked d3) so that one model lines up across D3 and non-D3 datasets.

The compared models: the complete ones (every reaction any model has); if fewer than two
are complete, the models with the most reactions; if still fewer than two, all models. An
incomplete model outside that pool is listed with its MAE but is never best or runner-up,
since its MAE is over an easier or harder subset.

Clear winner (rule version below): the compared models are ranked on the reactions all of
them have, and the best is tested against EVERY other compared model by a paired bootstrap
of the difference in mean absolute error (fixed seed). The line recommends the best model
only when
  n_shared >= MIN_REACTIONS  and  min over the others of P(best has the lower MAE) >= MIN_PROB;
otherwise it says "no clear winner" and why.

  python3 scripts/catbench_rank.py --result <campaign>/result [--result <other>/result ...]
         [--mae-table <campaign>/report/mae_table.csv ...] [--models A,B] [--out <dir>]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

RULE_VERSION = "3"
CATEGORY_FIELDS = ("material", "family")
MIN_CELL = 5          # reactions; a category with fewer is shown but never called a blind spot
MIN_CATEGORIES = 4    # a quartile over fewer qualifying categories says nothing: no blind spots then
MIN_REACTIONS = 20
MIN_PROB = 0.95
N_BOOT = 2000
SEED = 0
MAE_TOL = 1e-6


def model_errors(result_dir: Path, model: str) -> dict:
    """reaction -> signed error (model - DFT), from catbench's median calculation."""
    data = json.loads((result_dir / model / f"{model}_result.json").read_text(encoding="utf-8"))
    out = {}
    for rxn, r in data.items():
        if rxn == "calculation_settings" or not isinstance(r, dict) or "final" not in r:
            continue
        calc = r.get(str(r["final"]["median_num"])) or {}
        if "ads_eng" in calc:
            out[rxn] = calc["ads_eng"] - r["reference"]["ads_eng"]
    return out


def anomaly_counts(result_dir: Path, model: str) -> dict:
    f = result_dir / model / f"{model}_anomaly_detection.json"
    if not f.is_file():
        return {}
    d = json.loads(f.read_text(encoding="utf-8"))
    return {k: len(v) for k, v in d.items() if isinstance(v, list)}


def read_mae_table(path: Path) -> dict:
    with path.open(encoding="utf-8") as fh:
        return {row["MLIP_name"]: float(row["MAE_total"]) for row in csv.DictReader(fh) if row.get("MAE_total")}


def paired_bootstrap(a: list[float], b: list[float]) -> float:
    """P(mean|a| < mean|b|) under resampling of the shared reactions."""
    rng = random.Random(SEED)
    n, wins = len(a), 0
    diff = [abs(x) - abs(y) for x, y in zip(a, b)]
    for _ in range(N_BOOT):
        s = sum(diff[rng.randrange(n)] for _ in range(n))
        wins += s < 0
    return wins / N_BOOT


def base_name(name: str) -> tuple[str, bool]:
    """catbench result name -> (model name across datasets, D3 on)."""
    return (name[:-3], True) if name.endswith("_D3") else (name, False)


def rank_dataset(result_dir: Path, models: list[str] | None, table: dict | None) -> dict:
    names = sorted(p.name for p in result_dir.iterdir()
                   if p.is_dir() and (p / f"{p.name}_result.json").is_file())
    if models:
        # an exact name first; `A` also picks `A_D3` only when there is no plain `A` run
        names = [m for m in names if m in models or (base_name(m)[0] in models and base_name(m)[0] not in names)]
    bases = [base_name(m)[0] for m in names]
    clash = sorted({b for b in bases if bases.count(b) > 1})
    if clash:
        raise SystemExit(f"catbench_rank: {result_dir} has both a D3 and a non-D3 run of {clash}; "
                         "rank them separately (--models)")
    rows, errors = [], {}
    for m in names:
        err = model_errors(result_dir, m)
        if not err:
            continue
        mae = sum(abs(e) for e in err.values()) / len(err)
        if table is not None:
            if m not in table:
                raise SystemExit(f"catbench_rank: {m} is not in the catbench table")
            if abs(table[m] - mae) > MAE_TOL:
                raise SystemExit(f"catbench_rank: {m} reconstructed MAE {mae:.6f} != catbench {table[m]:.6f}")
        base, d3 = base_name(m)
        errors[base] = err
        rows.append({"model": base, "result_name": m, "d3": d3, "mae_total": mae, "n_reactions": len(err),
                     "anomalies": anomaly_counts(result_dir, m)})
    rows.sort(key=lambda r: (r["mae_total"], r["model"]))
    # complete = has every reaction any model has (the union); MAEs over different sets don't compare
    union = set().union(*errors.values()) if errors else set()
    for i, r in enumerate(rows, 1):
        r["rank"] = i
        r["complete"] = set(errors[r["model"]]) == union
    return {"result": str(result_dir), "checked_against_catbench_table": table is not None,
            "models": rows, "_errors": errors}


def verdict(rows: list[dict], errors: dict) -> dict:
    if len(rows) < 2:
        return {"clear_winner": False, "why": "fewer than two models finished"}
    # the pool: complete models; failing two of those, the models with the most reactions;
    # failing that, every model. All pool models are compared on the same reactions (those
    # every pool model has) and the best must beat each of the others there.
    complete = [r for r in rows if r.get("complete", True)]
    most = max(r["n_reactions"] for r in rows)
    if len(complete) >= 2:
        pool = complete
    elif sum(r["n_reactions"] == most for r in rows) >= 2:
        pool = [r for r in rows if r["n_reactions"] == most]
    else:
        pool = rows
    names = [r["model"] for r in pool]
    left = [r["model"] for r in rows if r["model"] not in names]
    common = sorted(set.intersection(*[set(errors[m]) for m in names]))
    basis = "all reactions" if pool is complete else f"the {len(common)} reactions every compared model has"
    if not common:
        return {"clear_winner": False, "incomplete": left, "why": "no reaction is shared by the compared models"}
    order = sorted((sum(abs(errors[m][x]) for x in common) / len(common), m) for m in names)
    (mae1, best), (mae2, second) = order[0], order[1]
    out = {"best": best, "runner_up": second, "n_shared": len(common), "basis": basis, "gap_ev": mae2 - mae1}
    if left:
        out["incomplete"] = left
    if len(common) < MIN_REACTIONS:
        return {**out, "clear_winner": False, "why": f"only {len(common)} shared reactions (< {MIN_REACTIONS})"}
    # P(best lower) against every other compared model; the weakest one decides
    probs = {m: paired_bootstrap([errors[best][r] for r in common], [errors[m][r] for r in common])
             for _, m in order[1:]}
    weakest = min(probs, key=probs.get)
    p = probs[weakest]
    out["p_best_lower"] = p
    if weakest != second:
        out["closest_by_p"] = weakest
    if p < MIN_PROB:
        return {**out, "clear_winner": False, "why": f"P(best lower than {weakest}) = {p:.2f} < {MIN_PROB}"}
    return {**out, "clear_winner": True, "why": f"P(best lower) >= {p:.3f} against every model on {len(common)} shared reactions"}


def line(v: dict, label: str) -> str:
    if "best" not in v:
        return f"{label}: no recommendation ({v['why']})"
    if v.get("incomplete"):
        v = {**v, "why": f"{v['why']}; not ranked, incomplete: {', '.join(v['incomplete'])}"}
    if v.get("basis", "all reactions") != "all reactions":
        v = {**v, "why": f"{v['why']}; compared on {v['basis']}"}
    if v["clear_winner"]:
        return (f"{label}: use {v['best']} (MAE lower than {v['runner_up']} by {v['gap_ev']:.3f} eV; "
                f"{v['why']})")
    return f"{label}: no clear winner between {v['best']} and {v['runner_up']} (gap {v['gap_ev']:.3f} eV; {v['why']})"


def categories(sets: list[dict]) -> dict:
    """MAE per category per model over all given datasets (reactions keyed by dataset so
    two datasets never merge a reaction), using the index's category rule. A blind spot is
    a category (n >= MIN_CELL for every model) that is among every model's own worst
    max(1, n//4) categories of that field (its worst quartile)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import catbench_index as ci
    models = sorted(set.intersection(*[set(d["_errors"]) for d in sets])) if sets else []
    left_out = sorted(set().union(*[set(d["_errors"]) for d in sets]) - set(models)) if sets else []
    if left_out:
        print(f"catbench_rank: categories leave out {', '.join(left_out)} (not in every dataset)", file=sys.stderr)
    if sets and not models:
        print("catbench_rank: no model is in every dataset; the category table is empty", file=sys.stderr)
    out = {"index_rule_version": ci.RULE_VERSION, "min_cell": MIN_CELL, "min_categories": MIN_CATEGORIES,
           "models": models, "left_out": left_out, "fields": {}}
    for field in CATEGORY_FIELDS:
        cells: dict = {}
        for d in sets:
            for m in models:
                for rxn, err in d["_errors"][m].items():
                    cat = ci.fields_from_key(rxn)[field]
                    cells.setdefault(cat, {}).setdefault(m, []).append(abs(err))
        table = {cat: {m: {"mae": sum(v) / len(v), "n": len(v)} for m, v in per.items()}
                 for cat, per in sorted(cells.items())}

        def q75(m):
            vals = sorted(table[c][m]["mae"] for c in table if m in table[c] and table[c][m]["n"] >= MIN_CELL)
            return vals[-max(1, len(vals) // 4)] if vals else None   # the model's worst n//4 categories
        thr = {m: q75(m) for m in models}
        enough = all(sum(1 for c in table if m in table[c] and table[c][m]["n"] >= MIN_CELL) >= MIN_CATEGORIES
                     for m in models)
        blind = [c for c, per in table.items()
                 if models and enough and all(m in per and per[m]["n"] >= MIN_CELL and thr[m] is not None
                                   and per[m]["mae"] >= thr[m] for m in models)]
        out["fields"][field] = {"table": table, "q75": thr, "blind_spots": blind}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--result", action="append", required=True, help="a catbench result/ directory (repeatable)")
    ap.add_argument("--mae-table", action="append", default=[], help="catbench_report mae_table.csv, one per --result")
    ap.add_argument("--models", default=None)
    ap.add_argument("--out", default=None, help="writes rank.json and rank.md here")
    ap.add_argument("--categories", action="store_true",
                    help="also MAE per material class and adsorbate family per model (index rule), with blind spots")
    args = ap.parse_args(argv)
    if args.mae_table and len(args.mae_table) != len(args.result):
        print("give one --mae-table per --result, or none", file=sys.stderr)
        return 2
    models = [m.strip() for m in args.models.split(",")] if args.models else None
    sets = []
    for i, r in enumerate(args.result):
        table = read_mae_table(Path(args.mae_table[i])) if args.mae_table else None
        d = rank_dataset(Path(r), models, table)
        d["verdict"] = verdict(d["models"], d["_errors"])
        d["line"] = line(d["verdict"], Path(r).resolve().parent.name)
        sets.append(d)
    report = {"rule_version": RULE_VERSION, "min_reactions": MIN_REACTIONS, "min_prob": MIN_PROB,
              "n_boot": N_BOOT, "seed": SEED, "datasets": [{k: v for k, v in d.items() if k != "_errors"} for d in sets]}
    if len(sets) > 1:
        common = sorted(set.intersection(*[{r["model"] for r in d["models"]} for d in sets]))
        macro = []
        for m in common:
            maes = [next(r["mae_total"] for r in d["models"] if r["model"] == m) for d in sets]
            pooled = [e for d in sets for e in d["_errors"][m].values()]
            macro.append({"model": m, "macro_mae": sum(maes) / len(maes),
                          "pooled_mae": sum(abs(e) for e in pooled) / len(pooled), "n_reactions": len(pooled)})
        macro.sort(key=lambda r: (r["macro_mae"], r["model"]))
        report["macro"] = {"models_in_every_dataset": common, "ranking": macro,
                           "left_out": sorted({r["model"] for d in sets for r in d["models"]} - set(common))}
    if args.categories:
        report["categories"] = categories(sets)
    for d in sets:
        print(d["line"])
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "rank.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
        md = []
        for d in report["datasets"]:
            md += [f"## {Path(d['result']).resolve().parent.name}", "", d["line"], "",
                   "| rank | model | MAE_total (eV) | N | anomalies |", "|---|---|---|---|---|"]
            for r in d["models"]:
                an = sum(v for k, v in r["anomalies"].items() if k != "normal")
                n = f"{r['n_reactions']}" + ("" if r["complete"] else " (incomplete)")
                md.append(f"| {r['rank']} | {r['model']} | {r['mae_total']:.3f} | {n} | {an} |")
            md.append("")
        if "macro" in report:
            md += ["## Macro over datasets", "", "| model | macro MAE (eV) | pooled MAE (eV) | N |", "|---|---|---|---|"]
            md += [f"| {r['model']} | {r['macro_mae']:.3f} | {r['pooled_mae']:.3f} | {r['n_reactions']} |"
                   for r in report["macro"]["ranking"]]
            if report["macro"]["left_out"]:
                md += ["", f"Left out (not in every dataset): {', '.join(report['macro']['left_out'])}"]
        if "categories" in report:
            cat = report["categories"]
            if cat["left_out"]:
                md += ["", f"Category tables leave out (not in every dataset): {', '.join(cat['left_out'])}"]
            for field, f in cat["fields"].items():
                md += ["", f"## MAE (eV) by {field} (cells: MAE (n); rule v{cat['index_rule_version']})", "",
                       "| " + field + " | " + " | ".join(cat["models"]) + " |",
                       "|---|" + "---|" * len(cat["models"])]
                for c, per in f["table"].items():
                    md.append(f"| {c}{' (blind spot)' if c in f['blind_spots'] else ''} | " + " | ".join(
                        f"{per[m]['mae']:.3f} ({per[m]['n']})" if m in per else "-" for m in cat["models"]) + " |")
        (out / "rank.md").write_text("\n".join(md) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
