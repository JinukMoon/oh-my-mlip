#!/usr/bin/env python3
"""catbench_grid.py -- models x datasets: one catbench_campaign per dataset, resumable,
then one ranking with MAE per category and blind spots.

The datasets come from a `catbench_index.py select --json` plan (each selected dataset
with its D3 setting and whether it is used whole or filtered to the plan's materials)
or from --datasets (pubIds, used whole, D3 off). Per dataset, in <out>/<tag>/:

  1. raw_data/<tag>_adsorption.json from the index cache (`catbench_index.py filter`;
     kept, never rewritten, on a rerun),
  2. `catbench_campaign.py --dataset <that file> --models ... [--d3] --out <out>/<tag>`,
     skipped when a finished campaign there already has every model ok,
  3. its row in <out>/grid_status.json: per model the campaign's status (the cells).

Then `catbench_rank.py --categories` over every dataset whose report exists writes
<out>/report/rank.{md,json}. Run it detached and poll:

  nohup python3 scripts/catbench_grid.py --plan plan.json --models A,B,C --out <dir> > <dir>.log 2>&1 &
  python3 scripts/catbench_grid.py report --out <dir>
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HOME = Path(__file__).resolve().parent.parent
OK = ("ok", "oom_retried_ok")
SKIPPED = ("skipped_catbench_false", "skipped_env_missing")


def plan_rows(args) -> list[dict]:
    if args.plan:
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        material = plan["query"]["material"]
        return [{"pubId": r["pubId"], "d3": bool(r["d3"]),
                 "material": None if r["action"] == "use as is" else material,
                 "tag": r["pubId"] if r["action"] == "use as is" else f"{r['pubId']}_{'_'.join(material)}"}
                for r in plan["selected"]]
    return [{"pubId": p, "d3": False, "material": None, "tag": p}
            for p in (x.strip() for x in args.datasets.split(",")) if p]


def campaign_done(status: Path) -> bool:
    if not status.is_file():
        return False
    st = json.loads(status.read_text(encoding="utf-8"))
    rows = [r for n, r in st.get("models", {}).items() if not n.startswith("(")]
    return bool(st.get("finished")) and bool(rows) and all(r["status"] in OK + SKIPPED for r in rows) \
        and (st.get("steps", {}).get("report") or {}).get("returncode") == 0


def run(cmd: list[str], log: Path) -> int:
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"\n$ {' '.join(cmd)}\n")
        fh.flush()
        return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(HOME)).returncode


def save(out: Path, state: dict) -> None:
    state["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    tmp = out / "grid_status.json.tmp"
    tmp.write_text(json.dumps(state, indent=1) + "\n")
    tmp.replace(out / "grid_status.json")


def grid(args) -> int:
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = plan_rows(args)
    state = {"finished": False, "models": args.models, "plan": args.plan, "datasets": {}}
    py = sys.executable
    for r in rows:
        d = out / r["tag"]
        cell = state["datasets"].setdefault(r["tag"], {"pubId": r["pubId"], "d3": r["d3"],
                                                       "material": r["material"]})
        data = d / "raw_data" / f"{r['tag']}_adsorption.json"
        if not data.is_file():
            cmd = [py, str(HOME / "scripts" / "catbench_index.py"), "filter", "--dataset", r["pubId"],
                   "--out", str(d), "--tag", r["tag"]]
            if r["material"]:
                cmd += ["--material", ",".join(r["material"])]
            d.mkdir(parents=True, exist_ok=True)
            if run(cmd, out / "grid.log") != 0:
                cell["status"] = "dataset_failed"
                save(out, state)
                continue
        status = d / ".campaign" / "status.json"
        if campaign_done(status):
            cell["status"] = "cached"
        else:
            cmd = [py, str(HOME / "scripts" / "catbench_campaign.py"), "--dataset", str(data),
                   "--models", args.models, "--out", str(d)] + (["--d3"] if r["d3"] else []) + \
                  (["--runner", args.runner] if args.runner else [])
            cell["status"] = "running"
            save(out, state)
            run(cmd, out / "grid.log")
            cell["status"] = "done" if campaign_done(status) else "incomplete"
        st = json.loads(status.read_text(encoding="utf-8")) if status.is_file() else {}
        cell["cells"] = {n: c["status"] for n, c in st.get("models", {}).items()}
        save(out, state)
    results = [(out / t / "result", out / t / "report" / "mae_table.csv") for t in state["datasets"]
               if (out / t / "report" / "mae_table.csv").is_file()]
    if results:
        cmd = [py, str(HOME / "scripts" / "catbench_rank.py"), "--categories", "--out", str(out / "report")]
        for res, table in results:
            cmd += ["--result", str(res), "--mae-table", str(table)]
        (out / "report").mkdir(parents=True, exist_ok=True)
        state["rank_log"] = str(out / "report" / "rank.log")
        state["rank_returncode"] = run(cmd, out / "report" / "rank.log")
        ok = state["rank_returncode"] == 0
        state["rank_md"] = str(out / "report" / "rank.md") if ok else None
        if ok:
            rj = json.loads((out / "report" / "rank.json").read_text(encoding="utf-8"))
            # models the cross-dataset tables could not include (missing from some dataset)
            state["left_out"] = sorted(set(rj.get("categories", {}).get("left_out", []))
                                       | set(rj.get("macro", {}).get("left_out", [])))
    else:
        state["rank_returncode"], state["rank_log"] = None, None
    state["finished"] = True
    save(out, state)
    print(json.dumps({"finished": True, "datasets": {t: c["status"] for t, c in state["datasets"].items()},
                      "rank_returncode": state.get("rank_returncode"), "rank_log": state.get("rank_log"),
                      "rank_md": state.get("rank_md"), "left_out": state.get("left_out", [])}))
    return 0 if state.get("rank_returncode") in (0, None) else 1


def report(args) -> int:
    path = Path(args.out).resolve() / "grid_status.json"
    if not path.is_file():
        print(json.dumps({"finished": False, "started": False}))
        return 0
    st = json.loads(path.read_text(encoding="utf-8"))
    models = sorted({m for c in st["datasets"].values() for m in c.get("cells", {}) if not m.startswith("(")})
    print("| dataset | d3 | " + " | ".join(models) + " |")
    print("|---|---|" + "---|" * len(models))
    for t, c in st["datasets"].items():
        print(f"| {t} | {'on' if c['d3'] else 'off'} | " + " | ".join(c.get("cells", {}).get(m, c.get("status", "-"))
                                                                for m in models) + " |")
    print(json.dumps({"finished": st["finished"], "rank_returncode": st.get("rank_returncode"),
                      "rank_log": st.get("rank_log"), "rank_md": st.get("rank_md"), "left_out": st.get("left_out", [])}))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", nargs="?", default="run", choices=("run", "report"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", help="catbench_index.py select --json output")
    ap.add_argument("--datasets", help="comma-separated pubIds (used whole, D3 off)")
    ap.add_argument("--models", help="versions or families, as catbench_campaign takes them")
    ap.add_argument("--runner", default=None, help="TEST ONLY: passed to catbench_campaign")
    args = ap.parse_args(argv)
    if args.mode == "report":
        return report(args)
    if not args.models or not (args.plan or args.datasets):
        print("need --models and --plan or --datasets", file=sys.stderr)
        return 2
    return grid(args)


if __name__ == "__main__":
    sys.exit(main())
