---
name: catbench
description: Run the full-roster catbench adsorption benchmarking pipeline across oh-my-mlip models. Triggers on requests to benchmark, compare, or evaluate MLIPs on catalysis/adsorption tasks — including generic phrasing like "benchmark several machine-learning potentials on my adsorption dataset" — even when "oh-my-mlip" or "catbench" is not named. Do NOT trigger on literature-only comparison questions with no dataset/compute intent.
argument-hint: "[--dataset PATH] [--models MODEL1,MODEL2,...] [--d3]"
---

Every command runs from the hub: `cd "$OH_MY_MLIP_HOME" && source env.sh && <command>`.

Start the benchmark in the background:
`nohup python3 scripts/catbench_campaign.py --dataset <tag | path/to/<tag>_adsorption.json> --models <A,B | all> [--all-versions] [--d3] --out <dir> > <dir>.log 2>&1 &`

Follow it with `python3 scripts/catbench_campaign.py report --out <dir> --wait`: a
single foreground call with the longest tool timeout, repeated until
`"finished": true`. Then report `<dir>/report/mae_table.md` and the per-model
statuses as printed.

When the user names a system rather than a dataset ("which MLIP for CO on Pt-Ni?"),
find and cut the data first, then benchmark it with a ranking:
1. `python3 scripts/catbench_index.py search --elements <Pt,Ni> --adsorbates <CO> [--family C1] [--material alloy] [--functional PBE]`
   lists CatHub datasets with a per-field score; pick from the list, never from memory.
2. `python3 scripts/catbench_index.py filter --dataset <pubId> --out <dir> --tag <tag> [the same fields]`
   writes `<dir>/raw_data/<tag>_adsorption.json` and a provenance file with every dropped reaction.
3. Start the campaign on that file with `--rank`; `report --wait` then prints a
   `recommendation` line (a model, or "no clear winner") and `report/rank.md`.

For many datasets at once (models x datasets, MAE per material class and adsorbate
family, blind spots), make a plan with `python3 scripts/catbench_index.py select
--functional <PBE,RPBE> --material <metal,alloy> [--exclude-flags U,solvation] --json > plan.json`,
then `nohup python3 scripts/catbench_grid.py --plan plan.json --models <A,B> --out <dir> > <dir>.log 2>&1 &`
and `python3 scripts/catbench_grid.py report --out <dir>`; the result is `<dir>/report/rank.md`.

The campaign does every step:
- writes the jobs (`run_examples/catbench_quickstart.py` and `scripts/catbench_jobgen.py`);
- runs each model in turn, retrying once with calc_num 1 after a CUDA out-of-memory error;
- builds the report (`scripts/catbench_report.py`).

Never run those pieces by hand, and never hand-write a job, a calculator or a table.

Read further only if needed:
- converting the user's VASP data, or using their own calculator: `docs/agent/workflows.md §3B`
  (a raw tree with repeats and tests: list its candidates first with
  `scripts/catbench_vasp_candidates.py --source <tree> --slab <regex> --out c.json` and ask the
  user to pick every group it marks `needs_pick`, then write the dataset with
  `scripts/catbench_vasp_build.py --candidates c.json --basis gas:<formula> --name <tag> --out raw_data/<tag>_adsorption.json`);
- a whole job with a plan and evidence: `recipes/catbench.md`.
