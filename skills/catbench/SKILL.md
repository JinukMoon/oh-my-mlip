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

The campaign does every step:
- writes the jobs (`run_examples/catbench_quickstart.py` and `scripts/catbench_jobgen.py`);
- runs each model in turn, retrying once with calc_num 1 after a CUDA out-of-memory error;
- builds the report (`scripts/catbench_report.py`).

Never run those pieces by hand, and never hand-write a job, a calculator or a table.

Read further only if needed:
- converting the user's VASP data, or using their own calculator: `docs/agent/workflows.md §3B`;
- a whole job with a plan and evidence: `recipes/catbench.md`.
