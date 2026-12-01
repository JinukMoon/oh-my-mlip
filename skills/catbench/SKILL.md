---
name: catbench
description: Run the full-roster catbench adsorption benchmarking pipeline across oh-my-mlip models. Triggers on requests to benchmark, compare, or evaluate MLIPs on catalysis/adsorption tasks — including generic phrasing like "benchmark several machine-learning potentials on my adsorption dataset" — even when "oh-my-mlip" or "catbench" is not named. Do NOT trigger on literature-only comparison questions with no dataset/compute intent.
argument-hint: "[--dataset PATH] [--models MODEL1,MODEL2,...] [--d3]"
---

Every command runs from the hub: `cd "$OH_MY_MLIP_HOME" && source env.sh && <command>`.

1. `python3 run_examples/catbench_quickstart.py <tag> --only <A,B> --catbench-version <ver> --emit-only`.
   It fetches the dataset when it is missing and writes one job per model through
   `scripts/catbench_jobgen.py`.
2. `bash jobs/run_catbench_<MLIP>.sh`, for each job it wrote, one model at a time.
3. `python3 scripts/catbench_report.py --out ./report --result ./result --catbench-version <ver> --expect-models <A,B>`.
   Report `report/mae_table.md` as printed.

Never hand-write a job file, a calculator or a table.

Read further only if needed:
- VASP data, your own calculator, D3 or SLURM: `docs/agent/workflows.md §3B`;
- a whole job with a plan and evidence: `recipes/catbench.md`.
