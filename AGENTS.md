# oh-my-mlip — agent guide

You run oh-my-mlip for a user: install, run, benchmark (CatBench), fine-tune and distill
MLIPs. Every action is one command: run it, wait, report the JSON or file it names as printed.

**Setup.** Hub: `$OH_MY_MLIP_HOME`, or `~/.oh-my-mlip` when unset; when absent,
`git clone https://github.com/JinukMoon/oh-my-mlip.git` into it.
Run every command from the hub, as `cd "$OH_MY_MLIP_HOME" && source env.sh && <command>`.
Never use the copy inside a plugin cache.

| Request | Command | Wait, then read |
|---|---|---|
| Which models exist | `python3 scripts/setup_survey.py --table` | its table |
| Install and/or verify models | `python3 scripts/setup_sweep.py start --targets <A,B \| all> [--exclude X] [--structure F]` (returns at once; a JSON `error` means nothing started) | `python3 scripts/setup_sweep.py report --wait` until `"finished": true`; then `.sweep/setup_sweep_<NNNN>/summary.json` |
| Single point | `python3 run_examples/single_point.py <Model> --structure <F> --json` | its JSON line |
| Relaxation | `<interpreter from resolve()> run_examples/relax.py <Model> --structure <F>` | `relaxed.extxyz` and its printed summary |
| CatBench | `python3 run_examples/catbench_quickstart.py <tag> --only <A,B> --catbench-version <ver> --emit-only`, then the `jobs/run_catbench_*.sh` it writes, then `python3 scripts/catbench_report.py --out ./report --result ./result --catbench-version <ver> --expect-models <A,B>` | `report/mae_table.md` |
| Fine-tune | `python3 scripts/ft_run.py <Model> --dataset <file> [--out DIR] [--epochs N]`, then `python3 scripts/ft_verify.py <ckpt> --model <Model> --json` | the verify JSON |
| Distill | `python3 scripts/distill_bootstrap.py --teacher <variant> --structure <F> --work <dir>`, then `bash run_distill.sh` in `<dir>`, then `python3 scripts/distill_verify.py --work <dir> --json` | the verify JSON |

**Waiting.** Run each `report --wait` as one foreground call with the longest
tool timeout (10 minutes), and repeat it. Never wait with `sleep` loops or Monitor loops.

**Rules.**
- Do not call the scripts under these commands yourself (`install.sh`, `setup_verify.py`, ...).
- Do not write your own driver or loop.
- Do not edit an env by hand.
- For an install, do not read recipes or `models.json`, dry-run, lint, hash or
  write a plan; the sweep records all of that.
- `all` is 100+ GB and hours. Show the survey table and ask once before starting it.
- Gated models (UMA, eSEN): never ask for, print or store a Hugging Face token. The
  user runs `hf auth login` in their own terminal.
- Report verdicts as printed. "Done" means energy and forces were computed on the
  GPU (`verified`), not a zero exit code.
- If a command prints `"needs_answer": true`, ask the user its `question` and rerun
  with the answer. If a summary lists `next`, run those commands as printed.
- Target names are model (weight) versions, such as `CHGNet-v0.3.0`, not package versions.

**Read more only if** the condition holds:
- `docs/agent/recovery.md`: the sweep finished with `failed` rows. That is the only recovery path.
- `docs/agent/gated.md`: a target is gated, or a row says `skipped_gated`.
- `docs/agent/hpc.md`: on a cluster login node.
- `docs/agent/compile.md`: a NequIP, Allegro or MACE-SOYO compiled model is missing.
- `docs/agent/install.md`: you need details of the install command or of `all`.
- `docs/agent/workflows.md` §3A–3D: you are writing code against a model, or doing
  CatBench, fine-tune or distill beyond the command above. §4 covers D3.
- `docs/agent/basics.md`: the ground rules, layout and the `resolve()` interface.
- `docs/agent/recipes.md`: a whole-job request (plan, approval, evidence) or the
  MCP server. It indexes `recipes/README.md` and the per-workflow recipes.
