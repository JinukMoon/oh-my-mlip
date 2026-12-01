---
name: finetune
description: Fine-tune an oh-my-mlip model on your own dataset from a foundation checkpoint. Triggers on requests to fine-tune, continue training, or adapt a model to custom data — "fine-tune MACE on my data", "continue training SevenNet", "train DeePMD with my extxyz frames" — even when "oh-my-mlip" or "finetune" is not named.
argument-hint: "<model> --dataset PATH [--out DIR] [--epochs N] [--emit-only] [--slurm]"
---

Every command runs from the hub: `cd "$OH_MY_MLIP_HOME" && source env.sh && <command>`.

1. Your only judgment here is the data. Convert the user's raw data with
   `python3 scripts/ft_dataset.py <input> ...`, choosing the energy and force keys
   the data uses.
2. `python3 scripts/ft_run.py <Model> --dataset <file> [--out DIR] [--epochs N]`.
   It applies the framework's own default recipe. Use `--epochs` only when the
   user gives a budget.
3. `python3 scripts/ft_verify.py <ckpt> --model <Model> --json`. Report its JSON as printed.

Never write a trainer config or a training loop yourself.

Read further only if needed:
- per-framework settings and families without a builder: `docs/agent/workflows.md §3C`;
- a whole job: `recipes/finetune.md`.
