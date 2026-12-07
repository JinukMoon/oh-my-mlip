---
name: finetune
description: Fine-tune an oh-my-mlip model on your own dataset from a foundation checkpoint. Triggers on requests to fine-tune, continue training, or adapt a model to custom data — "fine-tune MACE on my data", "continue training SevenNet", "train DeePMD with my extxyz frames" — even when "oh-my-mlip" or "finetune" is not named.
argument-hint: "<model> --dataset PATH [--out DIR] [--epochs N] [--emit-only] [--slurm]"
---

Every command runs from the hub: `cd "$OH_MY_MLIP_HOME" && source env.sh && <command>`.

Your judgment is limited to two things:
- **The data.** When the user's frames are not extxyz with energies and forces,
  convert them with `python3 scripts/ft_dataset.py --input <files> --to <format> --out <dir>`.
- **The budget.** Only when the user names one. The default is each family's own
  fine-tune recipe.
- **Values a recipe leaves empty.** TACE has no batch size and DPA-4 no learning rate
  upstream. A row that fails with "has no resolved value" or "pass --lr" needs one from
  the user, passed as `--ft-args '<model>=--batch-size 4'` (repeatable).

Start in the background:
`nohup python3 scripts/ft_campaign.py --dataset <extxyz> --models <A,B | all> [--epochs N | --gpu-hours-cap H] --out <dir> > <dir>.log 2>&1 &`

Follow it with `python3 scripts/ft_campaign.py report --out <dir> --wait`, repeated
until `"finished": true`. Then report `<dir>/results.md` as printed: held-out E/F
MAE before and after, training time, and time per frame.

The campaign does the rest:
- splits the data once, shared by every model;
- trains with `scripts/ft_run.py`;
- scores held-out frames with `scripts/ft_verify.py --eval`.

Never write a trainer config, a training loop or an evaluation script yourself.

Read further only if needed:
- per-framework settings and the families without a builder: `docs/agent/workflows.md §3C`;
- a whole job: `recipes/finetune.md`.
