---
name: setup
description: Install an oh-my-mlip MLIP model environment and verify energy+force on GPU. Triggers on requests to "install", "set up", "setup", or "get working" any MLIP model (MACE, SevenNet, NequIP, Allegro, ORB, UMA, etc.) via oh-my-mlip. Also triggers when a user wants to run a model for the first time and the env is not yet materialized. Also triggers on GENERIC natural-language intent to use a machine-learning interatomic potential — "set up an MLIP", "install an ML potential / machine-learned force field / foundation interatomic potential" — even when no specific model and no "oh-my-mlip" is named; in that case show the roster printed by scripts/setup_survey.py --table and confirm the model choice (MACE is the quickstart default). Also triggers on requests to install SEVERAL models or ALL models at once — "install everything", "set up all the MLIPs", "MACE and SevenNet and ORB". Also triggers on ROSTER questions — "which MLIPs can I install", "list the available models", "what does oh-my-mlip support" — answered with the printed scripts/setup_survey.py --table output, no install. Works from ANY working directory: the skill never assumes the current directory is the oh-my-mlip repo. Do NOT trigger on purely informational MLIP discussion (papers, theory, definitions) with no install/run/roster intent.
argument-hint: "<model … | all | all except <model …>>  e.g. MACE-MPA-0 · MACE SevenNet ORB · all · all except UMA eSEN"
---

**Mandatory install command.** Any install or verification, of one model or many,
is exactly one call:
`cd "$OH_MY_MLIP_HOME" && source env.sh && python3 scripts/setup_sweep.py start --targets <names> [--targets-file <roster>] [--structure <file>]`.
It backgrounds itself and answers with one JSON line; an `error` there means
nothing started, so fix the call. It is then followed with
`setup_sweep.py report --wait` (it blocks until the sweep ends or nine minutes
pass; its `progress` field shows what is building, so no log reading in between)
until its final JSON line shows `"finished": true`; each `report --wait` is a single
foreground call given the longest tool timeout (ten minutes), never a sleep loop or a
Monitor loop. No dry runs, recipe or registry reading, linting, file hashing,
plan files or process checks beforehand: launch the sweep immediately, it
writes its own provenance record.
Never invoke `install.sh` yourself, never wrap it in a loop, and never write a
driver script of your own. Recovery comes only after that call has finished, only
for its `failed` rows, through the guardrail, followed by the same call for just
those names (`docs/agent/recovery.md`).

Roster questions ("which MLIPs can I install") install nothing: run
`python3 scripts/setup_survey.py --table` and show it as printed. For `all`, show
that table and ask once before starting. In an unattended run (the task says to
proceed without approval) start the sweep even when the survey says the disk may
not fit: the sweep checks free disk before every build and records the rest as
`skipped_disk`. Never remove an env to make room.

A row is done only when it is `verified`. `scripts/setup_verify.py` decides that
inside the sweep: energy and forces on the GPU. If its note shows `d3=fail`, say
"ready, D3 unavailable".

Read further only if needed:
- `failed` rows after the sweep: `docs/agent/recovery.md`, then `scripts/setup_guardrail.py`;
- gated targets: `docs/agent/gated.md`;
- a cluster login node: `docs/agent/hpc.md`;
- a whole job: `recipes/setup.md`.
