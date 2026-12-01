---
name: run
description: Run a single-point energy/forces calculation or structure relaxation with any oh-my-mlip MLIP. Triggers on requests to run, compute, calculate, or relax a structure with a specific model (MACE, SevenNet, NequIP, ORB, etc.) via oh-my-mlip. Also triggers on GENERIC natural-language compute intent — "single-point this structure with an MLIP", "relax this POSCAR with a machine-learning (interatomic) potential / ML force field" — even when no specific model and no "oh-my-mlip" is named; when no model is given, present oh_my_mlip.list_models() and confirm the choice (MACE is the quickstart default). Do NOT trigger on purely conceptual MLIP questions with no structure/compute intent.
argument-hint: "<model name> [--relax] [--d3] [--structure PATH]"
---

Every command runs from the hub: `cd "$OH_MY_MLIP_HOME" && source env.sh && <command>`.

- **Single point:** `python3 run_examples/single_point.py <Model> --structure <file> --json`.
  Report its JSON line as printed.
- **Relaxation:** `<python> run_examples/relax.py <Model> --structure <file>`, where
  `<python>` is the interpreter `oh_my_mlip.resolve(<Model>)["python"]` names.
  Report `relaxed.extxyz` and the printed `converged`, `final fmax` and `steps`.
- **No env yet:** run `/oh-my-mlip:setup <Model>` first.

Never wrap these launchers in a runner of your own, and never pass a structure
other than the user's.

Read further only if needed:
- calculator lines for the user's own script: `docs/agent/workflows.md §3A`;
- a whole job with a plan and evidence: `recipes/run.md`.
