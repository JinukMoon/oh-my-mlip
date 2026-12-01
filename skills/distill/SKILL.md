---
name: distill
description: Distill any oh-my-mlip teacher MLIP into a CPU-deployable LAMMPS NN-MTP student via the onthefly-distill (GPL-2.0, orchestrated sibling repo) active-learning loop. Triggers on requests to distill, compress, or convert a foundation MLIP into a fast LAMMPS potential — "distill MACE into a LAMMPS student", "onthefly-distill", "NN-MTP student", "AL loop for a student potential", "shrink this teacher into something CPU-deployable" — even when "oh-my-mlip" or "distill" is not named.
argument-hint: "--teacher <variant> --structure <file> --work <dir> [--target-ps F]"
---

Every command runs from the hub: `cd "$OH_MY_MLIP_HOME" && source env.sh && <command>`.

1. Once per machine: `bash scripts/build_lammps_nnmtp.sh --repo <engine>`.
2. `python3 scripts/distill_bootstrap.py --teacher <variant> --structure <file> --work <dir>`.
   Choose the teacher, the structure and `--target-ps` only when the user left them open.
3. `cd <dir> && nohup bash run_distill.sh > run_distill.log 2>&1 &`. Wait until it
   ends; rerunning the same script resumes it.
4. `python3 scripts/distill_verify.py --work <dir> --json`. Report its JSON as printed.

Never edit the generated loop or its inputs.

Read further only if needed:
- acceptance limits, held-out data, timing: `docs/agent/workflows.md §3D`;
- a whole job: `recipes/distill.md`.
