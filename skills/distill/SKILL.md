---
name: distill
description: Distill any oh-my-mlip teacher MLIP into a CPU-deployable LAMMPS NN-MTP student via the onthefly-distill (GPL-2.0, orchestrated sibling repo) active-learning loop. Triggers on requests to distill, compress, or convert a foundation MLIP into a fast LAMMPS potential — "distill MACE into a LAMMPS student", "onthefly-distill", "NN-MTP student", "AL loop for a student potential", "shrink this teacher into something CPU-deployable" — even when "oh-my-mlip" or "distill" is not named.
argument-hint: "--teacher <variant> --structure <file> --work <dir> [--target-ps F]"
---

Every command runs from the hub: `cd "$OH_MY_MLIP_HOME" && source env.sh && <command>`.

Choose the teacher, the structure and `--target-ps` only when the user left them
open, and ask once for the engine checkout when `$ONTHEFLY_REPO` is unset. Then run:

`python3 scripts/distill_campaign.py start --teacher <variant> --structure <file> --work <dir> [--repo <engine>] [--target-ps P] [--acceptance ...]`

It does every step:
- writes the work dir (`scripts/distill_bootstrap.py`);
- builds LAMMPS when it is missing (`scripts/build_lammps_nnmtp.sh`);
- starts the active-learning loop in the background;
- runs `scripts/distill_verify.py` at the end when there is an acceptance file.

Running the same `start` again resumes a stopped run and never starts a second one.

Follow it with `python3 scripts/distill_campaign.py report --work <dir> --wait`,
repeated until `"finished": true`. Report its `ok`, `al_status`, `verify` and any `error` as printed.

Never edit the generated loop or its inputs.

Read further only if needed:
- acceptance limits and held-out data: `docs/agent/workflows.md §3D`;
- a whole job: `recipes/distill.md`.
