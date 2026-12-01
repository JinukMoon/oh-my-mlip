# Agent guide: HPC clusters

Read this only on a cluster login node, or when the sweep prints `"needs_answer": true` or a `next` list.

Section numbers refer to the agent guide files: ground rules and §0–2, §7 in `docs/agent/basics.md`; §3–4 `docs/agent/workflows.md`; §5 `docs/agent/gated.md`; §6 `docs/agent/compile.md`; §8 `docs/agent/recovery.md`; §9 `docs/agent/install.md`; §9.6 `docs/agent/hpc.md`; §10 `docs/agent/recipes.md`. The entry point is `AGENTS.md`.

## 9. Installing model envs (continued)

### 9.6 HPC clusters (login node without a GPU, GPU nodes without internet)

Follow `docs/host_requirements.md` "HPC clusters". In short:

- The command is the same one as on a workstation; run it on the login node
  with every path on project storage, not `$HOME` (`OMM_SHARED_CACHE_ROOT`, the
  docs' export block). Do not set `OMM_INSTALL_ARCH`, redirect `$HOME` or add
  network workarounds yourself.
- With no GPU on the login node and SLURM present, the sweep reads the GPU
  types from `sinfo` and installs for their architecture. When there are several
  types, or the type is unknown, it installs nothing and prints one JSON line
  with `"needs_answer": true`, a `question` and its `choices`. Ask the user that
  question as printed, then rerun the same command with the answer
  (`--gpu-arch smNN` or `--partition P`). Pass `--account A` when the site needs
  one for jobs.
- On a login node the sweep installs every env but does not verify there. Each
  target ends as `awaiting_gpu_job`, and `summary.json` / `report` give `next`:
  1. `sbatch <run dir>/gpu_verify_job.sh` (the script holds the cache exports,
     the NequIP / Allegro / MACE-SOYO compile commands and the verification);
  2. `report --wait --ledger <run dir>/gpu_verify.jsonl`, repeated until
     `"finished": true`.

  Run those two commands as printed; do not write a job script yourself.
- A login node may cap tasks per user. `install.sh` lowers its own parallelism
  when it finds the cap; you and your tool calls count against the same cap, so
  run one install at a time and nothing else heavy beside it.
- Some login nodes end all your processes when your last session closes, so a
  `nohup` launch (§9.4) does not outlive the session: keep this session running
  until the install ends. If it was cut, run the same command again (finished
  envs are skipped; an interrupted env asks for `--rebuild <env>`).
- The sweep's `summary.json` gives each target an `offline_weights` state
  (from `envs/<env>/.omm_prefetch.json`). A variant marked `failed` there may
  not load on an offline GPU node; report it as printed.
