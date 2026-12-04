# Agent guide: installing model envs

`AGENTS.md` has the one install command; read this only for its details (targets, the `all` approval, polling, reading the result).

Section numbers refer to the agent guide files: ground rules and §0–2, §7 in `docs/agent/basics.md`; §3–4 `docs/agent/workflows.md`; §5 `docs/agent/gated.md`; §6 `docs/agent/compile.md`; §8 `docs/agent/recovery.md`; §9 `docs/agent/install.md`; §9.6 `docs/agent/hpc.md`; §10 `docs/agent/recipes.md`. The entry point is `AGENTS.md`.

## Installing or verifying models: one command

To install and/or verify any model or models, one or all of them, run exactly
this command, then poll it with `report --wait`:

```bash
cd "$OH_MY_MLIP_HOME" && source env.sh && \
  python3 scripts/setup_sweep.py start --targets <M1,M2,...> [--targets-file <file>] [--structure <file>]
python3 scripts/setup_sweep.py report --wait   # poll; the last line is JSON
```

`start` checks the arguments and every name first. A mistake prints one JSON line
with `"error"` and starts nothing. Otherwise the sweep moves itself to the
background, writing its output to the run directory, and `start` prints
`{"started": true, "ledger": ..., "poll": ...}`. `--targets` takes `A,B`, `A B` or a
repeated `--targets`.

Do not dry-run, inspect recipes, hash files, or check processes first; the sweep
does its own checks. Do not read recipes or `models.json`, lint, or write a plan
for an install either: the sweep records the hub commit, recipe sha256s, pins
and the dry-run plan in its run directory (`provenance.json`). Go straight to
the command, then `report --wait`. Run `report --wait` as one foreground call
with a 600000 ms tool timeout (it sleeps inside Python, which tools allow; a
command that starts with `sleep` may be blocked). Repeat it until
`"finished": true`. It replaces sleep loops and Monitor loops.

- Do not call `install.sh` directly, do not loop over it, and do not write your
  own driver script. The command above groups the targets by env, builds each
  env once, verifies every target, never stops on a failure, and keeps
  `.sweep/setup_sweep_<NNNN>/summary.json` up to date (status, note and log path
  per target).
- Target names are model (weight) versions from the registry, such as
  `CHGNet-v0.3.0`, not package versions. The recipe decides which packages
  install them; a different package version number is expected.
- `--targets-file` takes a roster JSON (`{"variants": [...]}`) or one name per
  line. `--structure` is the structure every verification runs on; give it when
  the task names one.
- `report --wait` blocks until the sweep finishes or 540 s pass, then prints
  the report. Repeat it until its last line says `"finished": true`. That line's
  `progress` names the running step, its minutes so far and the last line of
  its log; a long build is alive when that line moves, so do not open the logs
  between polls. Never poll with sleep loops or with repeated plain `report`.
- On an HPC login node the same command applies: if its output says
  `"needs_answer": true`, ask the user its `question`; if the summary has `next`,
  run those commands as printed (§9.6).
- Recovery is allowed only after it has finished, and only for rows marked
  `failed`. For each one, follow §9.4 "After the sweep": the guardrail
  (`scripts/setup_guardrail.py`) and §8. Then run the same command again with
  only those targets.

## 9. Installing model envs — one, several or all

This is the procedure behind `/oh-my-mlip:setup` and any request to install or
"get working" MLIPs. After an env is installed and verified here, §3 takes over.
`skills/setup/SKILL.md` only points into this section.

### 9.0 When the repository is not on disk yet

The working directory does not matter:

- use `$OH_MY_MLIP_HOME` if it is set and exists;
- otherwise clone `https://github.com/JinukMoon/oh-my-mlip.git` into
  `~/.oh-my-mlip` (envs land under it: about 5 to 15 GB per model);
- export `OH_MY_MLIP_HOME` for every child process, and run scripts and read
  documents from that clone;
- never use the copy of this repository inside an agent's plugin cache
  (`~/.claude/plugins/...`) as the hub: the host replaces it on every plugin
  update, and `install.sh`, `setup_survey.py`, `setup_verify.py`,
  `setup_sweep.py` and `adopt_env.py` refuse it;
- `install.sh` finds conda or mamba itself, also when this shell lacks it on
  PATH (§8 if it reports none);
- `source "$OH_MY_MLIP_HOME/env.sh" &&` in the same command as `install.sh`.

### 9.1 Listing what can be installed (installs nothing)

Run `python3 scripts/setup_survey.py --table` and show its table as printed: every
env with its state, disk need and gated models. Do not read `models.json`
yourself. Offer the install step, and mention that gated models need the
user's own Hugging Face login (§5).

### 9.2 Which targets

- Named models: pass them as given (`--targets A,B`); the sweep resolves each
  through the registry and keeps the user's order.
- `all`: `--targets all` (every framework in `models.json`, one env each).
- `all except <names>`: `--targets all --exclude <names>`.
- Naming the models, one or several, is the approval; `all` and
  `all except <names>` go through the gate in §9.3. Either way, a survey
  showing the disk may not fit, or a gated model without a token, is put to
  the user before anything is built.
- Unattended runs (the task says to proceed without approval, or nobody can
  answer): start the sweep with the targets as given. The survey's disk line is
  an upper estimate (15 GB per env; a measured 20-env batch with weights used
  about 6 GB per env). The sweep checks the 30 GB floor before every build and
  records what does not fit as `skipped_disk`, and a gated target without a
  token as `skipped_gated`. Never remove a built env to make room.

### 9.3 Installing everything: survey, plan, approve

Installing everything takes 100+ GB and hours, so ask once, clearly:

1. Run `scripts/setup_survey.py` first. It reports each env's state (ready /
   partial / missing), the disk needed for what will actually be built, whether a
   Hugging Face token is available (presence only) and the gated models. Show its
   output as printed.
2. Show the plan before asking: `OH_MY_MLIP_HOME`, the state table with gated
   models and exclusions, and the disk verdict. Never offer to install an env that
   is already `ready`.
3. If disk is short, include that in the same question.
4. Ask through selectable options if the agent's interface offers them: install
   everything planned / only what is missing or broken / choose exclusions (then
   a multi-select of the pending models). Accept free-text exclusions too. After
   approval, run to the end without more questions.
5. Gated models without a token: include the token steps in the plan — each
   `license_url`, the token page, and `hf auth login` to run in the user's own
   terminal. Re-check when the user says the token is set.
6. Restate the final target list in one line before starting.

### 9.4 Running the installs

Every install, of one model or of all of them, is the one command at the top of
this file: `scripts/setup_sweep.py`, launched in the background and polled with
`scripts/setup_sweep.py report --wait`. For it:

- **Already installed envs:** no check is needed first. The sweep does not
  rebuild a ready env, but it still verifies it. `install.sh` finishes a partial
  env whose imports work, and it never builds a duplicate.
- **What it does:** it groups the targets by env and handles one env at a time.
  A gated model without a token is recorded as `skipped_gated`. It checks the
  `DISK_FLOOR_GB` (30 GB) free-disk limit before each env; below it, the
  remaining targets are recorded as `skipped_disk`. It runs `install.sh <env>`
  once, then `setup_verify.py <target> --json [--structure <file>]` for each
  target. A failure never stops the rest. One JSONL line per step goes to
  `.sweep/setup_sweep_<NNNN>.jsonl`, and the full logs and `summary.json` go to
  `.sweep/setup_sweep_<NNNN>/`.
- **Polling:** a first build takes 30 to 120 minutes, longer than one agent
  tool call may run (Claude Code's Bash tool stops a call after 2 minutes by
  default, 10 at most). Poll with `python3 scripts/setup_sweep.py report --wait`
  as a foreground call with a 600 s tool timeout. It returns as soon as something
  changes, and after 540 s at most.
  - Do not end your turn to wait for a background notification. In a one-shot
    session (`claude -p`, `codex exec`) the session ends with the turn and
    nothing wakes it again. The `nohup` launch keeps the sweep itself alive
    either way.
  - A tool call that times out while you wait is not an install error: keep
    polling. Do not start a second sweep, and do not run `install.sh` beside
    it; `install.sh` refuses a second build of an env that is being built.
- **Variants:** name each variant the user asked for as a target. A family name
  verifies its default variant. Every variant of a family is verified only when
  the user asks for that, since each one downloads its own weights.

**Reading the result.** Each target's verdict comes from `setup_verify.py`. It
picks CPU when the driver is too old (ground rule 6), computes energy and
forces, and confirms GPU use. Its verdict fields are `pass`, `device`,
`degraded`, `reason`, `energy_ev`, `fmax_ev_a`, `forces_shape`,
`gpu_pid_confirmed`, `gpu_mem_bytes` and `local_record`. A pass is recorded in
the machine-local `models.local.json`, which `resolve()` exposes as
`local_verified`. The summary's statuses are:

- `verified`: a clean GPU pass;
- `degraded`: a CPU pass, with its reason;
- `failed`: the row's note and log say where it failed;
- `skipped_gated` and `skipped_disk`;
- `not_attempted`: the target never ran.

Report them as printed; do not run your own GPU check. Report each model with
its env path, `energy_ev`, `forces_shape`, `device`, `degraded` (with the
reason), `gpu_pid_confirmed` and the `d3` state. When `d3` is not `pass` (the
kernel build failed at install), the summary note says so: report the model as
"ready, D3 unavailable", never plain "ready". A D3 request in that env fails at
once with the build's reason (`<prefix>/.omm_d3`).

**After the sweep: recovery for `failed` rows only.** For each failed target:

1. Run `scripts/setup_guardrail.py gate --state <state-file> --stderr-file <log>`,
   where `<log>` is the row's log from `summary.json`. Read its JSON verdict
   (the exit code is always 0):
   - `guardrail_halt` and `wallclock_halt`: stop.
   - `stalled` and `stalled_cumulative`: stop and ask for documentation (§8).
   - `ok`: continue.
2. Classify the error with §8 and apply the strategy it names. That may be one
   command §8 gives for the class, for example `install.sh --rebuild <env>` for
   an env whose imports fail after an interrupted build, or
   `scripts/install_nvidia_wheels.py <env>`.
3. Run the one command again with only the failed targets.

A single gated request without a token stops per §5; in a batch it is recorded
as `skipped_gated`.

### 9.5 NequIP and Allegro

These also need the compiled model for the GPU (§6). `install.sh` runs the
prepare scripts; if verification fails with a missing or mismatched `.pt2`, run
the prepare script again on this machine.
