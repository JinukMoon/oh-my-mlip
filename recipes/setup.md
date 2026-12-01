# Recipe: install and verify model environments

Mechanics live in `AGENTS.md §9` (bootstrapping, roster listing, target
resolution, the survey → approve → sweep loop), `§5` (gated weights), `§6`
(first-run compilation) and `§8` (error-class policy). This recipe adds the
job protocol from `recipes/README.md` and the executable chain that owns every
package decision; it repeats none of the mechanics.

## Executable chain

The user's words choose the targets and the kind of proof. Every package,
version, order and host branch below is fixed by a file, and the agent
runs those files unchanged:

| Step | Owner file | What it fixes |
|---|---|---|
| target → env | `install.sh` resolves a model or env name through the `env` field of `models.json` | which env recipe builds |
| env creation | `envs/<env>.yml` — one conda solve with pinned python, pinned `torch==X.Y.Z+cuNNN` from the matching wheel index, framework pinned to a release or git SHA; or `envs/<env>.build.sh` — an ordered multi-pass sidecar with one pinned pass per numbered step and a named exit code per failure | the exact package combination and its order |
| pin expectation | `envs/_expected.json` (python + CUDA-runtime tag per env), checked GPU-free by `python3 scripts/lint_recipes.py` | recipe drift before any solve |
| benchmark package | `CATBENCH_PIN` in `install.sh`, a post-create step in every env; `OMM_CATBENCH_VERSION=<ver>` overrides it for one build | catbench version |
| weights | `scripts/prestage_<env>_weights.py` (stdlib fetch) and `scripts/prepare_<env>_weights.py --target-root models/<env>` (env-interpreter transform), each only where the file exists | checkpoint staging |
| first-run kernels | the D3 kernel `pair_d3.so`, built by `scripts/build_d3.py` from `install.sh` / `adopt_env.py` with the env's own `nvcc`, `ninja` and compiler (a failed build warns and leaves `state=failed` in `<prefix>/.omm_d3`, which `setup_verify` reports; the env stays usable without D3); arch-pinned artifacts per `docs/arch_first_run_compile.md` | compiled extensions |
| ready marker | `envs/<env>/.omm_ready`, written by `install.sh` after the env solve and the catbench post-step succeeded; the weight pre-stage may fail non-fatally before it (`install.sh` prints a "skipped/failed" line and continues); a failed weight prepare withholds it (a failed D3 kernel build does not) | adopt-or-heal resume point — proof that the build finished, not that inference works; `scripts/setup_verify.py` is that proof |
| shell facts | `env.sh` (cache routes, `CUDA_HOME`, `PYTHONUTF8`) | the environment every step sees |
| verdict | `scripts/setup_verify.py` running `run_examples/single_point.py --json` in the env, plus one D3 calculation reported on its own (`d3`: pass / fail / not_applicable / skipped) | pass / degraded / fail per variant |
| batch record | `scripts/setup_sweep.py` → `.sweep/setup_sweep_<NNNN>.jsonl` | one row per phase per target |

Host and arch branches already inside those files — the agent names the
branch, never adds one: a host driver below the recipe's CUDA runtime →
`install.sh` prints a driver-skew warning and the env installs, but runs
on CPU only for variants whose inference line takes a device; the rest
are refused (`AGENTS.md` ground rule 6) and the fix is a newer driver;
`nvcc` absent → D3 is left off and the MLIP still runs; an arch-pinned
model → `--arch` on `run_examples/single_point.py`; a gated checkpoint →
the token rules of `AGENTS.md §5`.

Anything the chain does not do — another package, a different version, a
dependency workaround, an edit inside an env prefix — is not done during
a job. It ends as `failed(<class>)` with the log, and the remedy is a
reviewed change to the owner file followed by a rebuild through
`install.sh`.

## 1. Ask

Required inputs (skip any the user already gave):

- **Targets** — one model, several, `all`, or `all except ...`. A bare "set
  up an MLIP" gets the roster (`oh_my_mlip.list_models()`) and a confirmed
  choice.
- **Adopting** — an existing healthy env may be adopted (`install.sh`
  adopt-or-heal inside the sweep, or `scripts/adopt_env.py <model> <prefix>`
  for an env the user built elsewhere).
- **Gated targets** — whether the upstream licence is accepted and a read
  token is reachable (the token value itself is never requested or echoed).

Do not open with a disk question; the survey answers it.

## 2. Plan

1. `python3 scripts/setup_survey.py --table <targets...>` — per-env state,
   disk budget for the envs that will actually build, token presence.
2. `bash install.sh --dry-run <targets...>` — prints, per target, whether
   the single-solve recipe or the multi-pass sidecar builds it, the catbench
   pin, the weight steps that will follow, and any driver-skew warning.
   That output is pasted into `PLAN.md` unedited: it is the install plan.
3. `python3 scripts/lint_recipes.py` — the recipes' structural check; a
   failure here stops the plan before any solve.
4. Write `PLAN.md`: targets in order; for each, the survey state and the
   resulting action (verify only / install / adopt-or-heal); the variants
   that will be witnessed (the ones the user named, or the family default;
   every version of the env only when the user asks, since each downloads
   its own weights), named individually; expected outputs (`envs/<env>/bin/python`, `.omm_ready`,
   verdict JSON per variant, a `models.local.json` row per PASS, the sweep
   ledger path); the disk floor; exclusions; the hub commit
   (`git rev-parse HEAD`) and, when the tree is dirty, `git status
   --porcelain` verbatim.
5. One env at a time. Two builds never overlap (the header constraint of
   `AGENTS.md`); a batch is serialized by `scripts/setup_sweep.py`.

## 3. Approve

- Named targets, one or several, are approved by being named
  (`AGENTS.md §9.2`), unless the survey shows the disk will not fit or a
  gated target has no token; then the user is asked first.
- `all` and `all except <names>` go through the `§9.3` gate with the
  survey table rendered first.

## 4. Execute

- One target or many, the same single command (the top of `AGENTS.md`):
  `python3 scripts/setup_sweep.py --targets M1,M2,... [--targets-file <roster>] [--structure <file>]`
  launched in the background, then
  `python3 scripts/setup_sweep.py report --wait` (blocking, at most 540 s
  per call) until its last line reads `"finished": true`. The sweep's `summary.json` (beside its ledger) is the
  per-target record: status, note, log path.
- Only after it has finished, for each `failed` row:
  `python3 scripts/setup_guardrail.py gate --state <state.json> --stderr-file <row log>` (its disk floor defaults to `DISK_FLOOR_GB`)
  → the `§8` recovery for the class it names (free disk, supply a token,
  `install.sh --rebuild <env>` for a broken env) → the same
  sweep command again for just the failed targets.
- Verdicts: the sweep runs `scripts/setup_verify.py <Version> --json` for
  every target and keeps each verdict in its ledger and its log under the
  sweep's directory. Name every planned version as a target; for a
  read-only witness of an env that is already installed,
  `python3 scripts/setup_verify.py <Family> --all-variants --no-local-record --json`
  leaves `models.local.json` untouched.
- A failure outside the guardrail's classes — a solver conflict, a wheel
  missing for this platform, an import error after the build — is
  recorded `failed(<class>)` with the log excerpt. The remedy is a change
  to `envs/<env>.yml`, `envs/<env>.build.sh` or `install.sh`, reviewed on
  its own, then a rebuild. No package is added, removed or upgraded inside
  the env by hand, and no sentinel is written by hand.

## 5. Verify

Evidence per variant is the `setup_verify.py --json` verdict, whose fields
`AGENTS.md §9.4` step 4 lists; the three that decide the state are `pass`,
`degraded` and `reason`. Map the verdict onto the result states of
`recipes/README.md`:

| Evidence | State |
|---|---|
| `pass:true`, `degraded:false` | `passed` (GPU energy + forces) |
| `pass:true`, `degraded:true` (CPU fallback, driver below the CUDA runtime) | `resource-blocked` (driver); report `reason` — not a GPU pass |
| sweep ledger `skipped_gated` | `access-blocked` — a presence-only token check, never a remote denial |
| sweep ledger `skipped_disk` | `resource-blocked` (disk) |
| `pass:false`, or install stopped by the guardrail | `failed` (`reason` / stop verdict as the class) |
| no ledger row | not attempted — say so |

The record for a job carries: the hub commit; the recipe file that built
each env (`envs/<env>.yml` or the sidecar) with its sha256; the
`CATBENCH_PIN` value in force; the `install.sh --dry-run` output; the
sweep ledger, its `summary.json` and the logs beside it; the verdict JSON
per variant with its `local_record` field (`recorded` or
`skipped(--no-local-record)`).

A verdict from an adopted or built env proves the model runs here; it does
not prove the recipe builds from scratch on another host (a maintainer
validation, `maintainers/fresh_root.md`). Historical verdicts from another
host or campaign are claims, not evidence (`AGENTS.md` header constraint 7).

## 6. Out of scope

- Building on a remote machine, deleting any env this job did not create,
  purging caches, installing conda or a CUDA toolkit — each needs its own
  renewed approval (`§8` conda row).
- Retrying past the guardrail stop set is not a choice the agent makes; the
  docs-request path of `§8` follows instead.
- Changing a recipe pin, adding a package, or bumping `CATBENCH_PIN` —
  a separate reviewed change, never part of a setup job.

## Planned helpers (not implemented)

None remaining for this recipe. The fresh-root validation cycle and its
helpers are maintainer tools, described in `maintainers/fresh_root.md`, not
part of a setup job. Not implemented anywhere, and not to be described as
existing: any decimal-GB disk flag.

Landed without a unit test: none for this recipe (every helper named
above has a dedicated test under `tests/`; a test's existence is not an
independent review of it).

Missing executable parts (described by function; no owner file yet):

- capturing the installed package inventory of an adopted env into the job
  record — a sweep records only the recipe file's sha256 and the pins;
- recording in the job record whether a build replayed the lock
  (`OMM_USE_LOCK=1`, `envs/locks/<env>.{conda,pip}.txt`) or resolved the
  recipe;
- changing the catbench version an existing env holds — today only a
  rebuild with `OMM_CATBENCH_VERSION` set changes it (the mismatch itself
  is reported by `scripts/catbench_version.py`, see `recipes/catbench.md`).
