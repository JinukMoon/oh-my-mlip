# Agent guide: ground rules, layout, interface, checklist

Read this when you write Python against a model yourself (§2, §7), or when another page cites a ground rule.

Section numbers refer to the agent guide files: ground rules and §0–2, §7 in `docs/agent/basics.md`; §3–4 `docs/agent/workflows.md`; §5 `docs/agent/gated.md`; §6 `docs/agent/compile.md`; §8 `docs/agent/recovery.md`; §9 `docs/agent/install.md`; §9.6 `docs/agent/hpc.md`; §10 `docs/agent/recipes.md`. The entry point is `AGENTS.md`.

## Ground rules — read before installing anything

1. **One env at a time.** Build, compile and verify one env completely before
   starting the next. Never run two `install.sh`, `conda env create` or
   pip-into-env builds at the same time: they race on the shared package cache
   and the env prefix, and stack GPU compiles that interfere with each other.
   `install.sh` and `scripts/setup_sweep.py` are serial by design; do not work
   around that with `&`, `xargs -P` or several shells. You do not check
   processes or disk yourself: `install.sh` refuses a second build of an env,
   and the sweep and `install.sh` refuse to start a build below `DISK_FLOOR_GB`
   (30 GB) and record why.
2. **Done means energy and forces on the GPU.** A model is installed only when
   `scripts/setup_verify.py <model> --json` passes: it computes energy and forces
   and confirms the GPU was used. A zero exit code from `install.sh` is not
   enough.
3. **Recover, but boundedly, and only after the sweep.** When the install sweep
   has finished with `failed` rows, classify each error with §8 and retry with a
   *different* strategy. `scripts/setup_guardrail.py` stops the loop when the same
   error repeats or the attempt budget runs out; then report to the user instead
   of retrying.
4. **A label in the registry is not proof for this machine.** A `validation`
   value or note in `models.json` describes where the model was checked before.
   Whether it works *here* is decided only by `setup_verify.py` on this machine;
   say so when a model has not been verified here.
5. **Never load an empty or partial weight file.** A cached or downloaded weight
   must pass a size check (and a sha256 check when a fingerprint is recorded)
   before it is loaded. `EOFError('Ran out of input')` or "... does not exist" at
   load time usually means a broken download, not a broken model: remove it and
   fetch again. Frameworks whose own downloader accepts an empty file are
   pre-fetched by `scripts/{prestage,prepare}_<env>_weights.py`, which
   `install.sh` runs with the env's interpreter.
6. **Driver too old for an env's CUDA build: say so, do not pretend to fall back.**
   Before a build, `install.sh` compares the torch `+cuNNN` build with the CUDA
   version the NVIDIA driver supports. If the driver is older (for example CUDA
   12.x against a `+cu130` build), the env still installs, but a CPU run is only
   available where the variant's own inference line takes a device: the lines run
   verbatim and most pin `device='cuda'`. For those, `get_calculator` refuses the
   CPU request instead of building a CUDA calculator and calling it CPU, and
   `setup_verify.py` reports that failure. Tell the user a newer driver (or a host
   whose driver matches the build) is the fix; never report a GPU run as CPU, and
   never report a degraded run as GPU verification.

## 0. Read these first

1. **`models.json`** — the registry, and the only source of model facts. For
   each model: its env, `import` lines, per-version `inference` lines (the code
   that creates the calculator), `arch_pinned` and `gated` flags, `env_run`
   prefixes and notes. Look facts up here every time; never write them from
   memory.
2. **`envs/<env>.yml`** — each env's recipe (conda + PyPI), which `install.sh`
   builds; this is the only way an env is installed.

Source `$OH_MY_MLIP_HOME/env.sh` in every shell that runs a model or a build: it
sets up the model caches and the CUDA environment that the D3 correction needs.
An agent's tool calls usually each start a fresh shell, so put it in the same
command: `source "$OH_MY_MLIP_HOME/env.sh" && <command>`.

## 1. Layout

```
oh-my-mlip/                          # $OH_MY_MLIP_HOME (the clone root)
├── models.json                      # model registry
├── env.sh                           # caches + CUDA environment (source it)
├── install.sh                       # builds envs from envs/<env>.yml
├── oh_my_mlip/                      # Python interface (import by path, not pip)
├── envs/                            # env recipes; envs/locks/ = exact package sets
├── models/                          # hub-managed weights, compiled/<arch>/ models
├── run_examples/                    # single_point.py, relax.py, catbench_quickstart.py
├── recipes/                         # one workflow per request kind (§10)
└── scripts/                         # install, verify, benchmark, fine-tune, distill tools
```

Envs built by `install.sh` live at `$OH_MY_MLIP_HOME/envs/<env>/`. An env the user
already has can be registered instead with `scripts/adopt_env.py`. Either way,
`resolve(model)["python"]` gives the interpreter to use.

## 2. The interface — `oh_my_mlip`, not hand-built interpreter paths

| You want to… | Use | Notes |
|---|---|---|
| The interpreter, imports and calculator lines for a script | `resolve(model, version=None)` | Returns a dict; loads no model. |
| A calculator object **inside that model's env** | `get_calculator(model, version=None, device="cuda", apply_d3=False)` | Only when the current interpreter is that env's. |
| A quick result **from any Python** | `run(model, atoms, properties=("energy","forces"), device="cuda", apply_d3=False)` | Starts the right env's worker and returns a dict. |
| Many repeated calls | `Worker` / `WorkerPool` | One long-lived process per env; JSONL requests keyed by `id`. |

```python
import os, sys
sys.path.insert(0, os.environ["OH_MY_MLIP_HOME"])  # import by path
from oh_my_mlip import resolve, get_calculator, run, Worker
```

When writing a standalone script, take `python`, `imports`, `inference` and
`env_run` from `resolve()` and put them in the file.

## 7. Checklist before handing back code

- [ ] Model facts came from `models.json` via `resolve()`, not memory.
- [ ] Used `resolve` / `get_calculator` / `run` / `Worker` rather than a
      hand-built interpreter path.
- [ ] Calculator lines pasted unchanged; script run with `spec["python"]`.
- [ ] `env_run` applied; notes respected.
- [ ] For arch-pinned models (NequIP, Allegro, MACE-SOYO), the compiled model exists for the GPU the job runs on.
- [ ] For gated models, token presence checked and `license_url` given; no token
      or gated weight written into any file.
- [ ] `source "$OH_MY_MLIP_HOME/env.sh" &&` in the same command that runs the model.
