# Agent guide: recovering from install errors

Read this only after the install sweep has finished with `failed` rows.

Section numbers refer to the agent guide files: ground rules and §0–2, §7 in `docs/agent/basics.md`; §3–4 `docs/agent/workflows.md`; §5 `docs/agent/gated.md`; §6 `docs/agent/compile.md`; §8 `docs/agent/recovery.md`; §9 `docs/agent/install.md`; §9.6 `docs/agent/hpc.md`; §10 `docs/agent/recipes.md`. The entry point is `AGENTS.md`.

## 8. Recovering from install errors

The agent classifies each failure here and picks the strategy.
`scripts/setup_guardrail.py` only decides when to stop (see below).

**Where a recovery may look.** Wheels, archives and weights come from the
network, the clone (`$OH_MY_MLIP_HOME`), the env being built, and the caches the
tools use on their own (pip and conda read theirs; framework weight caches are
resolved by `oh_my_mlip/fetch.py`). Never search the user's other folders for a
file a download could not fetch: not Downloads, not other conda envs, not
personal caches or home directories, and never copy from them. A network
failure is handled by the rows below and the stop rules at the end of this
section; when those do not get the file, stop and report which file and which
host were blocked.

**A recovery never edits an env by hand.** Do not add, remove, upgrade or
downgrade a package inside a hub env with `pip` or `conda`, for example
another `openequivariance` version installed into a half-built SevenNet env.
The env would then differ from its recipe, and a rebuild or another machine
would not reproduce it. A fix is a change to `envs/<env>.yml` (or its
`.build.sh`) followed by `install.sh --rebuild <env>`. If you cannot make that
change, stop and report the failing step.

### RETRYABLE — try a different strategy, then continue

| Error | Recovery |
|---|---|
| **Wrong GPU architecture** (a `.pt2` compiled for another GPU) | Compile for this GPU with the prepare script (§6). Rename the mismatched file rather than deleting it first. |
| **Network error or partial download** (connection reset, incomplete archive or `.nequip.zip`) | Delete the partial file and fetch again, so the retry does not resume a corrupt download. |
| **Leftover files from a failed download** (a `tmp.tar.gz` or an empty or partial directory under `$OH_MY_MLIP_HOME/models/<framework>/` makes the weights look present, or makes every run download again; a complete copy may already be in the framework's own cache such as `~/.cache/<framework>/`) | Remove only the leftovers under `models/<framework>/` (never the framework's own cache), then let `fetch.ensure_weights` run again. Do not write your own path-searching resolver: weight locations belong to `oh_my_mlip/fetch.py`. |
| **`pypi.nvidia.com` unreachable** (torch `+cuNNN` envs pull `nvidia-*` wheels through that host; when it times out, every torch env fails in the pip step, although the same wheels are on pypi.org) | Run `python3 scripts/install_nvidia_wheels.py <env>` (add `--dry-run` to see the pins first): it installs the exact `nvidia-*` pins torch declares on pypi.org into the partial env, and refuses when PyPI's pins belong to a different CUDA build than the recipe's. Then run `install.sh <env>` again, as it prints. A `ConnectTimeout` to pypi.nvidia.com in `pip install --dry-run` identifies this case. |

### HALT AND REPORT — do not retry; give the user an actionable message

| Error | What to do |
|---|---|
| **`install.sh` stops: no recipe for this GPU** (`STOP '<env>' (GPU sm120)`, or an arch newer than any in `envs/_arch_recipes.json`) | No wheel known to run on this GPU exists in the registry; installing the base recipe would end in `CUDA error: no kernel image is available`. Report the printed reason; do not work around it (§6). |
| **`CUDA error: no kernel image is available for execution on the device`** | The env's CUDA wheels were built for older GPUs. Check `install.sh --status <env>`: an env built from another arch's recipe is rebuilt with `install.sh --rebuild <env>`. |
| **`nvcc` missing** | D3 is unavailable; the models still run (§6). Tell the user; installing a CUDA toolkit is their decision. |
| **Gated weights without token or accepted license** | Give the `license_url` and point to `docs/hf_token.md` (§5). Do not retry the download. |
| **conda / mamba missing** | An agent's shell often lacks the PATH lines `conda init` writes, so `which conda` failing is not proof. `install.sh` looks in `$CONDA_EXE` and the usual install directories and uses a conda it finds there; only when it reports none, point the user to Miniconda (`https://docs.conda.io/projects/miniconda`). Install it only with the user's explicit consent. |
| **Install recipe or weight source missing or wrong in `models.json`**, and the official documentation does not resolve it | Make **one bounded attempt** (read the official page, try one or two real fetches or builds). If that fails, stop: ask the user for the model's official install or download instructions, and report what was tried. The guardrail stops below lead here too. |

### When to stop (enforced by `scripts/setup_guardrail.py`)

Whatever the error, the first of these ends the loop:

1. free disk below the floor (`DISK_FLOOR_GB`, **30 GB**) → `guardrail_halt`;
2. the same normalized error **twice** → `stalled`;
3. **5** attempts in total, even with different errors → `stalled_cumulative`;
4. a wall-clock limit, when one is set → `wallclock_halt`.

Partial downloads under the hub are cleaned between attempts
(`setup_guardrail.py clean-cache --yes`; it never deletes from shared caches
such as `~/.cache/huggingface` or `~/.cache/torch_extensions`). On any of these
verdicts, stop and report the verdict.
