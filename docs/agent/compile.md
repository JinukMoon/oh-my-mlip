# Agent guide: GPU-specific compilation

Read this only for NequIP, Allegro, MACE-SOYO or the D3 kernel when a compiled artifact is missing or mismatched.

Section numbers refer to the agent guide files: ground rules and §0–2, §7 in `docs/agent/basics.md`; §3–4 `docs/agent/workflows.md`; §5 `docs/agent/gated.md`; §6 `docs/agent/compile.md`; §8 `docs/agent/recovery.md`; §9 `docs/agent/install.md`; §9.6 `docs/agent/hpc.md`; §10 `docs/agent/recipes.md`. The entry point is `AGENTS.md`.

## 6. GPU-specific compilation (D3 kernel, arch-pinned models)

Some artifacts only work on the GPU architecture they were built for, so they are
built on the user's machine:

- **NequIP and Allegro** (`arch_pinned: true`): during install,
  `scripts/prepare_nequip_weights.py` and `scripts/prepare_allegro_weights.py`
  download each checkpoint, check its MD5 and compile it with `nequip-compile`
  for the current GPU into `models/compiled/<arch>/` (`sm86`, `sm89`, …).
  NequIP uses `--modifiers enable_OpenEquivariance`; Allegro uses
  `--modifiers enable_CuEquivarianceContracter`. For another GPU architecture,
  run the prepare script on a machine with that GPU.
- **MACE-SOYO** (`arch_pinned: true`): during install,
  `scripts/prepare_mace_soyo_weights.py` downloads the release checkpoint, checks
  its size and sha256 and exports an AOTInductor `.pt2` with upstream's
  `mace_soyo.export.AOTI_export` for the current GPU into `models/compiled/<arch>/`.
  Without a GPU it downloads only and exits 4 (deferred), like the NequIP script.
- **D3 kernel**: `install.sh` and `scripts/adopt_env.py` build catbench's
  `pair_d3.so` once per env with `scripts/build_d3.py`, using the env's own
  `nvcc`, `ninja` and conda compiler, so the bare interpreter never compiles it.
  A failed build never fails the env (energies and forces do not need D3): it
  prints a WARNING with the log and the rerun command, leaves `state=failed` in
  `<prefix>/.omm_d3`, and an install.sh re-run tries it again. While that marker
  says `failed`, constructing catbench's `DispersionCorrection` in that env raises
  at once with the reason (a start-up hook install.sh puts in the env) instead of
  compiling again; report such a model as "ready, D3 unavailable". On a read-only
  hub the kernel goes to torch's extensions cache. `setup_verify.py` reports one
  D3 calculation as its own `d3` item, apart from the energy/forces `pass`.
- **Whole envs on a newer GPU (sm120, Blackwell)**: a torch wheel built for CUDA
  below 12.8 has no sm120 kernels. `install.sh` reads the host GPU
  (`detect_host_arch()`) and builds the recipe `envs/_arch_recipes.json` names
  for it: the base `envs/<env>.yml`, or a sibling such as `envs/mace.cu128.yml`,
  always into `envs/<env>/` (the recipe used is in `envs/<env>/.omm_recipe`).
  When none is known to work (a GPU newer than any listed, or an env whose arch
  entry is null) it
  stops before downloading and says why: report that, do not install the base
  recipe by hand. An env built from another arch's recipe is not reused;
  `install.sh --rebuild <env>` rebuilds it. A `validated_sm89` label says nothing
  about sm120: that state is `arch_validation.sm120` (status table column sm120).

**Without `nvcc`**, only D3 is unavailable; the models themselves still run.
`install.sh` says so. Details: `docs/arch_first_run_compile.md`,
`docs/compile.md`.
