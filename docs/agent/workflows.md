# Agent guide: run, CatBench, fine-tune, distill, D3

Read the subsection for the workflow at hand only when its command in `AGENTS.md` is not enough.

Section numbers refer to the agent guide files: ground rules and §0–2, §7 in `docs/agent/basics.md`; §3–4 `docs/agent/workflows.md`; §5 `docs/agent/gated.md`; §6 `docs/agent/compile.md`; §8 `docs/agent/recovery.md`; §9 `docs/agent/install.md`; §9.6 `docs/agent/hpc.md`; §10 `docs/agent/recipes.md`. The entry point is `AGENTS.md`.

## 3. Four kinds of request — decide which one you are in first

### (A) One or a few models — single point, relaxation, MD, custom scripts

Examples: "single-point this structure with MACE", "relax this POSCAR with
SevenNet-Omni", "write an MD script with UMA". Do not use the CatBench runner
for this.

1. Call **`resolve(model)`**. Respect `env_run` and any note: they carry run
   conditions.
2. Either:
   - **one-shot result** — `run(model, atoms, ...)` returns
     `{"energy": ..., "forces": ...}`; or
   - **calculator in the user's own script** (the usual case) — paste
     `resolve()`'s `imports` and `inference` lines **unchanged**. These are the
     lines that were checked; an edited line is an unchecked model. The inference
     line creates `calc`; then `atoms.calc = calc`. Run the script with
     `spec["python"]`, never a guessed `python` or `conda activate`.
3. **GPU-architecture-specific models** (`arch_pinned: true`: NequIP, Allegro, MACE-SOYO)
   load a model compiled for one GPU architecture. `resolve()` detects the
   current GPU and fills the `models/compiled/<arch>/` path; `resolve(model,
   arch="sm86")` writes a job for a different GPU, whose compiled file must exist
   (§6).
4. **`env_run`** (for example an `LD_LIBRARY_PATH` setting) must prefix the
   interpreter call. `run()` and `Worker` apply it; in a hand-written command,
   put it in front of the `python` call.

```python
from ase.build import bulk
from oh_my_mlip import run
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
print(run("MACE", atoms, properties=("energy", "forces"))["energy"])
```

### (B) Benchmark many models with CatBench — `run_catbench`

Examples: "benchmark every installed model on this adsorption dataset",
"compare MACE, SevenNet and UMA on CO2 reduction on Cu". No single process can
host two models, so each model runs in its own env process, and all write into
one `result/` directory that CatBench aggregates.

`run_examples/catbench_quickstart.py` drives this:

1. The dataset is `raw_data/<tag>_adsorption.json` in the working directory.
   The quickstart can fetch published CatBench datasets itself; the user's own
   VASP calculations are converted with `scripts/catbench_vasp_stage.py`, which
   works on a copy. A lab tree without that layout (repeats, tests, other settings,
   energies only in OUTCAR) goes through `scripts/catbench_vasp_candidates.py`
   (every candidate with its settings; the user picks each `needs_pick` group) and then
   `scripts/catbench_vasp_build.py --candidates c.json --basis gas:H2 [--basis gas:H2O]
   --name <tag> --out raw_data/<tag>_adsorption.json`, run with the catbench env's python;
   it refuses unresolved groups and any adsorbate the gas basis cannot balance exactly.
   Data format: `docs/catbench_data_format.md`.
2. For each model it sets up CatBench with `calc_num = 3` calculator instances and
   `config = {"mlip_name", "benchmark"}`, writing to `result/`. With D3 on,
   `mlip_name` gets a `_D3` suffix so both runs stay separate.
3. **Write the job files, then run them — never `python -c`.**
   `scripts/catbench_jobgen.py` writes `jobs/catbench_<MLIP>.py` (the
   `resolve()` lines) and `jobs/run_catbench_<MLIP>.sh` (changes to the absolute
   work dir, exports `env_run`, runs the `.py`); the quickstart runs the `.sh`.
   `--emit-only` stops after writing. `--slurm [--partition P]` also writes
   `jobs/run_slurm_<MLIP>.sh` without submitting it; `--submit` dispatches
   through `catbench_jobgen.submit()` instead of running locally.
4. When `result/` is filled, `scripts/catbench_report.py --result <dir> --out
   <dir>` runs CatBench's `AdsorptionAnalysis`, including the threshold
   sensitivity analysis, and writes `mae_table.{md,csv}`, `mae_comparison.png`
   and a `run_report.sh` that rebuilds the report.

> CatBench's `Time_per_step` is total time over total steps, so a busy CPU makes
> models look slower; energies, MAE and anomaly counts are not affected. Compare
> speed only on the same machine under the same load. Models with heavy CPU-side
> neighbour lists (for example ORB conservative) are the most sensitive.

### (C) Fine-tune a model on the user's data — `ft_run.py`

Examples: "fine-tune MACE on my dataset", "adapt ORB to my data", "continue
training SevenNet from the foundation checkpoint with my extxyz". Ask **which
model** and **where the data is** if either is missing. Never write a training
command or config from memory.

0. **Read the framework's settings before asking about hyperparameters.**
   `scripts/ft_run.py <model> --show-settings` prints the settings that framework
   really has (from `finetune/settings/<Framework>.json`, taken from its pinned
   source): native name, the flag that sets it (if any), upstream default, the
   official fine-tuning value where upstream publishes one, and whether a value
   is required. Frameworks differ: DeePMD trains by steps, not epochs; MACE and
   SevenNet turn stress on through its weight; some have no EMA or early stopping.
   The run uses the defaults unless the user says otherwise. Show the user the
   handful that matter for their run (training length, batch size, learning rate,
   energy/force/stress weights, stress on or off) with the value each will take
   and where it comes from, and ask whether to keep them or change any. Use the
   values the user gives; do not tune or second-guess them. Values resolve as:
   user > official fine-tuning value > upstream default; a required setting with
   none of these (e.g. DPA4's learning rate) must be asked, and is refused if
   still missing.
   Common knobs are flags (`--epochs`, `--max-steps`, `--batch-size`, `--lr`,
   `--energy-weight`, `--force-weight`, `--stress-weight`, `--include-stress` /
   `--no-stress`, `--patience`, `--ema`, `--precision`); any other setting passes
   as `--set <native name>=<value>`. A flag sets only the settings listed against it
   (`--lr` is the start learning rate, not the final one); settings marked "related
   to <flag>" are not touched by that flag and take `--set`. A knob the framework
   does not have is refused with its list of available knobs; never map it to
   something else. `ft_run.json`
   records every emitted value with its origin (user, official-finetune, default).
1. **Convert the data.** `python3 scripts/ft_dataset.py --input <files> --to extxyz-canonical
   --out <dir>` reads anything `ase.io.read` reads (run it with plain `python3`: without
   numpy/ase it re-runs itself in the first installed hub env that has them) and writes one extxyz with a `SinglePointCalculator` **and** the same
   values as `REF_energy`/`REF_forces`, so a single file serves MACE (reads
   `REF_*`) and SevenNet, NequIP, Allegro, GRACE, MatterSim, PET and TACE (read
   the calculator). `--to deepmd` / `--to dpa4` writes the npy layout instead.
   `ft_run.py` calls it for you.
2. **`scripts/ft_run.py <model> --dataset <path> [--out DIR] [--epochs N]`**
   reads the version's `finetune` block in `models.json` and writes everything
   before running: the converted data, a patched config where the framework uses
   one, and `<out>/finetune_<version>.sh`, which reproduces the run from
   anywhere.
   - `--emit-only` stops after writing; `--slurm [--partition P]` also writes an
     SBATCH version without submitting it.
   - Exit codes are answers, not bugs. **2**: no documented training code for
     this framework (for example Eqnorm, MatRIS, AlphaNet).
     **3**: `runnable_as_installed: false`; the message lists each remaining
     blocker as the fix to apply. **4**: this hub has no command builder for the
     framework yet; nothing is written. **5**: an explicit `--seed` the framework
     cannot fully honour (NequIP/Allegro seed only the data split;
     `--allow-partial-seed` accepts that). **1**: usage error or unknown model.
     Pass the message to the user; do not retry with guessed flags.
   - Command builders exist for MACE, SevenNet, DeePMD, DPA4, GRACE, PET, NequIP,
     Allegro, MatterSim, TACE, CHGNet, UMA, fairchemv1 (eSEN), EquFlash, Nequix, ORB
     and EquiformerV3 (`BUILDERS` in `scripts/ft_run.py`). EquiformerV3's status is
     `source-derived (hub builder)`: upstream documents no user fine-tune, and its
     builder follows the installed trainer source; say so when you offer it.
   - `<out>/ft_run.json` records inputs, seed scope, the checkpoint to use and
     the command to rebuild the run; per-framework seed behaviour is in
     `recipes/finetune.md`.
3. **Verify: `scripts/ft_verify.py <ckpt> --model <M> [--version <V>] --json`**
   loads the new checkpoint through the framework's own ASE calculator in its
   own env, and passes when energy and forces are finite with the expected shape
   and, on `--device cuda`, the GPU was used. A checkpoint that only exists on
   disk is not a verified fine-tune.
4. **Weights with restrictive licences are flagged, not refused.** When a
   version has `finetune.licence` set (MACE-MH-1: `ASL`; EquFlash:
   `CC-BY-NC-SA-4.0`, the project's licence -- the record hosting the EquFlash
   weights says CC BY 4.0, see docs/model_licenses.md), `ft_run.py` prints the
   licence and its URL before starting. Tell the user: a fine-tuned model
   derived from those weights inherits their terms.

### (D) Distill a teacher into an NN-MTP student for LAMMPS — `distill_bootstrap.py`

Examples: "distill MACE into a LAMMPS student", "compress this model into a fast
CPU potential". Distillation uses the `onthefly-distill` engine, a separate
GPL-2.0 project (https://github.com/JinukMoon/onthefly-distill). If the user
has no checkout, ask where to clone it. It is invoked from that checkout
(`--repo` or `$ONTHEFLY_REPO`, required) and never copied into this repository. Ask for the
**teacher** (any installed model) and the **structure** (an ASE-readable file
with **at most 4 elements**) if missing.

1. **Once:** `scripts/build_lammps_nnmtp.sh --repo <engine>` builds LAMMPS with
   `pair_style nnmtp` under `$HOME/.cache/oh-my-mlip/lammps`. It takes `cmake`,
   `make`, `git` and the C++ compiler from a pinned conda env it creates itself
   (`lammps_buildtools`), so the machine needs only conda; report any failure it
   prints to the user. It is long and
   unattended; skip it if `$HOME/.cache/oh-my-mlip/lammps/build/lmp -h` already
   lists `nnmtp` and the engine has not been updated since. After an engine
   update, run it again (it recompiles only the pair style): a binary that
   cannot read the engine's model format is refused by `distill_bootstrap.py`.
2. **`scripts/distill_bootstrap.py --teacher <variant> --structure <file> --work
   <dir> --repo <engine> [--target-ps F]`** writes three files into a new or empty
   work dir and runs nothing:
   - `omm_teacher.py` — `make_calc()` built from `resolve(<teacher>)`'s import and
     inference lines, unchanged, with the teacher's start-up output silenced
     (the engine reads that process's stdout, and banner text would make it
     believe the teacher cannot relabel);
   - `config.yaml` — the engine's example config with the teacher hook, the
     teacher env's interpreter, the LAMMPS binary, the species from the structure
     and an absolute `work_dir`;
   - `run_distill.sh` — sets `PATH`, `PYTHONPATH` (engine and work dir) and
     `ONTHEFLY_CONFIG`, seeds the training pool with a short teacher MD, then runs
     the engine's own active-learning loop.
   For a run whose result must be judged, add `--acceptance` with every target
   stated explicitly (`recipes/distill.md`) and check it afterwards with
   `scripts/distill_verify.py --work <dir> --json`.
   Repeat `--structure` to seed the pool from several structures; the student
   MD runs the first. A pool of one composition fixes only that composition's
   total energy, so when the student must also hold for other compositions (a
   slab with another number of water molecules, say), add a structure of
   another composition: with `--acceptance --mode production`, held-out frames
   whose composition is outside the span of the pool compositions are refused.
   Atoms under `FixAtoms` are labelled with real forces but not trained on, and
   held-out frames you supply must mark them.
3. **Run it:** `cd <work> && bash run_distill.sh`, in the background with its
   output logged; it takes long (teacher MD, then rounds of training, student MD
   and relabelling). It stops by itself when the student survives the target MD
   length, when rounds stop making progress, or at the round limit; the outcome
   is in `<work>/run/.al_status`.
4. **At most 4 elements:** the student's LAMMPS pair style supports four species.
   `distill_bootstrap.py` rejects larger systems with a clear message before
   writing anything.

## 4. D3 dispersion correction

CatBench is installed in every env, so D3 is available everywhere:

```python
from catbench.dispersion import DispersionCorrection
calc_d3 = DispersionCorrection().apply(calc)   # calc = the MLIP calculator
```

Or pass `apply_d3=True` to `get_calculator()` / `run()`. The D3 CUDA kernel is
compiled for the user's GPU and cached; `install.sh` triggers that build once
when `nvcc` is available (§6). `source env.sh` first: it sets `PYTHONUTF8=1`
(avoids a decode error during that build) and finds `CUDA_HOME`.
