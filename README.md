# oh-my-mlip

<p align="center">
  <img src="assets/logo.png" alt="oh-my-mlip — machine learning interatomic potentials" width="560">
</p>

[![CI (GPU-free)](https://github.com/JinukMoon/oh-my-mlip/actions/workflows/ci.yml/badge.svg)](https://github.com/JinukMoon/oh-my-mlip/actions/workflows/ci.yml)
[![Docs](https://github.com/JinukMoon/oh-my-mlip/actions/workflows/docs.yml/badge.svg)](https://oh-my-mlip.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Every major MLIP in one place, run by your LLM.** oh-my-mlip gathers 23
machine-learning interatomic-potential frameworks (39 model variants) behind
one registry: each installs into its own conda env from a pinned recipe, and
every one is installed, used, benchmarked, fine-tuned and distilled the same
way. Ask Claude Code or Codex, and it does the whole job for you. It drives the
real upstream frameworks and never reimplements a model.

**Documentation: https://oh-my-mlip.org/**
· [Troubleshooting and help](https://oh-my-mlip.org/help/) · [Issues](https://github.com/JinukMoon/oh-my-mlip/issues)

## Quick start

**Claude Code** — add the plugin, then ask "install MACE and check it runs on my GPU":

```
/plugin marketplace add JinukMoon/oh-my-mlip
```

```
/plugin install oh-my-mlip@oh-my-mlip
```

**Codex or another coding agent** — tell it:

```text
Clone https://github.com/JinukMoon/oh-my-mlip, read its AGENTS.md and the
documentation at https://oh-my-mlip.org/, and use it for the
MLIP work I ask for.
```

**From the terminal**, without an agent:

```bash
git clone https://github.com/JinukMoon/oh-my-mlip.git && cd oh-my-mlip
source env.sh
./install.sh MACE                                  # MACE in its own conda env
python scripts/setup_verify.py MACE-MPA-0 --json   # energy + forces on your GPU
```

Gated models (UMA, eSEN) need a Hugging Face login first — see [Gated models](https://oh-my-mlip.org/gated_models/).

## What it does

| | |
|---|---|
| [**Install**](https://oh-my-mlip.org/howto/install/) | every framework in its own env from a pinned recipe, with exact replay from lock files |
| [**Use a model**](https://oh-my-mlip.org/howto/use-a-model/) | the exact interpreter and calculator lines for your own scripts, or one call across models |
| [**Benchmark**](https://oh-my-mlip.org/howto/catbench/) | CatBench adsorption benchmarks across models, including your own VASP calculations |
| [**Fine-tuning**](https://oh-my-mlip.org/howto/finetune/) | one command drives each framework's own trainer, config and dataset format |
| [**Distillation**](https://oh-my-mlip.org/howto/distill/) | any hub model into an NN-MTP student that runs in LAMMPS |

## Supported MLIPs

<!-- STATUS_TABLE_START -->
| Framework | Models | sm120 |
|---|---|---|
| SevenNet | SevenNet-MF-OMPA, SevenNet-Omni, SevenNet-Omni-OC20 | partly validated |
| MACE | MACE-MPA-0, MACE-MH-1-OMAT, MACE-MH-1-OC20 | validated |
| NequIP | NequIP-OAM-XL, NequIP-OAM-L | validated |
| Allegro | Allegro-OAM-L | validated |
| Nequix | Nequix-MP-1 | validated |
| DeePMD | DPA-3.1-3M-FT | candidate |
| ORB | ORB-v3 | validated |
| GRACE | GRACE-2L-OAM, GRACE-2L-OAM-L, GRACE-3L-OAM-L | partly validated |
| MatterSim | MatterSim-v1-5M | validated |
| CHGNet | CHGNet-v0.3.0 | validated |
| AlphaNet | AlphaNet-v1-OMA | validated |
| Eqnorm | Eqnorm-MPtrj | validated |
| fairchemv1 | eSEN-30M-OAM | validated |
| EquiformerV3 | EqV3-OMatMPtrjSalex | candidate |
| UMA | UMA-m-1p1-OC20, UMA-m-1p1-OMAT, UMA-s-1p1-OC20, UMA-s-1p1-OMAT, UMA-s-1p2-OC20, UMA-s-1p2-OC22, UMA-s-1p2-OC25, UMA-s-1p2-OMAT | candidate |
| PET | PET-OAM-XL | candidate |
| EquFlash | EquFlashV2, EquFlash-v1 | validated |
| MatRIS | MatRIS-10M-OAM | candidate |
| DPA4 | DPA-4.0.1-pro-MPtrj | candidate |
| TACE | TACE-OAM-L, TECE-OAM-RRA-1.0 | not checked |
| Prophet | Prophet-OAME-MBD | unsupported |
| MACE-SOYO | MACE-SOYO-OAM | unsupported |
| DPA41 | DPA-4.1-Air-OAM | unsupported |
<!-- STATUS_TABLE_END -->

The **sm120** column is the newest GPU generation (Blackwell): its state is measured
there separately, because a recipe checked on older GPUs says nothing about it.
`install.sh` picks the recipe for the GPU it runs on, and stops before installing
when no recipe is known to work there.

Weights, gating, licenses and upstream repositories: [Supported models](https://oh-my-mlip.org/model_status/).

## Contributing

New models and new tools are welcome. [`CONTRIBUTING.md`](CONTRIBUTING.md) covers how
to add a model to the registry, how to add a tool or workflow on top of the hub, and
the GPU proof a pull request needs.

## License

MIT ([`LICENSE`](LICENSE)). Frameworks and weights keep their upstream licenses; the
distillation engine [`onthefly-distill`](https://github.com/JinukMoon/onthefly-distill)
is a separate GPL-2.0 project.
