#!/usr/bin/env python3
"""adopt_env.py -- adopt an EXISTING interpreter env for a registry env.

Bring-your-own-env: if you already have a working conda env for a framework
(say MACE in ~/miniconda3/envs/MACE), there is no reason to rebuild it under
the hub prefix. This script VERIFIES the env (runs the registry's import
lines inside its interpreter) and only then records it in
``env_map.local.json`` at the hub root — from that point the resolver
(oh_my_mlip.registry.resolve) dispatches to the adopted interpreter, and the
plugin / run() / Worker / setup_verify all use it from any folder.

Verification is the gate: an env that cannot import the framework is refused,
so an adopted entry is always a proven one (same trust rule as install.sh's
sentinel-plus-import-verify).

Usage:
  python3 scripts/adopt_env.py MACE /home/user/miniconda3/envs/MACE
  python3 scripts/adopt_env.py --list
  python3 scripts/adopt_env.py --remove mace

After the imports pass it runs the same post-install steps as install.sh: weight
preparation, then the D3 kernel build (scripts/build_d3.py); a failed D3 build
keeps the adoption and prints a WARNING with the log path and the rerun command
(recorded in the env's .omm_d3 marker, which setup_verify reports).

An env without its own CUDA compiler toolchain (no `bin/nvcc`, no conda C++
compiler), for a family whose hub recipe pins one, is still adopted, with a WARNING: the D3 kernel and any extension
that compiles at first use are then built with the host's CUDA and gcc, so the
env works only next to a matching system toolkit. The warning names the
toolchain the hub's recipe pins for that env.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _setup_common import load_local_env_map as load_map  # noqa: E402
from _setup_common import refuse_plugin_copy, resolve_home  # noqa: E402

MAP_NAME = "env_map.local.json"


def save_map(home: Path, data: dict) -> None:
    (home / MAP_NAME).write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def find_family(model: str, registry: dict) -> tuple[str, dict] | None:
    want = model.lower()
    for family, spec in registry.items():
        if family.startswith("_"):
            continue
        if family.lower() == want or spec.get("env", "").lower() == want:
            return family, spec
        for version in (spec.get("versions") or {}):
            if version.lower() == want:
                return family, spec
    return None


def known_names(registry: dict) -> str:
    return ", ".join(sorted(f for f in registry if not f.startswith("_")))


def prepare_weights(home: Path, env_name: str, python: Path) -> None:
    """Run the weight preparation install.sh runs after it builds an env.

    Adoption skipped this entirely, so a model whose inference names a PATH
    (GRACE's SavedModel, DeePMD's frozen .pth) resolved to a file nobody had
    created: pasting the resolve() lines then failed with a missing file, while
    the same model worked from an install.sh-built env. Mirrors install.sh:
    prestage_* is pure stdlib and runs on any python, prepare_* needs the env's
    own CLI. Failure leaves the adoption standing -- the weights can be fetched
    later -- but it is reported, never swallowed."""
    child_env = dict(os.environ, OH_MY_MLIP_HOME=str(home))
    for argv in weight_steps(home, env_name, python):
        script = Path(argv[1])
        print(f"preparing weights: {script.name} ...")
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=3600, env=child_env)
        if proc.returncode != 0:
            tail = (proc.stderr.strip().splitlines() or ["<no stderr>"])[-1]
            print(f"  {script.name} FAILED: {tail}\n"
                  f"  the adoption stands, but this model's weights are not ready yet; "
                  f"rerun this step with:\n    {shlex.join(argv)}",
                  file=sys.stderr)


def weight_steps(home: Path, env_name: str, python: Path) -> list[list[str]]:
    """The weight-preparation commands install.sh runs after building `env_name`,
    in the same form: prestage_* on any python with no arguments, prepare_* on
    the env's interpreter with --target-root models/<env>."""
    steps = []
    prestage = home / "scripts" / f"prestage_{env_name}_weights.py"
    if prestage.exists():
        steps.append([sys.executable, str(prestage)])
    prepare = home / "scripts" / f"prepare_{env_name}_weights.py"
    if prepare.exists():
        steps.append([str(python), str(prepare), "--target-root", str(home / "models" / env_name)])
    return steps


def toolchain_gaps(prefix: Path) -> list[str]:
    """What of a CUDA compiler toolchain the env lacks: its own nvcc, a conda C++ compiler."""
    gaps = []
    if not (prefix / "bin" / "nvcc").exists():
        gaps.append("nvcc")
    if not any((prefix / "bin").glob("*-conda-linux-gnu-g++")):
        gaps.append("conda g++")
    return gaps


def recipe_toolchain(home: Path, env_name: str) -> list[str]:
    """The cuda-nvcc / gxx pins of envs/<env>.yml, as conda specs ([] if none)."""
    recipe = home / "envs" / f"{env_name}.yml"
    if not recipe.is_file():
        return []
    specs = []
    for line in recipe.read_text(encoding="utf-8").splitlines():
        item = line.strip()
        if item.startswith("- ") and item[2:].split("=")[0].strip() in ("cuda-nvcc", "gxx"):
            specs.append(item[2:].split("#")[0].strip())
    return specs


def warn_toolchain(home: Path, env_name: str, prefix: Path) -> list[str]:
    specs = recipe_toolchain(home, env_name)
    if not specs:  # the hub's own env has no toolchain either (e.g. GRACE): nothing is missing
        return []
    gaps = toolchain_gaps(prefix)
    if gaps:
        fix = f"    conda install -p {prefix} -c conda-forge -c nvidia {' '.join(repr(s) for s in specs)}\n"
        print(f"WARNING: {env_name} at {prefix} has no CUDA compiler toolchain of its own "
              f"(missing: {', '.join(gaps)}).\n"
              f"  The D3 kernel and any extension that compiles at first use will be built with this host's\n"
              f"  CUDA and gcc, so the env works only next to a matching system toolkit.\n"
              + f"  The hub recipe for {env_name} pins {', '.join(specs)}; to add them:\n{fix}"
              + f"  Or let the hub build its own env instead (install.sh / setup_sweep.py).",
              file=sys.stderr)
    return gaps


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", nargs="?", help="family, version, or env name from models.json")
    ap.add_argument("prefix", nargs="?", help="existing env prefix (contains bin/python)")
    ap.add_argument("--list", action="store_true", help="show current adoptions")
    ap.add_argument("--remove", metavar="ENV", help="remove an adoption entry")
    args = ap.parse_args()

    home = resolve_home()
    refuse_plugin_copy(home)
    if args.list:
        data = load_map(home)
        if not data:
            print("no adopted envs (env_map.local.json absent or empty)")
        for env, prefix in sorted(data.items()):
            print(f"{env:<16} -> {prefix}")
        return 0
    if args.remove:
        data = load_map(home)
        key = args.remove
        if key not in data:
            # adoption is added by family, version or env name but stored by env
            # name; accept the same names on removal
            registry = json.loads((home / "models.json").read_text(encoding="utf-8"))
            found = find_family(key, registry)
            key = found[1]["env"] if found else key
        if key not in data:
            print(f"not adopted: {args.remove} (adopted: {', '.join(sorted(data)) or 'none'})",
                  file=sys.stderr)
            return 1
        del data[key]
        save_map(home, data)
        print(f"removed adoption: {key}")
        return 0
    if not args.model or not args.prefix:
        ap.error("need MODEL and PREFIX (or --list / --remove)")

    registry = json.loads((home / "models.json").read_text(encoding="utf-8"))
    found = find_family(args.model, registry)
    if found is None:
        print(f"unknown model/env: {args.model}; families: {known_names(registry)} "
              "(or any version or env name in models.json)", file=sys.stderr)
        return 1
    family, spec = found
    env_name = spec["env"]

    prefix = Path(args.prefix).expanduser().resolve()
    python = prefix / "bin" / "python"
    if not python.exists():
        print(f"no interpreter at {python}", file=sys.stderr)
        return 1

    imports = "; ".join(spec.get("import") or [])
    proc = subprocess.run(
        [str(python), "-c", imports],
        capture_output=True, text=True, timeout=600,
        env={"PATH": f"{prefix / 'bin'}:/usr/bin:/bin", "HOME": str(Path.home())},
    )
    if proc.returncode != 0:
        tail = (proc.stderr.strip().splitlines() or ["<no stderr>"])[-1]
        print(f"REFUSED: registry imports for {family} fail in {prefix}:\n  {tail}",
              file=sys.stderr)
        return 1

    data = load_map(home)
    data[env_name] = str(prefix)
    save_map(home, data)
    print(f"adopted: {env_name} -> {prefix}  (imports verified)")
    warn_toolchain(home, env_name, prefix)
    prepare_weights(home, env_name, python)
    prebuild_d3(home, env_name, prefix)
    return 0


def prebuild_d3(home: Path, env_name: str, prefix: Path) -> str:
    """Build the D3 kernel the way install.sh does (scripts/build_d3.py).

    An adopted env is then used through its bare interpreter, which has no env
    bin on PATH, so a first D3 call there could not compile (no ninja, wrong or
    no nvcc). The env is already in use, so a failed build does not undo the
    adoption: it prints a WARNING with the log and the rerun command, and the
    marker build_d3 leaves (<prefix>/.omm_d3) makes setup_verify report it."""
    import build_d3
    log = home / "logs" / f"d3_{env_name}.log"
    state, detail = build_d3.prebuild(prefix, log)
    if state == "failed":
        print(f"WARNING: D3 kernel build failed for {env_name}: {detail}\n"
              f"  The adoption stands; only the D3 correction does not work in this env until this succeeds:\n"
              f"    python3 {build_d3.__file__} {prefix} --log {log}\n"
              f"  Recorded in {build_d3.marker_path(prefix)} (setup_verify reports it).",
              file=sys.stderr)
    else:
        print(f"d3 kernel: {state}: {detail}")
    return state

if __name__ == "__main__":
    raise SystemExit(main())
