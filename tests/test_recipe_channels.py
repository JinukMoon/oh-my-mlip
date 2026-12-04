"""Recipes never resolve against Anaconda's defaults channel.

Miniconda's base configuration appends `defaults` to every solve unless the
recipe says `nodefaults`, and conda 25.x can ask for Anaconda's terms of service
on that channel in a non-interactive install. The recipes use conda-forge and
nvidia only.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ENVS = REPO_ROOT / "envs"

# Locks that still reference the defaults channel and await regeneration from a
# build of the current recipe. Empty since 2026-09-23, when the twelve locks
# recorded before `nodefaults` were rebuilt; no lock may reference that channel.
LOCKS_PENDING_REGENERATION: set[str] = set()


def test_every_recipe_excludes_the_defaults_channel():
    missing = []
    for recipe in sorted(ENVS.glob("*.yml")):
        block = re.search(r"^channels:\n((?:[ \t]+- .*\n)+)", recipe.read_text(), re.M)
        channels = re.findall(r"- (\S+)", block.group(1)) if block else []
        if "nodefaults" not in channels or "defaults" in channels:
            missing.append(f"{recipe.name}: {channels}")
    assert not missing, missing


def test_build_sidecars_override_channels():
    for sidecar in sorted(ENVS.glob("*.build.sh")):
        text = sidecar.read_text()
        for line in text.splitlines():
            if " create " in line and "-c conda-forge" in line:
                assert "--override-channels" in line, f"{sidecar.name}: {line.strip()}"


def test_no_new_lock_uses_the_defaults_channel():
    offending = {lock.name.split(".")[0] for lock in (ENVS / "locks").glob("*.conda.txt")
                 if "repo.anaconda.com" in lock.read_text()}
    assert offending <= LOCKS_PENDING_REGENERATION, sorted(offending - LOCKS_PENDING_REGENERATION)


def test_locks_carry_the_build_tool_pins_their_recipe_declares():
    """`pip freeze` hides pip/setuptools/wheel, so locks built from one dropped
    the older setuptools several recipes pin on purpose (their framework imports
    pkg_resources, removed in setuptools 81). A replay then installed conda's
    newer setuptools alone and failed at import."""
    import re
    missing = []
    for recipe in sorted(ENVS.glob("*.yml")):
        pins = [line.strip().lstrip("- ").strip()
                for line in recipe.read_text().splitlines()
                if re.match(r"^\s*-\s*(setuptools|pip|wheel)==\S+$", line)]
        lock = ENVS / "locks" / f"{recipe.stem}.pip.txt"
        if not pins or not lock.is_file() or recipe.stem in LOCKS_PENDING_REGENERATION:
            continue  # replaced wholesale by the regenerated lock
        have = lock.read_text()
        missing += [f"{lock.name}: {pin}" for pin in pins if pin not in have]
    # a build sidecar owns its pip passes, so its pins are the recipe's too
    # (alphanet.build.sh pins setuptools 78.1.1 for torch 2.1.2's cpp_extension;
    # the lock lacked it and an OMM_USE_LOCK=1 replay could not build D3)
    for sidecar in sorted(ENVS.glob("*.build.sh")):
        stem = sidecar.name[: -len(".build.sh")]
        lock = ENVS / "locks" / f"{stem}.pip.txt"
        if not lock.is_file() or stem in LOCKS_PENDING_REGENERATION:
            continue
        pins = sorted(set(re.findall(r"\b(?:setuptools|pip|wheel)==[0-9][\w.]*", sidecar.read_text())))
        have = lock.read_text()
        missing += [f"{lock.name}: {pin} (from {sidecar.name})" for pin in pins if pin not in have]
    assert not missing, missing


def test_tace_recipes_ship_the_nvrtc_link_library():
    """tace[eqx] JIT-links its runtime with -lnvrtc at the first call. The pip
    wheel has only libnvrtc.so.13, so on a machine without a system CUDA toolkit
    both TACE variants failed with "cannot find -lnvrtc"."""
    for name in ("tace.yml", "tace.cu130.yml"):
        deps = [ln.strip() for ln in (ENVS / name).read_text(encoding="utf-8").splitlines()]
        assert "- cuda-nvrtc-dev=13.0.88" in deps, name
    lock = (ENVS / "locks" / "tace.conda.txt").read_text(encoding="utf-8")
    assert "/cuda-nvrtc-dev-13.0.88-" in lock and "/cuda-nvrtc-13.0.88-" in lock


def _conda_pins(recipe: Path) -> list[tuple[str, str]]:
    """(name, version) of every `- name=version` conda line above the pip block."""
    pins = []
    for line in recipe.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text.startswith("- pip:"):
            break
        found = re.match(r"- ([a-z0-9_.\-]+)=([0-9][0-9.]*)\*?$", text)
        if found:
            pins.append((found.group(1), found.group(2).rstrip(".")))
    return pins


def test_locks_carry_every_conda_pin_their_recipe_declares():
    """A conda package added to a recipe must reach its lock too. Two locks
    missed one (eqnorm: cuda-cudart-dev, sevennet: libcublas-dev): a replay
    (OMM_USE_LOCK=1) then built an env without the CUDA headers the recipe adds
    for a machine that has no system CUDA toolkit."""
    missing = []
    for recipe in sorted(ENVS.glob("*.yml")):
        lock = ENVS / "locks" / f"{recipe.stem}.conda.txt"
        if not lock.is_file():
            continue  # a candidate sibling recipe: no lock yet, a replay stops
        have = lock.read_text(encoding="utf-8")
        missing += [f"{lock.name}: {name}={version}" for name, version in _conda_pins(recipe)
                    if not re.search(rf"/{re.escape(name)}-{re.escape(version)}", have)]
    assert not missing, missing


def test_every_recipe_with_nvcc_has_a_compiler_in_the_env():
    """nvcc needs a host compiler for the D3 kernel build. conda-forge's cuda-nvcc
    (12 and newer) brings one; the nvidia channel's 11.8 does not, so the eqnorm
    build used the system gcc and failed on a machine without one (and CUDA 11.8
    refuses a gcc newer than 11). A recipe with nvcc either pins gxx or has a
    lock that shows the compiler arrived with nvcc."""
    without = []
    for recipe in sorted(ENVS.glob("*.yml")):
        names = {name for name, _ in _conda_pins(recipe)}
        if "cuda-nvcc" not in names or "gxx" in names:
            continue
        lock = ENVS / "locks" / f"{recipe.stem}.conda.txt"
        if not lock.is_file() or "/gxx_impl_linux-64-" not in lock.read_text(encoding="utf-8"):
            without.append(recipe.name)
    assert not without, without


# pip packages that link CUDA libraries when they build an extension at the first
# call (or at pip install), and the conda packages that carry the unversioned
# .so / headers they link against. The pip nvidia-* wheels have only versioned
# libraries, so without these the build works only next to a system CUDA toolkit.
JIT_LINK_NEEDS = {
    "openequivariance": ("cuda-nvrtc-dev", "cuda-driver-dev"),  # -lnvrtc -lcuda
    "tace[eqx]": ("cuda-nvrtc-dev",),                           # -lnvrtc
}


def test_recipes_that_link_cuda_at_run_time_ship_the_link_libraries():
    missing = []
    for recipe in sorted(ENVS.glob("*.yml")):
        text = recipe.read_text(encoding="utf-8")
        names = {name for name, _ in _conda_pins(recipe)}
        for package, needs in JIT_LINK_NEEDS.items():
            if re.search(rf"^\s*- {re.escape(package)}==", text, re.M):
                missing += [f"{recipe.name}: {package} needs {need}" for need in needs if need not in names]
        # openequivariance 0.6 and newer is built by CMake at pip install and includes cublas_v2.h
        if re.search(r"^\s*- openequivariance==0\.[6-9]", text, re.M) and "libcublas-dev" not in names:
            missing.append(f"{recipe.name}: openequivariance >= 0.6 needs libcublas-dev")
    assert not missing, missing
