#!/usr/bin/env bash
# build_lammps_nnmtp.sh — build a LAMMPS binary carrying the NN-MTP pair style.
#
# Follows onthefly-distill/lammps/BUILD.md verbatim: clone stable LAMMPS, drop in
# pair_nnmtp.* from the sibling repo, cmake Release, make. The pair style is pure
# C++ (no LibTorch, no Python), so no extra packages are needed.
#
# The clone/build root defaults OUTSIDE the oh-my-mlip repo on purpose: the pair
# style is GPL-2.0 (derived from LAMMPS) and must never land inside this MIT
# tree — the repo guard checks committed files, and this script keeps even the
# working tree clean of it.
#
# Usage:
#   scripts/build_lammps_nnmtp.sh --repo <onthefly-distill dir> [--prefix <build root>]
#                                 [--ref <git-ref>] [-j N] [--system-tools]
# --repo (or ONTHEFLY_REPO env var) is required. Provides the path to the
# onthefly-distill checkout containing pair_nnmtp sources.
# --ref pins the LAMMPS clone to a specific tag/branch/commit; default is
# 'stable', which is upstream LAMMPS's own recommendation (BUILD.md), not an
# oh-my-mlip choice -- pass --ref only to deviate from that.
# Build tools: by default cmake, make, git and the C++ compiler come from a
# small conda env with pinned versions (<prefix>/lammps_buildtools), created on
# the first run, so a bare machine (a fresh Ubuntu container or Pod) needs no
# apt and every host builds with the same toolchain. The binary is serial (MPI
# stubs), as the distill loop runs it, and finds the env's libstdc++ through
# its rpath. --system-tools uses this machine's own cmake/make/git/c++ instead.
# Result:
#   <prefix>/lammps/build/lmp   (echoed at the end; export LMP_BIN=<that path>)
# Oracle:
#   "$LMP_BIN" -h | grep -c nnmtp   -> non-zero
set -euo pipefail

REPO="${ONTHEFLY_REPO:-}"
PREFIX="${OMM_BUILD_ROOT:-$HOME/.cache/oh-my-mlip}"
REF="stable"
JOBS="$(nproc)"
SYSTEM_TOOLS=0
# Pinned build toolchain (conda-forge). sysroot 2.17 keeps the binary runnable
# on any glibc >= 2.17; gxx 13.3 is the compiler the distill runs were built with.
TOOL_SPECS=("cmake=3.31.8" "make=4.4.1" "git=2.56.1" "gxx=13.3.0" "sysroot_linux-64=2.17")
while [ $# -gt 0 ]; do
  case "$1" in
    --repo)   REPO="$2"; shift 2 ;;
    --prefix) PREFIX="$2"; shift 2 ;;
    --ref)    REF="$2"; shift 2 ;;
    -j)       JOBS="$2"; shift 2 ;;
    --system-tools) SYSTEM_TOOLS=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[ -n "$REPO" ] || {
  echo "usage: scripts/build_lammps_nnmtp.sh --repo <onthefly-distill dir> [--prefix <build root>] [--ref <git-ref>] [-j N] [--system-tools]" >&2
  echo "error: --repo or ONTHEFLY_REPO env var is required" >&2
  exit 2
}
[ -f "$REPO/lammps/src/pair_nnmtp.cpp" ] || { echo "pair_nnmtp sources not found under $REPO/lammps/src" >&2; exit 1; }

CMAKE_ARGS=(-DCMAKE_BUILD_TYPE=Release)
if [ "$SYSTEM_TOOLS" = 0 ]; then
  CONDA=""
  for cand in "${MAMBA_EXE:-}" "${CONDA_EXE:-}" "$(command -v mamba || true)" "$(command -v conda || true)" \
              "$HOME/miniforge3/bin/conda" "$HOME/miniconda3/bin/conda"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then CONDA="$cand"; break; fi
  done
  [ -n "$CONDA" ] || {
    echo "build_lammps_nnmtp.sh: no conda or mamba found for the build toolchain (the hub's installs need one too)." >&2
    echo "Install Miniforge, or run with --system-tools on a machine that has cmake, make, git and a C++ compiler." >&2
    exit 1
  }
  TOOLS="$PREFIX/lammps_buildtools"
  STAMP="$TOOLS/.omm_buildtools"
  if [ "$(cat "$STAMP" 2>/dev/null)" != "${TOOL_SPECS[*]}" ]; then
    echo "build tools: creating $TOOLS (${TOOL_SPECS[*]})"
    rm -rf "$TOOLS"
    mkdir -p "$PREFIX"
    "$CONDA" create --yes --quiet --prefix "$TOOLS" --override-channels -c conda-forge "${TOOL_SPECS[@]}" \
      > "$PREFIX/lammps_buildtools.log" 2>&1 || {
        echo "build tools: conda create failed -- see $PREFIX/lammps_buildtools.log" >&2
        tail -n 20 "$PREFIX/lammps_buildtools.log" >&2
        exit 1
      }
    printf '%s' "${TOOL_SPECS[*]}" > "$STAMP"
  fi
  export PATH="$TOOLS/bin:$PATH"
  CMAKE="$TOOLS/bin/cmake"
  CMAKE_ARGS+=(-DCMAKE_C_COMPILER="$TOOLS/bin/x86_64-conda-linux-gnu-gcc"
               -DCMAKE_CXX_COMPILER="$TOOLS/bin/x86_64-conda-linux-gnu-g++"
               -DCMAKE_MAKE_PROGRAM="$TOOLS/bin/make"
               -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath,$TOOLS/lib -L$TOOLS/lib"
               -DBUILD_MPI=no)
else
# cmake: prefer PATH, else fall back to any conda-env cmake (host has no system cmake)
CMAKE="$(command -v cmake || true)"
if [ -z "$CMAKE" ]; then
  for c in "$HOME"/miniconda3/envs/*/bin/cmake; do [ -x "$c" ] && CMAKE="$c" && break; done
fi
# --system-tools: the build uses this machine's own tools. Name every missing
# one at once, before the clone: a minimal system (a fresh container) has none
# of them, and cmake's own "No CMAKE_CXX_COMPILER could be found" ends up in
# cmake.log only.
MISSING=()
[ -n "$CMAKE" ] || MISSING+=("cmake")
command -v git >/dev/null 2>&1 || MISSING+=("git")
command -v make >/dev/null 2>&1 || MISSING+=("make")
if [ -n "${CXX:-}" ]; then
  command -v "$CXX" >/dev/null 2>&1 || MISSING+=("the C++ compiler in CXX ($CXX)")
elif ! command -v c++ >/dev/null 2>&1 && ! command -v g++ >/dev/null 2>&1 && ! command -v clang++ >/dev/null 2>&1; then
  MISSING+=("a C++ compiler (c++, g++ or clang++; or set CXX)")
fi
if [ "${#MISSING[@]}" -gt 0 ]; then
  echo "build_lammps_nnmtp.sh --system-tools: this machine lacks what the LAMMPS build needs:" >&2
  printf '  - %s\n' "${MISSING[@]}" >&2
  echo "Install them (Debian/Ubuntu: apt-get install -y build-essential cmake git), or run" >&2
  echo "without --system-tools to build with the pinned conda toolchain. Nothing was cloned or built." >&2
  exit 1
fi
fi
mkdir -p "$PREFIX"
cd "$PREFIX"

if [ ! -d lammps/.git ]; then
  git clone -b "$REF" --depth 1 https://github.com/lammps/lammps
fi
cp "$REPO"/lammps/src/pair_nnmtp.*    lammps/src/
cp "$REPO"/lammps/src/pair_nnmtp_v2.* lammps/src/ 2>/dev/null || true

mkdir -p lammps/build
cd lammps/build

# cmake/make failures are common (missing system libs, compiler mismatches)
# and their real cause lives in the log tail, not in this script's own exit
# message -- point at it before bailing instead of leaving the agent to guess
# which log to open.
_on_build_fail() {
  echo "build failed -- see the log tail below (full logs: $PWD/cmake.log, $PWD/make.log)" >&2
  tail -n 40 cmake.log make.log 2>/dev/null >&2 || true
}
trap _on_build_fail ERR

"$CMAKE" ../cmake "${CMAKE_ARGS[@]}" >cmake.log 2>&1
make -j "$JOBS" >make.log 2>&1
trap - ERR

LMP="$PREFIX/lammps/build/lmp"
n="$("$LMP" -h 2>/dev/null | grep -c nnmtp || true)"
echo "built: $LMP"
echo "nnmtp styles visible in -h: $n"
[ "$n" -gt 0 ] || { echo "ORACLE FAIL: nnmtp not present in $LMP" >&2; exit 1; }
echo "export LMP_BIN=$LMP"
