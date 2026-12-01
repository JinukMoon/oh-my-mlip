#!/usr/bin/env python3
"""cluster_arch.py -- the GPU architecture to install for, decided without the agent.

On a workstation the GPU in the box decides (nvidia-smi). On an HPC login node
there is no GPU, but the GPU jobs will run on nodes SLURM knows about. This
module reads the GPU types SLURM lists (`sinfo -h -o "%P|%G"`, one partition
with --partition) and maps each type name to an `sm<NN>` arch:

  - an explicit arch (--gpu-arch or OMM_INSTALL_ARCH) wins: state "given";
  - a GPU visible here: state "local" (install.sh detects it itself);
  - no GPU and no SLURM: state "no_gpu" (nothing to decide here);
  - SLURM lists exactly one known arch (with no untyped or unknown GPU gres):
    state "single", with that arch;
  - several archs, an unknown type name, or untyped `gpu:N` gres: state
    "choice", with one question listing the choices. That question is the only
    thing the agent asks the user; the answer goes back as --gpu-arch smNN
    (or --partition P).

Usage: python3 scripts/cluster_arch.py [--partition P] [--gpu-arch smNN]   (prints one JSON line)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# Ordered: a longer / more specific name before any name it contains
# (a100 before a10, a4000 before a40, l40s before l40 before l4).
GPU_SM: list[tuple[str, str]] = [
    ("gh200", "sm90"), ("gb200", "sm100"), ("h200", "sm90"), ("h100", "sm90"), ("h800", "sm90"),
    ("b200", "sm100"), ("b100", "sm100"),
    ("a100", "sm80"), ("a800", "sm80"), ("a30", "sm80"),
    ("a6000", "sm86"), ("a5500", "sm86"), ("a5000", "sm86"), ("a4500", "sm86"), ("a4000", "sm86"),
    ("a40", "sm86"), ("a10", "sm86"), ("3090", "sm86"), ("3080", "sm86"),
    ("l40s", "sm89"), ("l40", "sm89"), ("l4", "sm89"), ("4090", "sm89"), ("6000ada", "sm89"),
    ("ada6000", "sm89"),
    ("pro6000", "sm120"), ("5090", "sm120"), ("5080", "sm120"),
    ("v100", "sm70"), ("t4", "sm75"),
]


def type_to_sm(gpu_type: str) -> str | None:
    name = re.sub(r"[^a-z0-9]", "", gpu_type.lower())
    for pattern, sm in GPU_SM:
        if pattern in name:
            return sm
    return None


def parse_sinfo(text: str) -> dict[str, list[str]]:
    """`%P|%G` lines -> {gpu type (or "" for untyped gpu:N): [partitions]}."""
    out: dict[str, list[str]] = {}
    for line in text.splitlines():
        if "|" not in line:
            continue
        partition, gres = line.split("|", 1)
        partition = partition.strip().rstrip("*")
        for item in re.sub(r"\([^)]*\)", "", gres).split(","):
            parts = item.strip().split(":")
            if not parts or parts[0] != "gpu":
                continue
            gpu_type = parts[1] if len(parts) >= 3 or (len(parts) == 2 and not parts[1].isdigit()) else ""
            plist = out.setdefault(gpu_type, [])
            if partition not in plist:
                plist.append(partition)
    return out


def detect(partition: str | None = None, gpu_arch: str | None = None, *, env: dict | None = None,
           run=subprocess.run, which=shutil.which, host_arch=None) -> dict:
    """The decision as a dict; `gpu_job` is true on a login node (no GPU here,
    SLURM present): models are then verified in a GPU job, not here."""
    env = os.environ if env is None else env
    if host_arch is None:
        sys.path.insert(0, str(REPO))
        from oh_my_mlip.registry import detect_host_arch
        host_arch = detect_host_arch
    local = host_arch()
    slurm = bool(which("sinfo"))
    gpu_job = local is None and slurm
    explicit = (gpu_arch or env.get("OMM_INSTALL_ARCH") or "").strip()
    if explicit:
        m = re.fullmatch(r"sm_?(\d+)", explicit.lower())
        if not m:
            return {"state": "invalid", "gpu_job": gpu_job,
                    "error": f"not an arch: {explicit!r} (expected smNN, e.g. sm80)"}
        return {"state": "given", "arch": f"sm{m.group(1)}", "gpu_job": gpu_job, "partition": partition,
                "source": "--gpu-arch" if gpu_arch else "OMM_INSTALL_ARCH"}
    if local:
        return {"state": "local", "arch": local, "gpu_job": False, "source": "nvidia-smi"}
    if not slurm:
        return {"state": "no_gpu", "arch": None, "gpu_job": False, "source": "no GPU visible and no SLURM"}
    cmd = ["sinfo", "-h", "-o", "%P|%G"] + (["-p", partition] if partition else [])
    try:
        text = run(cmd, capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        return {"state": "choice", "arch": None, "gpu_job": True, "types": {},
                "question": _question({}, partition, f"sinfo failed: {exc}")}
    types = parse_sinfo(text)
    table = {t or "(untyped gpu)": {"arch": type_to_sm(t) if t else None, "partitions": p} for t, p in types.items()}
    archs = {v["arch"] for v in table.values()}
    if len(archs) == 1 and None not in archs:
        arch = archs.pop()
        parts = sorted({p for v in table.values() for p in v["partitions"]})
        gpu_types = sorted(table)
        return {"state": "single", "arch": arch, "gpu_job": True, "source": "sinfo", "types": table,
                "gres_type": gpu_types[0] if len(gpu_types) == 1 else None,
                "partition": partition or (parts[0] if len(parts) == 1 else None)}
    return {"state": "choice", "arch": None, "gpu_job": True, "source": "sinfo", "types": table,
            "question": _question(table, partition, None)}


def _question(table: dict, partition: str | None, problem: str | None) -> dict:
    choices = [{"gpu_type": t, "arch": v["arch"], "partitions": v["partitions"]} for t, v in sorted(table.items())]
    where = f" in partition {partition}" if partition else ""
    text = ("This host has no GPU, so the GPU architecture to install for cannot be read here. "
            f"SLURM lists these GPU types{where}; which one will the verify and compute jobs use?")
    if problem:
        text = f"{problem}. Which GPU architecture (smNN) will the GPU jobs use?"
    elif not choices:
        text = f"SLURM lists no GPU{where}. Which GPU architecture (smNN) will the GPU jobs use?"
    return {"question": text, "choices": choices,
            "answer_with": "--gpu-arch smNN (e.g. sm80 for A100, sm90 for H100), or --partition P "
                           "when one partition holds a single GPU type"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--partition", default=None)
    ap.add_argument("--gpu-arch", default=None)
    args = ap.parse_args(argv)
    print(json.dumps(detect(args.partition, args.gpu_arch)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
