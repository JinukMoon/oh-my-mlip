"""oh_my_mlip.mcp_server — a thin MCP adapter over the public oh_my_mlip API.

This module exposes the existing teacher-provider interface
(``list_models`` / ``resolve`` / ``run`` / ``Worker``) as
Model-Context-Protocol tools so a tool-calling agent can drive the hub the same
way a human follows ``AGENTS.md``. It REIMPLEMENTS NOTHING — every tool is a
small wrapper that validates its arguments and forwards to the real function.

Two classes of tool:

  * GPU-free (work right now, pure registry reads, no env/torch/GPU needed):
      ``list_models``, ``describe_model``, ``model_status``, ``install_model``
      (reports whether an env is installed and the command that installs it).
  * compute-dependent (need an installed conda env + GPU at runtime):
      ``run_singlepoint``, ``run_relax``, ``run_catbench``.

The ``mcp`` SDK is imported LAZILY (see ``_require_mcp``) so that importing
``oh_my_mlip`` never requires ``mcp`` to be installed — mirroring how torch /
ase / huggingface_hub are guarded elsewhere in this package. Building the server
(``build_server``) or running it (``main``) DOES require ``mcp``; install it with
``pip install -r requirements-mcp.txt``.

Launch the server over stdio::

    python -m oh_my_mlip.mcp_server

or point your MCP client at that command.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from oh_my_mlip import registry

__all__ = ["build_server", "main", "TOOL_NAMES", "GPU_FREE_TOOLS"]

# The exact set of tools the server registers (kept here so tests can assert the
# surface without importing mcp). Order matches AGENTS.md's section -> tool map.
TOOL_NAMES: tuple[str, ...] = (
    "list_models",
    "describe_model",
    "model_status",
    "run_singlepoint",
    "run_relax",
    "install_model",
    "verify_model",
    "run_catbench",
    "job_status",
)

# Tools that need no GPU / conda env / heavy deps — they answer from the registry.
GPU_FREE_TOOLS: frozenset[str] = frozenset(
    {"list_models", "describe_model", "model_status", "install_model", "job_status"}
)


# ── lazy mcp guard ────────────────────────────────────────────────────────────
def _require_mcp():
    """Import and return ``FastMCP`` lazily.

    Importing ``oh_my_mlip`` must never require ``mcp``; only constructing /
    running the server does. Raise a clear, actionable error if it is absent.
    """
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover - exercised via test skip
        raise ImportError(
            "the MCP server requires the 'mcp' package, which is an optional "
            "extra. Install it with:  pip install -r requirements-mcp.txt"
        ) from exc
    return FastMCP


# ── structure -> ase.Atoms conversion (run_singlepoint / run_relax input) ─────
def structure_to_atoms(structure: Any):
    """Convert a tool ``structure`` argument into an ``ase.Atoms``.

    Accepts any of:
      * a path (str) to an ASE-readable structure file (POSCAR, .cif, .xyz, ...);
      * a full ``Atoms.todict()`` dict (round-trips losslessly);
      * a simple dict ``{"symbols", "positions", [cell], [pbc]}`` describing a
        cell of atoms.

    ``ase`` is imported lazily so this module imports without it; the conversion
    itself needs ase (it is present in every model env and in the supervisor's
    runtime). Raises ``ValueError`` with an actionable message on bad input.
    """
    if isinstance(structure, str):
        path = Path(structure).expanduser()
        if not path.exists():
            raise ValueError(f"structure path does not exist: {structure!r}")
        from ase.io import read

        return read(str(path))

    if not isinstance(structure, dict):
        raise ValueError(
            "structure must be a file path (str) or a dict "
            "(Atoms.todict() or {symbols, positions, cell?, pbc?}); "
            f"got {type(structure).__name__}"
        )

    # Validate the dict shape BEFORE importing numpy/ase, so malformed input
    # raises a clear ValueError even on a host without those deps (e.g. the
    # GPU-free CI runner).
    is_todict = "numbers" in structure and "symbols" not in structure
    if not is_todict and (
        "symbols" not in structure or "positions" not in structure
    ):
        raise ValueError(
            "structure dict must contain 'symbols' and 'positions' "
            "(or be a full Atoms.todict() with 'numbers')"
        )

    import numpy as np
    from ase import Atoms

    # Full Atoms.todict() round-trip: it carries 'numbers' (+ positions/cell/pbc).
    if is_todict:
        from oh_my_mlip._worker import decode_atoms

        return decode_atoms(structure)

    kwargs: dict[str, Any] = {
        "symbols": structure["symbols"],
        "positions": np.asarray(structure["positions"], dtype=float),
    }
    if structure.get("cell") is not None:
        kwargs["cell"] = np.asarray(structure["cell"], dtype=float)
    if structure.get("pbc") is not None:
        kwargs["pbc"] = structure["pbc"]
    return Atoms(**kwargs)


# ── one response shape for every tool ────────────────────────────────────────
def _envelope(fn):
    """Every tool answers {"ok": true, ...} or {"ok": false, "error": "..."}:
    a registry, worker or fetch error becomes the error string, never an
    exception the client has to parse differently per tool."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            out = fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - the client gets the message either way
            return {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}
        if isinstance(out, dict) and "ok" not in out:
            out = {"ok": True, **out}
        return out

    return wrapper


def _install_command(target: str) -> str:
    """The one install command of AGENTS.md: the sweep, run in the background and
    polled with `setup_sweep.py report --wait`."""
    return f'python3 "{Path(registry.home()) / "scripts" / "setup_sweep.py"}" start --targets {target}'


# ── graceful "env not installed" guard for compute tools ─────────────────────
def _env_hint(model: str, version: str | None) -> str:
    """Return an actionable hint naming the one install command (absolute path)."""
    try:
        spec = registry.resolve(model, version=version)
        env = spec["env"]
    except Exception:  # noqa: BLE001 - resolution errors handled by caller
        env = "<env>"
    return (
        f"the conda env {env!r} for {model} is not installed yet. Install and verify it "
        f"with:  {_install_command(version or model)}  (it backgrounds itself; poll with setup_sweep.py report --wait)"
    )


def _env_python_exists(model: str, version: str | None) -> bool:
    """True if the model's env interpreter exists on disk (env is materialized)."""
    spec = registry.resolve(model, version=version)
    return Path(spec["python"]).exists()


# ── status data (mirrors scripts/gen_status_table.py, GPU-free) ──────────────
_VALIDATION_LABEL = {
    "validated_sm86": "validated (sm86)",
    "validated_sm89": "validated (sm89)",
    "gpu_pending": "gpu pending",
    "cpu_only": "cpu only",
    "tier1_cpu_driver_skew": "CPU only (GPU driver too old)",
}


_ARCH_COLUMNS = ("sm120",)


def _arch_state(models: dict, framework: str, version: str, arch: str) -> str:
    """validated / candidate / failed / unsupported / not checked -- as gen_status_table renders it."""
    table_path = Path(registry.home()) / "envs" / "_arch_recipes.json"
    try:
        table = json.loads(table_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        table = {}
    entry = (table.get(arch) or {}).get(models[framework].get("env"))
    if isinstance(entry, dict) and not entry.get("recipe"):
        return "unsupported"
    state = (models[framework]["versions"][version].get("arch_validation") or {}).get(arch)
    if state == "validated" and isinstance(entry, dict) and entry.get("status") == "candidate":
        return "candidate"  # the arch table's marker (e.g. a nightly wheel), as gen_status_table
    return state if state in ("validated", "failed") else "not checked"


def _status_rows() -> list[dict[str, Any]]:
    """Build the per-(model, version) status rows from models.json.

    Renders the SAME data as ``scripts/gen_status_table.py``: mlip name,
    framework, weights, validation (human label) and gated. Pure registry read —
    no GPU.
    """
    models = registry.load_models()
    rows: list[dict[str, Any]] = []
    for framework, info in models.items():
        if framework.startswith("_"):
            continue
        for version, vinfo in info.get("versions", {}).items():
            code = vinfo.get("validation", "unknown")
            rows.append(
                {
                    "model": vinfo.get("mlip_name", version),
                    "framework": framework,
                    "version": version,
                    "weights": vinfo.get("weights", "bundled"),
                    "validation": _VALIDATION_LABEL.get(code, code),
                    "validation_code": code,
                    # newer GPU archs are reported on their own: a sm89 label says
                    # nothing about them (envs/_arch_recipes.json, arch_validation)
                    **{arch: _arch_state(models, framework, version, arch) for arch in _ARCH_COLUMNS},
                    "gated": bool(vinfo.get("gated", False)),
                }
            )
    return rows


# ── blocking bodies, run inside a job process (oh_my_mlip/mcp_jobs.py) ─────────
def relax_blocking(model: str, structure: Any, fmax: float = 0.05, steps: int = 200,
                   version: str | None = None, apply_d3: bool = False) -> dict:
    """BFGS against a persistent Worker; run inside an MCP job (oh_my_mlip/mcp_jobs.py)."""
    try:
        atoms = structure_to_atoms(structure)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    if not _env_python_exists(model, version):
        return {"ok": False, "error": _env_hint(model, version)}

    import numpy as np
    from ase.calculators.calculator import Calculator, all_changes
    from ase.optimize import BFGS

    from oh_my_mlip import Worker

    class _WorkerCalculator(Calculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self, worker: "Worker", **kwargs):
            super().__init__(**kwargs)
            self._worker = worker

        def calculate(
            self,
            atoms=None,
            properties=("energy", "forces"),
            system_changes=all_changes,
        ):
            super().calculate(atoms, properties, system_changes)
            resp = self._worker.request(
                self.atoms, properties=("energy", "forces")
            )
            if not resp.get("ok"):
                raise RuntimeError(
                    f"worker request failed: {resp.get('error')}"
                )
            res = resp["results"]
            self.results["energy"] = float(res["energy"])
            self.results["forces"] = np.asarray(res["forces"], dtype=float)

    with Worker(model, version=version, apply_d3=apply_d3) as worker:
        atoms.calc = _WorkerCalculator(worker)
        opt = BFGS(atoms, logfile=None)
        opt.run(fmax=fmax, steps=steps)
        nsteps = opt.get_number_of_steps()

    forces = atoms.get_forces()
    fmax_final = float(np.linalg.norm(forces, axis=1).max()) if len(atoms) else 0.0
    return {
        "ok": True,
        "energy": float(atoms.get_potential_energy()),
        "fmax": fmax_final,
        "steps": int(nsteps),
        "converged": fmax_final <= fmax,
        "atoms": json.loads(json.dumps(atoms.todict(), default=_todict_default)),
    }


def catbench_blocking(tag: str, data_dir: str, models: list[str] | None = None, calc_num: int = 3,
                      apply_d3: bool = False) -> dict:
    """Emit and run each model's catbench job files; run inside an MCP job."""
    import subprocess

    from oh_my_mlip import list_models as _list_models
    from oh_my_mlip import resolve as _resolve

    work = Path(data_dir).expanduser()
    data_file = work / "raw_data" / f"{tag}_adsorption.json"
    if not data_file.exists():
        return {
            "ok": False,
            "error": (
                f"benchmark data not found: {data_file}. This repo bundles "
                "no data — provide your own raw_data/<tag>_adsorption.json "
                "(see run_examples/README.md)."
            ),
        }

    roster = _list_models()
    selected = [m for m in roster if (models is None or m in models)]
    if not selected:
        return {"ok": False, "error": "no models selected from the roster."}

    # Every executed action exists first as a file (AGENTS.md): the same
    # job files catbench_quickstart.py writes, run as their .sh.
    import sys as _sys
    _sys.path.insert(0, str(Path(registry.home()) / "scripts"))
    import catbench_jobgen

    per_model: list[dict[str, Any]] = []
    for model in selected:
        try:
            spec = _resolve(model)
        except registry.RegistryError as exc:
            per_model.append(
                {"model": model, "status": "skipped", "reason": str(exc)}
            )
            continue
        if not Path(spec["python"]).exists():
            per_model.append(
                {
                    "model": model,
                    "status": "skipped",
                    "reason": _env_hint(model, None),
                }
            )
            continue

        mlip_name = spec.get("version", model) + ("_D3" if apply_d3 else "")
        try:
            artifacts = catbench_jobgen.emit(spec, mlip_name, tag, calc_num, apply_d3, work)
        except FileExistsError as exc:
            per_model.append({"model": model, "status": "skipped", "reason": str(exc)})
            continue
        proc = subprocess.run(["sh", str(artifacts["sh"])], cwd=str(work))
        per_model.append(
            {
                "model": model,
                "mlip_name": mlip_name,
                "status": "ok" if proc.returncode == 0 else "failed",
                "returncode": proc.returncode,
                "job": str(artifacts["sh"]),
            }
        )

    ran = [m for m in per_model if m["status"] in ("ok", "failed")]
    return {
        "ok": bool(ran),
        "result_dir": str(work / "result"),
        "models": per_model,
        "aggregate_hint": (
            f"python3 {Path(registry.home()) / 'scripts' / 'catbench_report.py'} "
            f"--result {work / 'result'} --out {work / 'report'}"
        ),
    }


# ── server construction ───────────────────────────────────────────────────────
def build_server():
    """Construct and return the ``FastMCP`` server with all tools registered.

    Requires ``mcp`` (raises a clear ImportError otherwise). The tool docstrings
    become the descriptions the calling agent sees, so they state which tools are
    GPU-free and which execute at GPU runtime.
    """
    FastMCP = _require_mcp()
    mcp = FastMCP("oh-my-mlip")

    # ── GPU-free registry tools ──────────────────────────────────────────────
    @mcp.tool()
    @_envelope
    def list_models() -> dict:
        """List every registered MLIP framework and its versions. GPU-FREE.

        Pure registry read (no GPU, no conda env, no model load). Returns the
        framework keys in registry order plus each framework's version list and
        default version. Start here (maps to AGENTS.md sections 0-1).
        """
        out: dict[str, Any] = {"models": []}
        models = registry.load_models()
        for name in registry.list_models(models):
            info = models[name]
            out["models"].append(
                {
                    "framework": name,
                    "versions": registry.list_versions(name, models),
                    "default_version": info.get("default_version"),
                }
            )
        return out

    @mcp.tool()
    @_envelope
    def describe_model(model: str, version: str | None = None) -> dict:
        """Resolve a model into its codegen dict. GPU-FREE.

        Wraps ``oh_my_mlip.resolve(model, version)``: returns env name, env
        interpreter path, import + inference code lines, parsed ``env_run``,
        and the ``arch_pinned`` / ``gated`` / ``weights`` / ``validation`` flags.
        No model is loaded. ``version=None`` selects the framework's default.
        Use this before run_singlepoint to see a model's run conditions.
        """
        spec = registry.resolve(model, version=version)
        # Return a JSON-safe copy (env_run is already a plain dict of strings).
        return dict(spec)

    @mcp.tool()
    @_envelope
    def model_status() -> dict:
        """Per-model status: validation / gated / weights. GPU-FREE.

        Renders the same data as ``scripts/gen_status_table.py`` (the detailed
        ``docs/model_status.md`` table) straight from ``models.json`` — the single
        source of truth, so it can never overclaim. Pure registry read.
        """
        return {"rows": _status_rows()}

    # ── compute-dependent tools (need a materialized env + GPU at runtime) ────
    @mcp.tool()
    @_envelope
    def run_singlepoint(
        model: str,
        structure: Any,
        version: str | None = None,
        apply_d3: bool = False,
        device: str = "cuda",
    ) -> dict:
        """Single-point energy + forces for one structure. NEEDS A GPU/ENV AT RUNTIME.

        Wraps ``oh_my_mlip.run(model, atoms, properties=("energy","forces"))``,
        which spawns the model's own env interpreter, computes, and tears it
        down. ``structure`` is an ASE-readable spec — one of:
          * a path to a structure file (POSCAR / .cif / .xyz / ...);
          * a full ``Atoms.todict()`` dict;
          * a simple dict ``{"symbols", "positions", "cell"?, "pbc"?}``.
        Set ``apply_d3=True`` for the D3 dispersion correction; ``device="cpu"``
        works only for models whose load line takes a device (the rest are
        refused, docs/agent/basics.md ground rule 6). Returns
        ``{"energy", "forces"}``. If the model's env is not installed yet, returns
        an actionable error pointing at install_model / install.sh instead of a
        traceback.
        """
        from oh_my_mlip import run

        try:
            atoms = structure_to_atoms(structure)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if not _env_python_exists(model, version):
            return {"ok": False, "error": _env_hint(model, version)}
        results = run(
            model,
            atoms,
            properties=("energy", "forces"),
            device=device,
            version=version,
            apply_d3=apply_d3,
        )
        return {"ok": True, "results": results}

    @mcp.tool()
    @_envelope
    def run_relax(
        model: str,
        structure: Any,
        fmax: float = 0.05,
        steps: int = 200,
        version: str | None = None,
        apply_d3: bool = False,
        timeout_s: int = 7200,
    ) -> dict:
        """Start a BFGS relaxation against one MLIP as a job. NEEDS A GPU/ENV AT RUNTIME.

        Returns at once with ``job_id`` and ``log``; poll ``job_status(job_id)``
        until it reports ``done`` (then ``result`` holds the final energy, max
        force, step count, ``converged`` and the relaxed structure as
        ``Atoms.todict()``), ``failed`` or ``timeout``. The job runs in its own
        process under ``$OH_MY_MLIP_HOME/.mcp_jobs/`` and is stopped after
        ``timeout_s`` seconds. ``structure`` accepts the same forms as
        run_singlepoint. A missing env returns the install command at once.
        """
        structure_to_atoms(structure)                     # a bad structure fails now, not in the job
        if not _env_python_exists(model, version):
            return {"ok": False, "error": _env_hint(model, version)}
        from oh_my_mlip import mcp_jobs
        return mcp_jobs.start("relax", {"model": model, "structure": structure, "fmax": fmax, "steps": steps,
                                        "version": version, "apply_d3": apply_d3}, timeout_s)

    @mcp.tool()
    @_envelope
    def install_model(model: str, version: str | None = None) -> dict:
        """Report whether a model's conda env is installed, and how to install it.

        Environments are built from their recipes by ``install.sh`` (conda +
        PyPI), which takes minutes to tens of minutes, so this tool does not
        run the build itself. When the env is present it returns its
        interpreter; otherwise it returns the exact command to run in a shell.
        GATED models additionally need the upstream license accepted and a
        Hugging Face login before their weights download on first use.
        """
        try:
            spec = registry.resolve(model, version=version)
        except registry.RegistryError as exc:
            return {"ok": False, "error": str(exc)}
        command = _install_command(version or model)
        result: dict[str, Any] = {"env": spec["env"], "command": command,
                                  "gated": bool(spec.get("gated")),
                                  "note": "a first build takes 30-120 min: run the command in the background and "
                                          "poll `setup_sweep.py report --wait` (docs/agent/install.md §9.4); it builds and verifies"}
        if spec.get("gated"):
            result["license_url"] = spec.get("license_url")
        if Path(spec["python"]).exists():
            return {"ok": True, "python": spec["python"], **result}
        return {"ok": False, "error": f"the {spec['env']} env is not installed; run: {command}",
                **result}

    @mcp.tool()
    @_envelope
    def verify_model(version: str) -> dict:
        """The done-check for an install: energy and forces on the GPU. NEEDS A GPU/ENV.

        Runs ``scripts/setup_verify.py <version> --json`` (the only oracle
        AGENTS.md accepts for "installed and working") and returns its verdict:
        ``pass``, ``device``, ``degraded``, ``reason``, ``energy_ev`` ... A first
        call may download the model's weights, which can take many minutes.
        """
        import subprocess
        import sys

        script = Path(registry.home()) / "scripts" / "setup_verify.py"
        proc = subprocess.run([sys.executable, str(script), version, "--json"],
                              capture_output=True, text=True)
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
        if not lines:
            return {"ok": False, "error": (proc.stderr.strip().splitlines() or ["no verdict printed"])[-1]}
        verdict = json.loads(lines[-1])
        return {"ok": bool(verdict.get("pass")), "verdict": verdict}

    @mcp.tool()
    @_envelope
    def run_catbench(
        tag: str,
        data_dir: str,
        models: list[str] | None = None,
        calc_num: int = 3,
        apply_d3: bool = False,
        timeout_s: int = 86400,
    ) -> dict:
        """Start a catbench adsorption benchmark across models as a job. NEEDS A GPU/ENV AT RUNTIME.

        You bring your own data: ``<data_dir>/raw_data/<tag>_adsorption.json``
        must exist (this repo bundles no benchmark data). Each selected model's
        job files are written to ``<data_dir>/jobs/`` (as
        ``run_examples/catbench_quickstart.py`` does) and run one after the
        other. Returns at once with ``job_id`` and ``log``; poll
        ``job_status(job_id)``: ``result`` then lists per-model exit codes, the
        result directory and the report command. Stopped after ``timeout_s``.
        """
        data_file = Path(data_dir).expanduser() / "raw_data" / f"{tag}_adsorption.json"
        if not data_file.exists():
            return {"ok": False, "error": (f"benchmark data not found: {data_file}. This repo bundles no data — "
                                           "provide your own raw_data/<tag>_adsorption.json.")}
        from oh_my_mlip import mcp_jobs
        return mcp_jobs.start("catbench", {"tag": tag, "data_dir": data_dir, "models": models,
                                           "calc_num": calc_num, "apply_d3": apply_d3}, timeout_s)

    @mcp.tool()
    @_envelope
    def job_status(job_id: str) -> dict:
        """State of a job started by run_relax or run_catbench. GPU-FREE.

        ``status`` is ``running``, ``done``, ``failed`` or ``timeout``; ``log_tail``
        is the end of its log; ``result`` is present once ``done``. Poll with a
        pause between calls; a finished job's record stays until you delete
        ``$OH_MY_MLIP_HOME/.mcp_jobs/<job_id>``.
        """
        from oh_my_mlip import mcp_jobs
        return mcp_jobs.status(job_id)

    return mcp


def _todict_default(obj):
    """JSON default for Atoms.todict() (numpy arrays/scalars -> native)."""
    import numpy as np

    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def main() -> None:
    """Build the server and run it over stdio. Requires ``mcp``.

    Launch with:  ``python -m oh_my_mlip.mcp_server``
    """
    server = build_server()
    server.run()


if __name__ == "__main__":
    main()
