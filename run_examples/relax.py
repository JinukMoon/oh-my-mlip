#!/usr/bin/env python3
"""relax.py — relax a structure with one MLIP using the public oh_my_mlip API.

For a relaxation we need a live ASE optimizer attached across many force calls,
so this example uses the persistent `Worker` (one long-lived process for the
model's env) and drives an ASE optimizer against it. This avoids spawning a fresh
subprocess on every optimizer step.

LAUNCHER NEEDS ase: unlike single_point.py, the ASE optimizer (BFGS) runs in the
LAUNCHING interpreter (it drives the worker step by step), so this example must
be run with a python that can import ase. Use the model's own registry-resolved
interpreter — every model env ships ase — rather than a hand-picked one:
  python3 -c 'import sys; sys.path.insert(0, "<hub root>"); import oh_my_mlip; print(oh_my_mlip.resolve("<MODEL>")["python"])'
(when ase is missing, relax.py prints the exact command itself)
Only the heavy MLIP framework stays in the worker; ase here is just the optimizer
+ structure I/O. (single_point.py is fully ase-free in the launcher.)

Run (absolute hub path; <interp> is the interpreter printed above):
  OH_MY_MLIP_HOME=<hub root> <interp> <hub root>/run_examples/relax.py <MODEL> --structure PATH [--steps 50] [--fmax 0.05] [--d3]

Input selection:
  --structure PATH   relax exactly this file (any ase.io.read format). A missing
                     or unreadable path is an error (exit 2); nothing else is
                     substituted for it.
  (no --structure)   legacy demo mode: reads POSCAR from the current directory
                     if present, else relaxes a built-in rattled Cu cell as a
                     smoke test. The demo is labelled as such in the output and
                     is not a result for any user structure.
The identity of what was relaxed (path, sha256, atom count, formula) is printed
before the optimizer starts. For gated models export HF_TOKEN first
(docs/gated_models.md).

Convergence: the output reports `converged`, the final `fmax` (largest force
on a free atom), the steps taken and why it stopped. relaxed.extxyz is written
either way; exit 0 means converged, exit 3 means the step cap came first and
the structure is not a converged minimum.
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

_HOME = os.environ.get("OH_MY_MLIP_HOME") or str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, _HOME)

try:
    from ase.build import bulk  # noqa: E402
    from ase.calculators.calculator import Calculator, all_changes  # noqa: E402
    from ase.io import read  # noqa: E402
    from ase.optimize import BFGS  # noqa: E402
except ImportError as _exc:  # the optimizer runs HERE, so this interpreter needs ase
    # The registry is stdlib-only, so name the exact interpreter and command here
    # (the hint works from any directory; nothing depends on the cwd).
    _model = next((a for a in sys.argv[1:] if not a.startswith("-")), "MACE")
    try:
        from oh_my_mlip import resolve as _resolve
        _py = _resolve(_model)["python"]
    except Exception:  # noqa: BLE001 - fall back to the generic instruction
        _py = f"<the interpreter oh_my_mlip.resolve({_model!r})['python'] names>"
    # Run from any python3: hand over to the model's own interpreter (it ships
    # ase) once, so nobody has to look that interpreter up first.
    if (os.environ.get("OMM_RELAX_REEXEC") != "1" and os.path.isfile(_py) and os.access(_py, os.X_OK)
            and os.path.realpath(_py) != os.path.realpath(sys.executable)):
        _env = dict(os.environ, OMM_RELAX_REEXEC="1", OH_MY_MLIP_HOME=_HOME)
        os.execve(_py, [_py, str(Path(__file__).resolve()), *sys.argv[1:]], _env)
    print(
        f"relax.py needs ase in the interpreter that runs it ({sys.executable}): {_exc}.\n"
        "  The ASE optimizer drives the worker step by step, so it lives in the launcher.\n"
        f"  Rerun it with the model's own interpreter, which ships ase:\n"
        f"    OH_MY_MLIP_HOME={_HOME} {_py} {Path(__file__).resolve()} {' '.join(sys.argv[1:])}",
        file=sys.stderr,
    )
    raise SystemExit(2)
from oh_my_mlip import Worker  # noqa: E402
from oh_my_mlip.provider import WorkerError  # noqa: E402


class _WorkerCalculator(Calculator):
    """Thin ASE Calculator that routes every force call to a persistent Worker.

    The public `oh_my_mlip` API exposes the cross-env worker as a JSONL
    request/response surface (`Worker.request(atoms, properties)`), not an ASE
    calculator object — so an optimizer needs this small adapter. Each
    `calculate()` ships the current atoms to the long-lived env process and
    unpacks the returned energy/forces. One subprocess for the whole relaxation.
    """

    implemented_properties = ["energy", "forces"]

    def __init__(self, worker: Worker, **kwargs):
        super().__init__(**kwargs)
        self._worker = worker

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        resp = self._worker.request(self.atoms, properties=("energy", "forces"))
        if not resp.get("ok"):
            raise RuntimeError(f"worker request failed: {resp.get('error')}")
        results = resp["results"]
        import numpy as np

        self.results["energy"] = float(results["energy"])
        self.results["forces"] = np.asarray(results["forces"], dtype=float)


class InputError(ValueError):
    """An explicitly requested structure could not be loaded (never substituted)."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_atoms(structure: str | None):
    """Return (atoms, identity dict).

    Explicit `--structure`: the file must exist and parse, otherwise InputError;
    nothing is substituted for it. No argument: legacy demo mode — cwd POSCAR if
    present, else the built-in rattled Cu cell, labelled `demo`.
    """
    if structure is not None:
        path = Path(structure)
        if not path.is_file():
            raise InputError(f"--structure {structure!r}: no such file")
        try:
            atoms = read(str(path))
        except Exception as exc:  # ase raises many types; all mean "unreadable"
            raise InputError(f"--structure {structure!r}: not readable by ase.io.read ({exc})") from exc
        return atoms, {"source": "explicit", "path": str(path.resolve()), "sha256": _sha256(path)}
    poscar = Path("POSCAR")
    if poscar.exists():
        return read(str(poscar)), {"source": "cwd POSCAR", "path": str(poscar.resolve()), "sha256": _sha256(poscar)}
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
    atoms.rattle(stdev=0.1, seed=0)
    return atoms, {"source": "demo", "path": None, "sha256": None}


def _print_identity(atoms, ident: dict) -> None:
    if ident["source"] == "demo":
        print("structure   : [demo] built-in rattled Cu cell — no input file; "
              "this is a smoke test, not a result for any user structure")
    else:
        print(f"structure   : {ident['path']} ({ident['source']})")
        print(f"sha256      : {ident['sha256']}")
    print(f"atoms       : {len(atoms)} {atoms.get_chemical_formula()}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", default="MACE")
    ap.add_argument("--structure", default=None,
                    help="path to the structure to relax (any ase.io.read format); required for a real job. "
                         "Missing/unreadable -> exit 2, no substitute. Default: legacy demo (cwd POSCAR or built-in Cu)")
    ap.add_argument("--version", default=None)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--fmax", type=float, default=0.05)
    ap.add_argument("--d3", action="store_true")
    ap.add_argument("--arch", default=None, help="sm86/sm89 for arch-pinned models; default: host GPU auto-detect")
    args = ap.parse_args()

    try:
        atoms, ident = _load_atoms(args.structure)
    except InputError as exc:
        print(f"[oh-my-mlip] {exc}", file=sys.stderr)
        return 2
    _print_identity(atoms, ident)

    # One persistent env process backs an ASE calculator adapter for the whole relaxation.
    try:
        with Worker(args.model, version=args.version, apply_d3=args.d3, arch=args.arch) as worker:
            atoms.calc = _WorkerCalculator(worker)
            opt = BFGS(atoms)
            converged = bool(opt.run(fmax=args.fmax, steps=args.steps))
            # get_forces() applies the constraints, so fixed atoms count as zero
            final_fmax = float((atoms.get_forces() ** 2).sum(axis=1).max() ** 0.5) if len(atoms) else 0.0
    except WorkerError as exc:
        # Env not materialized (or worker failed to start): print the actionable
        # message, not a raw traceback.
        print(f"[oh-my-mlip] {exc}", file=sys.stderr)
        return 1

    print(f"model       : {args.model}{' +D3' if args.d3 else ''}")
    print(f"final energy: {atoms.get_potential_energy():.6f} eV")
    print(f"converged   : {'yes' if converged else 'no'}")
    print(f"final fmax  : {final_fmax:.4f} eV/A (target {args.fmax})")
    print(f"steps       : {opt.nsteps} of {args.steps}")
    print(f"stopped     : {'fmax reached the target' if converged else 'the step cap was reached first'}")
    out = Path("relaxed.extxyz")
    atoms.write(str(out))
    print(f"wrote       : {out}" + ("" if converged else " (NOT converged: raise --steps or check the structure)"))
    if not converged:
        print(f"[oh-my-mlip] relaxation did not converge in {args.steps} steps (final fmax {final_fmax:.4f} "
              f"> {args.fmax} eV/A); {out} is the last step, not a minimum.", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
