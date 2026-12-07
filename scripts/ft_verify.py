#!/usr/bin/env python3
"""ft_verify.py <ckpt> --model <M> [--device cuda|cpu] --json -- the oracle
that makes a `demonstrated` finetune verdict possible (patterned on
setup_verify.py).

Loads a fine-tuned checkpoint through that FAMILY's OWN ASE calculator,
INSIDE that family's own env (never the ambient interpreter -- MACE/SevenNet/
DeePMD checkpoints only load inside their own torch/deepmd build), computes
energy + forces on one small Cu-bulk frame, and exits 0 iff both are finite
(and, on --device cuda, iff the forward demonstrably ran on the GPU).

This is deliberately narrow: it proves the checkpoint LOADS and PRODUCES A
NUMBER, exactly like setup_verify.py proves an installed model does. It does
NOT judge fine-tuning quality (loss curves, held-out MAE, ...) -- that is out
of scope for an install/execution oracle.

Witness contract (consumed by scripts/ft_sweep.py): the verdict JSON carries
  pass            bool
  version         the EXACT registry variant the reload was built for --
                  `--model <family>` alone resolves the family default, so
                  pass `--version <variant>` (or the variant name as --model)
                  for a checkpoint fine-tuned from a non-default variant (a
                  SevenNet checkpoint reloaded under the wrong modal= would
                  otherwise be judged against the wrong construct)
  energy_ev       finite float
  forces_shape    exactly [4, 3] (the Cu-bulk probe frame has 4 atoms)
  forces_finite   True (every force component finite)
  device          the device requested ("cuda" | "cpu")
  gpu_used        MEASURED inside the family env DURING the E/F forward, from
                  the backend's own execution record -- never a constant, and
                  never a memory-allocation proxy:
                    torch families  a TorchDispatchMode wraps exactly the
                                    get_potential_energy()/get_forces() calls
                                    and counts ATen compute ops that received
                                    a CUDA tensor INPUT (allocation, fill, copy
                                    and view ops are excluded), so a CPU
                                    forward next to an unrelated CUDA
                                    allocation records zero and fails;
                    GRACE (TF)      tf.debugging.set_log_device_placement is
                                    switched on for the forward only and the
                                    placer/executor log lines are parsed for
                                    compute ops placed on device:GPU:N; the TF
                                    profiler also traces the forward and the
                                    events on its /device:GPU:N planes (CUPTI
                                    kernel activity) count as GPU compute, which
                                    covers a saved_model forward run as one XLA
                                    cluster that logs no per-op placement.
                    Nequix (JAX)    jax.profiler traces the forward; a GPU
                                    forward adds a /device:GPU:N process whose
                                    CUPTI stream names include Compute.
  witness         the raw counts behind gpu_used (backend, op totals, names)
A `--device cpu` run pins CUDA_VISIBLE_DEVICES="" (and deepmd's DEVICE=cpu)
in the child so families whose calculators auto-select a GPU really stay on
the CPU; `--device cuda` leaves the env alone and lets the calculator choose.

Loader capability discovery (ft_sweep.py's first probe):
  python3 scripts/ft_verify.py --list-loaders --json
prints ONE JSON line {"loaders": [family, ...], "source": "..."} and exits 0.

Usage:
  python3 scripts/ft_verify.py ft_mace/MACE_run-123.model --model MACE --json
  python3 scripts/ft_verify.py ft_sevennet/checkpoint_best.pth --model SevenNet --json
  python3 scripts/ft_verify.py ft_deepmd/model.ckpt.pt --model DeePMD --json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent
sys.path.insert(0, str(_REPO_ROOT))

from oh_my_mlip import registry as reg  # noqa: E402

# Witness tails, appended UNFORMATTED (no str.format placeholders -- the
# template head binds DEVICE, atoms and atoms.calc; the tail owns the forward).
#
# torch: a TorchDispatchMode sees every ATen op the forward dispatches,
# including ops issued from inside TorchScript modules (metatomic/PET exports
# are scripted) -- checked in the MACE (torch 2.6.0+cu124) and
# pet (torch 2.9.1+cu128) envs: a CUDA forward of a python or scripted module
# records addmm/tanh/sum/... with CUDA inputs, while a CPU forward run next to
# torch.empty/zeros/ones(device="cuda") or an H2D copy records zero
# CUDA-input compute ops. torch.profiler was rejected for this job because
# kineto captured no CUDA activity at all on some hosts (CUPTI), i.e. it
# would fail a genuine GPU forward too.
_TORCH_WITNESS_TAIL = '''
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

# ops that touch a CUDA tensor without computing anything on it: allocation,
# initialisation, host<->device movement, metadata views, scalar readback.
_NON_COMPUTE = {
    "empty", "empty_like", "empty_strided", "zeros", "zeros_like", "ones", "ones_like",
    "full", "full_like", "fill_", "zero_", "copy_", "_to_copy", "to", "clone", "contiguous",
    "detach", "alias", "view", "view_as", "reshape", "unsqueeze", "squeeze", "t", "transpose",
    "permute", "expand", "narrow", "select", "slice", "as_strided", "resize_", "_local_scalar_dense",
    "is_nonzero", "_unsafe_view", "lift_fresh",
}


class _ForwardWitness(TorchDispatchMode):
    """Records, for the ops dispatched while the mode is active, how many
    compute ops received at least one CUDA tensor as input."""

    def __init__(self):
        super().__init__()
        self.ops_total = 0
        self.cuda_ops = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        self.ops_total += 1
        packet = getattr(func, "overloadpacket", None)
        name = getattr(packet, "__name__", None) or str(func)
        if name not in _NON_COMPUTE:
            for t in tree_flatten((args, kwargs))[0]:
                if isinstance(t, torch.Tensor) and t.device.type == "cuda":
                    self.cuda_ops[name] = self.cuda_ops.get(name, 0) + 1
                    break
        return func(*args, **kwargs)


with _ForwardWitness() as _w:
    e = float(atoms.get_potential_energy())
    f = atoms.get_forces()
gpu_used = bool(_w.cuda_ops)
import numpy as _np
print(json.dumps({
    "energy_ev": e, "forces_shape": list(f.shape), "forces_finite": bool(_np.isfinite(_np.asarray(f, dtype=float)).all()),
    "gpu_used": gpu_used, "device": DEVICE,
    "witness": {"backend": "torch", "method": "TorchDispatchMode cuda-input compute ops during E/F forward",
                "ops_total": _w.ops_total, "cuda_compute_ops": sum(_w.cuda_ops.values()),
                "cuda_op_names": sorted(_w.cuda_ops)[:16]},
}))
'''

# TensorFlow (GRACE): TF logs the device every placed op / executed eager op
# lands on when set_log_device_placement(True) is on (placer.cc "name:
# (OpType): /job:.../device:GPU:0" and execute.cc "Executing op X in device
# ..."). The C++ log goes to fd 2, so fd 2 is redirected to a temp file for
# the forward only; non-placement lines are re-emitted to stderr afterwards.
# Checked in the grace env (TF 2.16.2): eager and jit_compile'd
# tf.function ops both log placement lines in this exact format -- but a
# restored gracemaker saved_model runs its forward as one XLA cluster and logs
# no per-op placement. The TF profiler traces the same forward: checked on an
# RTX 4060 Ti, that forward put 10444 events on the /device:GPU:0 plane, and
# with CUDA_VISIBLE_DEVICES="" the trace has no GPU plane at all. Those GPU
# plane events are CUPTI kernel activity, the backend's execution record, and
# are added to the GPU compute count; a profiler that cannot start records zero
# and the GPU branch fails closed. On a host
# where the grace env registers no GPU device at all ("Cannot dlopen some GPU
# libraries"), the GPU branch of this witness cannot pass -- it fails closed,
# which is the correct verdict.
_TF_WITNESS_TAIL = '''
import os
import re
import sys
import tempfile
import tensorflow as tf

_gpus = [d.name for d in tf.config.list_physical_devices("GPU")]
_PLACE = re.compile(r"^\\s*(?:[0-9.: -]*[IWE] [^\\]]*\\] )?([^\\s:]+): \\(([A-Za-z0-9_]+)\\): /job:\\S*/device:(GPU|CPU):\\d+\\s*$")
_EXEC = re.compile(r"Executing op ([A-Za-z0-9_]+) in device /job:\\S*/device:(GPU|CPU):\\d+")
_SKIP = {"_Arg", "_Retval", "_EagerConst", "_DeviceArg", "_DeviceRetval", "Const", "Identity",
         "IdentityN", "NoOp", "Placeholder", "VarHandleOp", "ReadVariableOp"}
_log = tempfile.TemporaryFile("w+")
_prof_dir = tempfile.mkdtemp(prefix="ft_verify_tfprof_")
_prof_error = None
try:
    tf.profiler.experimental.start(_prof_dir)
except Exception as _exc:  # no CUPTI / profiler already running: no GPU plane evidence
    _prof_error = repr(_exc)
tf.debugging.set_log_device_placement(True)
_saved = os.dup(2)
os.dup2(_log.fileno(), 2)
try:
    e = float(atoms.get_potential_energy())
    f = atoms.get_forces()
finally:
    os.dup2(_saved, 2)
    os.close(_saved)
    tf.debugging.set_log_device_placement(False)
_log.seek(0)
gpu_ops, cpu_ops, other = {}, 0, []
for line in _log:
    m = _PLACE.search(line)
    if m:
        op, dev = m.group(2), m.group(3)
    else:
        m = _EXEC.search(line)
        if not m:
            other.append(line)
            continue
        op, dev = m.group(1), m.group(2)
    if op in _SKIP:
        continue
    if dev == "GPU":
        gpu_ops[op] = gpu_ops.get(op, 0) + 1
    else:
        cpu_ops += 1
sys.stderr.write("".join(other))
gpu_plane_events = 0
if _prof_error is None:
    try:
        tf.profiler.experimental.stop()
        import glob
        try:
            from tsl.profiler.protobuf import xplane_pb2
        except ImportError:
            from tensorflow.tsl.profiler.protobuf import xplane_pb2
        for _p in glob.glob(os.path.join(_prof_dir, "**", "*.xplane.pb"), recursive=True):
            _space = xplane_pb2.XSpace()
            with open(_p, "rb") as _fh:
                _space.ParseFromString(_fh.read())
            for _plane in _space.planes:
                if _plane.name.startswith("/device:GPU:"):
                    gpu_plane_events += sum(len(_line.events) for _line in _plane.lines)
    except Exception as _exc:
        _prof_error = repr(_exc)
        gpu_plane_events = 0
import shutil
shutil.rmtree(_prof_dir, ignore_errors=True)
gpu_count = sum(gpu_ops.values()) + gpu_plane_events
gpu_used = bool(_gpus) and gpu_count > 0
import numpy as _np
print(json.dumps({
    "energy_ev": e, "forces_shape": list(f.shape), "forces_finite": bool(_np.isfinite(_np.asarray(f, dtype=float)).all()),
    "gpu_used": gpu_used, "device": DEVICE,
    "witness": {"backend": "tensorflow",
                "method": "log_device_placement compute ops on device:GPU plus TF profiler /device:GPU plane events, "
                          "during E/F forward",
                "tf_gpu_devices": _gpus, "gpu_compute_ops": gpu_count, "cpu_compute_ops": cpu_ops,
                "gpu_op_names": sorted(gpu_ops)[:16], "gpu_plane_events": gpu_plane_events,
                "profiler_error": _prof_error},
}))
'''

# JAX (Nequix): jax.profiler.start_trace/stop_trace around the forward writes a Chrome
# trace. Checked in the nequix env (jax 0.6.2, RTX 4060 Ti): a GPU forward adds a process
# named /device:GPU:0 whose stream thread names list the CUPTI activity kinds seen
# (e.g. "Stream #13(MemcpyH2D,Memset,Compute,MemcpyD2D)"); with CUDA_VISIBLE_DEVICES=""
# there is no GPU process. The export caps the event list, so the per-kernel events can be
# cut, but the process/stream name records come first; a stream whose name includes
# Compute on a GPU process is the execution record counted here. jax.profiler.ProfileData
# is unavailable in that env and no xplane protobuf reader is installed.
_JAX_WITNESS_TAIL = '''
import glob
import gzip
import os
import shutil
import sys
import tempfile
import jax
import jax.profiler

_gpus = [str(d) for d in jax.devices() if "cuda" in str(d).lower() or "gpu" in str(d).lower()]
_prof_dir = tempfile.mkdtemp(prefix="ft_verify_jaxprof_")
_prof_error = None
try:
    jax.profiler.start_trace(_prof_dir)
except Exception as _exc:
    _prof_error = repr(_exc)
e = float(atoms.get_potential_energy())
f = atoms.get_forces()
compute_streams = 0
stream_names = []
if _prof_error is None:
    try:
        jax.profiler.stop_trace()
        for _p in glob.glob(os.path.join(_prof_dir, "**", "*.trace.json.gz"), recursive=True):
            with gzip.open(_p) as _fh:
                _trace = json.load(_fh)
            _gpu_pids, _compute = set(), {}
            for _ev in _trace.get("traceEvents", []):
                if _ev.get("ph") != "M":
                    continue
                _args = _ev.get("args") or {}
                if _ev.get("name") == "process_name" and str(_args.get("name", "")).startswith("/device:GPU:"):
                    _gpu_pids.add(_ev.get("pid"))
                elif _ev.get("name") == "thread_name" and "Compute" in str(_args.get("name", "")):
                    _compute.setdefault(_ev.get("pid"), []).append(str(_args["name"]))
            for _pid, _names in _compute.items():
                if _pid in _gpu_pids:
                    compute_streams += len(_names)
                    stream_names.extend(_names)
    except Exception as _exc:
        _prof_error = repr(_exc)
        compute_streams = 0
shutil.rmtree(_prof_dir, ignore_errors=True)
gpu_used = bool(_gpus) and compute_streams > 0
import numpy as _np
print(json.dumps({
    "energy_ev": e, "forces_shape": list(f.shape), "forces_finite": bool(_np.isfinite(_np.asarray(f, dtype=float)).all()),
    "gpu_used": gpu_used, "device": DEVICE,
    "witness": {"backend": "jax", "method": "jax.profiler trace: Compute streams on /device:GPU processes during E/F forward",
                "jax_gpu_devices": _gpus, "gpu_compute_streams": compute_streams,
                "stream_names": stream_names[:8], "profiler_error": _prof_error},
}))
'''

# Which witness tail each family's backend needs.
_WITNESS_FOR = {"GRACE": _TF_WITNESS_TAIL, "Nequix": _JAX_WITNESS_TAIL}

# One inline script per family: {ckpt} is substituted with the repr()'d
# absolute checkpoint path, {device} with "cuda"/"cpu". Each template binds
# `atoms` (a small Cu-bulk frame) with its calculator attached; the witness
# tail then runs the E/F forward under the backend's execution record and
# prints exactly one JSON line on success.
_LOADER_TEMPLATE = {
    "MACE": '''
import json
from ase.build import bulk
from mace.calculators import MACECalculator
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
atoms.calc = MACECalculator(model_paths=[{ckpt}], device="{device}", default_dtype="float64")
''',
    "SevenNet": '''
import json
from ase.build import bulk
from sevenn.calculator import SevenNetCalculator
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
atoms.calc = SevenNetCalculator({ckpt}, device="{device}"{modal_kwarg})
''',
    # deepmd's DP calculator takes no device argument: deepmd.pt.utils.env
    # picks cuda iff torch sees a GPU and the DEVICE env var is not "cpu"
    # (the --device cpu child env sets both CUDA_VISIBLE_DEVICES="" and
    # DEVICE=cpu, see _child_env).
    "DeePMD": '''
import json
from ase.build import bulk
from deepmd.calculator import DP
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
atoms.calc = DP(model={ckpt})
''',
    # metatrain's `mtt train -o model-ft.pt` exports a metatomic model;
    # MetatomicCalculator(model, device=...) (metatomic-torch 0.1.7
    # ase_calculator.py:63) is the same entry the registry's PET inference
    # line uses. The export is TorchScript -- the dispatch-mode witness still
    # sees its ops (host-probed, see _TORCH_WITNESS_TAIL).
    "PET": '''
import json
from ase.build import bulk
from metatomic.torch.ase_calculator import MetatomicCalculator
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
atoms.calc = MetatomicCalculator({ckpt}, device="{device}")
''',
    # nequip 0.17.1 (NequIP env) and 0.15.0 (Allegro env) both expose
    # NequIPCalculator._from_saved_model(model_path, device=...) which loads
    # a Lightning checkpoint, a .nequip.zip package or a nequip.net ID
    # (installed docstrings). It is the only uncompiled ASE path; the
    # public from_compiled_model needs a nequip-compile step first. The
    # 0.17.1 class lives in nequip.integrations.ase (nequip.ase is a
    # deprecation shim), 0.15.0 only has nequip.ase.
    "NequIP": '''
import json
from ase.build import bulk
try:
    from nequip.integrations.ase import NequIPCalculator
except ImportError:
    from nequip.ase import NequIPCalculator
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
atoms.calc = NequIPCalculator._from_saved_model({ckpt}, device="{device}")
''',
    # mattersim 1.2.1: Potential.from_checkpoint(load_path, device=...,
    # load_training_state=False) reads the best_model.pth the fine-tune
    # driver saves; MatterSimCalculator(potential=..., device=...)
    # (forcefield/potential.py:849, :1240).
    "MatterSim": '''
import json
from ase.build import bulk
from mattersim.forcefield.potential import MatterSimCalculator, Potential
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
potential = Potential.from_checkpoint(load_path={ckpt}, device="{device}", load_training_state=False)
atoms.calc = MatterSimCalculator(potential=potential, device="{device}")
''',
    # tace 0.2.0: TACEAseCalc(model=<.ckpt|.pt|.pth>, device, fidelity_idx,
    # target_property) -> load_tace() (interface/ase/calculator.py:57,
    # lightning/lit_model.py:688); same kwargs as the registry inference
    # line, minus the stress target the demo data does not carry.
    "TACE": '''
import json
from ase.build import bulk
from tace.interface.ase import TACEAseCalc
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
atoms.calc = TACEAseCalc(model={ckpt}, dtype="float32", device="{device}", fidelity_idx=0, target_property=["energy", "forces"])
''',
    # chgnet 0.4.0: Trainer.save() stores {"model": CHGNet.as_dict()}, which
    # CHGNet.from_file(path) rebuilds (model/model.py:681); CHGNetCalculator
    # (model/dynamics.py:56) takes the model + use_device.
    "CHGNet": '''
import json
from ase.build import bulk
from chgnet.model import CHGNet
from chgnet.model.dynamics import CHGNetCalculator
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
model = CHGNet.from_file({ckpt})
atoms.calc = CHGNetCalculator(model=model, use_device="{device}")
''',
    # GRACE is TensorFlow, not torch: gracemaker's final_model is a
    # tf.saved_model DIRECTORY (saved_model.pb + fingerprint.pb +
    # variables/{{variables.index, variables.data-*}} + assets/ from
    # tf.saved_model.save, plus gracemaker's own metadata.yaml next to them;
    # tensorpotential 0.5.3 tpmodel.py:436-453). TPCalculator loads it by
    # directory path (calculator/asecalculator.py:302,319). The witness file
    # handed in is <final_model>/saved_model.pb; its parent is the model.
    "GRACE": '''
import json
import os
from ase.build import bulk
from tensorpotential.calculator import TPCalculator
model_dir = os.path.dirname({ckpt}) if {ckpt}.endswith("saved_model.pb") else {ckpt}
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
atoms.calc = TPCalculator(model_dir)
''',
    # fairchem's fine-tune writes checkpoints/final/inference_ckpt.pt; it loads with
    # load_predict_unit and must be used with the task it was trained on (the registry's
    # inference task_name), fairchem-core docs/core/common_tasks/fine_tuning.md.
    "UMA": '''
import json
from ase.build import bulk
from fairchem.core import FAIRChemCalculator
from fairchem.core.units.mlip_unit import load_predict_unit
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
atoms.calc = FAIRChemCalculator(load_predict_unit({ckpt}, device="{device}"), task_name={task!r})
''',
    # fairchem 1.x checkpoints embed their config; OCPCalculator defaults to cpu=True
    "fairchemv1": '''
import json
from ase.build import bulk
from fairchem.core import OCPCalculator
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
atoms.calc = OCPCalculator(checkpoint_path={ckpt}, cpu={device!r} == "cpu")
''',
    # GGNN checkpoints embed their config; UCalculator is the registry's EquFlash inference entry
    "EquFlash": '''
import json
from ase.build import bulk
from GGNN.common.calculator import UCalculator
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
atoms.calc = UCalculator(checkpoint_path={ckpt}, cpu={device!r} == "cpu")
''',
    # nequix_train writes a JAX checkpoint.nqx, reloaded with the registry's own JAX backend
    # (the torch backend needs e3nn, which the env does not carry). use_kernel needs
    # OpenEquivariance, which the fine-tune does not require.
    "Nequix": '''
import json
from ase.build import bulk
from nequix.calculator import NequixCalculator
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
atoms.calc = NequixCalculator(model_path={ckpt}, backend="jax", use_kernel=False)
''',
    # the fine-tuned checkpoint embeds its config, like the released one the registry loads
    "EquiformerV3": '''
import json
from ase.build import bulk
from fairchem.core import OCPCalculator
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
atoms.calc = OCPCalculator(checkpoint_path={ckpt}, cpu={device!r} == "cpu")
''',
    # finetune.py saves the state_dict of pretrained.<base>; the same loader takes it as
    # weights_path. compile=False keeps the forward visible to the torch witness.
    "ORB": '''
import json
from ase.build import bulk
from orb_models.forcefield import pretrained
from orb_models.forcefield.calculator import ORBCalculator
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
orbff = getattr(pretrained, {task!r})(weights_path={ckpt}, device="{device}", precision="float32-high", compile=False)
atoms.calc = ORBCalculator(orbff, device="{device}")
''',
}
_LOADER_TEMPLATE["DPA4"] = _LOADER_TEMPLATE["DeePMD"]
_LOADER_TEMPLATE["DPA41"] = _LOADER_TEMPLATE["DeePMD"]
_LOADER_TEMPLATE["Allegro"] = _LOADER_TEMPLATE["NequIP"]


def loader_families() -> list[str]:
    """The families whose fine-tuned checkpoint this script can really
    reload. Public so ft_sweep.py can query capability instead of guessing;
    a family outside this set is an implementation gap of THIS script."""
    return sorted(_LOADER_TEMPLATE)


_MODAL_RE = re.compile(r"""modal=['"]([^'"]+)['"]""")
_TASK_RE = re.compile(r"""task_name=['"]([^'"]+)['"]""")


def _extract_task(inference_lines: list[str]) -> str | None:
    """A fine-tuned UMA checkpoint is used with the task it was trained on -- the
    same task_name the registry's inference line carries for that variant."""
    for line in inference_lines:
        m = _TASK_RE.search(line)
        if m:
            return m.group(1)
    return None


def _extract_modal(inference_lines: list[str]) -> str | None:
    """SevenNet multi-fidelity checkpoints (e.g. 7net-mf-ompa) need the same
    `modal=` kwarg at load time that the registry's own `inference` line
    already carries for single-point use (without it,
    SevenNetCalculator raises `modal argument missing` without it)."""
    for line in inference_lines:
        m = _MODAL_RE.search(line)
        if m:
            return m.group(1)
    return None


def witness_tail(model: str) -> str:
    """The unformatted witness code appended after `model`'s loader head.
    Public so tests can run it against a fake `atoms` in a real family env
    (adversarial CPU-forward-plus-CUDA-allocation must come out gpu_used
    false; a CUDA forward true)."""
    return _WITNESS_FOR.get(model, _TORCH_WITNESS_TAIL)


def build_script(model: str, ckpt: str, device: str, modal: str | None = None,
                 task: str | None = None) -> str:
    template = _LOADER_TEMPLATE.get(model)
    if template is None:
        raise SystemExit(
            f"[ft_verify] no checkpoint-loader template for {model!r}; "
            f"supported: {loader_families()}"
        )
    if model == "UMA" and not task:
        raise SystemExit("[ft_verify] a UMA checkpoint needs the task it was fine-tuned for (task_name)")
    if model == "ORB" and not task:
        raise SystemExit("[ft_verify] an ORB checkpoint needs the pretrained loader it was fine-tuned from")
    modal_kwarg = f", modal={modal!r}" if modal else ""
    head = template.format(ckpt=repr(str(Path(ckpt).resolve())), device=device, modal_kwarg=modal_kwarg,
                           task=task)
    return f"DEVICE = {device!r}\n" + head + witness_tail(model)


def _child_env(resolved: dict, device: str) -> dict:
    # The env's toolchain exactly as inference sets it (oh_my_mlip/provider.py
    # env_toolchain): its bin first on PATH (NequIP/SevenNet's OpenEquivariance JIT runs
    # `ninja` from PATH: "Ninja is required to load C++ extensions"), its lib on the
    # loader path (GRACE's TensorFlow finds its cuDNN 8 only there), CUDA headers and
    # compilers. env_run is applied after this, so its overrides (e.g. LD_LIBRARY_PATH="") still win.
    from oh_my_mlip.provider import env_toolchain
    python = os.path.expandvars(resolved.get("python") or "")
    env = env_toolchain(python) if python else dict(os.environ)
    env_lib = os.path.join(os.path.dirname(os.path.dirname(python)), "lib") if python else ""
    if env_lib and os.path.isdir(env_lib):
        # the env's pip CUPTI wheel too, so the TF profiler witness can trace GPU kernels
        cupti = sorted(glob.glob(os.path.join(env_lib, "python3*", "site-packages", "nvidia", "cuda_cupti", "lib")))
        if cupti:   # right after the env lib, as before
            rest = env.get("LD_LIBRARY_PATH", "")
            rest = rest[len(env_lib):].lstrip(os.pathsep) if rest.startswith(env_lib) else rest
            env["LD_LIBRARY_PATH"] = os.pathsep.join([env_lib, *cupti]) + (os.pathsep + rest if rest else "")
    env.update(resolved.get("env_run") or {})
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["DEVICE"] = "cpu"  # deepmd.pt.utils.env honours this literal
    return env


def _last_json_line(stdout: str) -> dict | None:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


# Every loader head builds the same frame: ase.build.bulk("Cu", "fcc", a=3.61,
# cubic=True) -- 4 atoms -- so the forces the witness reports must be [4, 3].
N_ATOMS = 4

# The count the witness tail must have recorded on the GPU for gpu_used to be
# true -- the verdict re-derives gpu_used from it instead of trusting the flag.
_GPU_COUNT_KEY = {"torch": "cuda_compute_ops", "tensorflow": "gpu_compute_ops", "jax": "gpu_compute_streams"}


def judge(witness: dict, device: str) -> str:
    """Reason a witness JSON line fails, or "" when it passes: finite energy,
    finite [N_ATOMS, 3] forces, and -- on cuda -- a backend execution record
    whose GPU compute-op count is > 0 and agrees with the gpu_used flag."""
    energy = witness.get("energy_ev")
    if not (isinstance(energy, (int, float)) and not isinstance(energy, bool) and math.isfinite(energy)):
        return "non_finite_energy"
    if witness.get("forces_shape") != [N_ATOMS, 3]:
        return "bad_forces_shape"
    if witness.get("forces_finite") is not True:
        return "non_finite_forces"
    record = witness.get("witness")
    if not isinstance(record, dict) or record.get("backend") not in _GPU_COUNT_KEY:
        return "witness_record_missing"
    count = record.get(_GPU_COUNT_KEY[record["backend"]])
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        return "witness_record_missing"
    gpu_used = witness.get("gpu_used")
    if gpu_used is not (count > 0):
        # the flag and the raw count disagree: a hand-edited or stubbed line
        return "witness_inconsistent"
    if device == "cuda" and not gpu_used:
        # no compute op of the E/F forward was recorded on the GPU -- a CPU
        # forward with GPU memory merely allocated lands here on purpose.
        return "gpu_not_used"
    return ""


def verify(model: str, ckpt: str, device: str = "cpu", version: str | None = None) -> dict:
    """`model` may be a family or a version name; `version` pins the exact
    variant (M3: a family name alone resolves the family DEFAULT, whose
    inference line -- e.g. SevenNet's modal='mpa' -- may not be the one the
    checkpoint was fine-tuned from)."""
    resolved = reg.resolve(model, version)
    family = resolved["model"]
    modal = _extract_modal(resolved.get("inference") or []) if family == "SevenNet" else None
    task = _extract_task(resolved.get("inference") or []) if family == "UMA" else None
    if family == "ORB":   # the pretrained loader the checkpoint was fine-tuned from
        task = next((m.group(1) for line in resolved.get("inference") or []
                     if (m := re.search(r"pretrained\.(\w+)\(", line))), None)
    script = build_script(family, ckpt, device, modal, task)
    proc = subprocess.run(
        [resolved["python"], "-c", script],
        capture_output=True, text=True, env=_child_env(resolved, device),
    )
    base = {"pass": False, "model": family, "version": resolved.get("version"),
            "modal": modal, "ckpt": str(ckpt), "device": device}
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-20:])
        return {**base, "reason": tail or f"exit {proc.returncode}"}

    witness = _last_json_line(proc.stdout)
    if witness is None:
        return {**base, "reason": "witness_json_missing"}

    reason = judge(witness, device)
    return {
        **base,
        "pass": reason == "",
        "energy_ev": witness.get("energy_ev"),
        "forces_shape": witness.get("forces_shape"),
        "forces_finite": witness.get("forces_finite"),
        "gpu_used": witness.get("gpu_used"),
        "witness": witness.get("witness"),
        "reason": reason,
    }


# Held-out evaluation (ft_campaign.py): the same family loader (or, with no
# checkpoint, the registry's own calculator lines = zero-shot), then every frame
# of an extxyz-like file: energy MAE per atom and force MAE against the
# reference values stored in the file, and the wall time per frame.
_EVAL_TAIL = """
import json as _json, time as _time
import numpy as _np
from ase.io import read as _read
_frames = _read({eval_file!r}, ":")
_e_err, _f_err, _n_atoms, _t = [], [], 0, 0.0
for _i, _at in enumerate(_frames):
    _ref_e = float(_at.get_potential_energy()); _ref_f = _np.asarray(_at.get_forces())
    _at.calc = calc
    _t0 = _time.perf_counter()
    _e = float(_at.get_potential_energy()); _f = _np.asarray(_at.get_forces())
    if _i > 0:  # the first frame carries compile / warm-up time
        _t += _time.perf_counter() - _t0
    _e_err.append(abs(_e - _ref_e) / len(_at)); _f_err.append(_np.abs(_f - _ref_f).ravel())
    _n_atoms += len(_at)
print(_json.dumps({{"n_frames": len(_frames), "n_atoms": _n_atoms,
                   "energy_mae_mev_per_atom": 1000.0 * float(_np.mean(_e_err)),
                   "force_mae_mev_per_a": 1000.0 * float(_np.mean(_np.concatenate(_f_err))),
                   "seconds_per_frame": _t / max(1, len(_frames) - 1)}}))
"""


def evaluate(model: str, ckpt: str | None, eval_file: str, device: str = "cuda",
             version: str | None = None) -> dict:
    """Held-out E/F MAE of a fine-tuned checkpoint (`ckpt`) or, with ckpt None,
    of the pretrained model as the registry builds it (zero-shot)."""
    resolved = reg.resolve(model, version)
    family = resolved["model"]
    tail = _EVAL_TAIL.format(eval_file=str(Path(eval_file).resolve()))
    if ckpt:
        modal = _extract_modal(resolved.get("inference") or []) if family == "SevenNet" else None
        task = _extract_task(resolved.get("inference") or []) if family == "UMA" else None
        if family == "ORB":
            task = next((m.group(1) for line in resolved.get("inference") or []
                         if (m := re.search(r"pretrained\.(\w+)\(", line))), None)
        head = build_script(family, ckpt, device, modal, task).split(witness_tail(family))[0]
        script = head + "\ncalc = atoms.calc\n" + tail
    else:
        lines = list(resolved.get("imports") or []) + list(resolved.get("inference") or [])
        if device == "cpu":
            lines = [re.sub(r"device\s*=\s*(['\"])cuda(:\d+)?\1", "device='cpu'", ln) for ln in lines]
        script = "\n".join(lines) + "\n" + tail
    proc = subprocess.run([os.path.expandvars(resolved["python"]), "-c", script],
                          capture_output=True, text=True, env=_child_env(resolved, device))
    base = {"model": family, "version": resolved.get("version"), "ckpt": ckpt, "device": device,
            "eval_file": str(eval_file)}
    result = _last_json_line(proc.stdout) if proc.returncode == 0 else None
    if result is None:
        tail_err = "\n".join(proc.stderr.strip().splitlines()[-10:])
        return {**base, "ok": False, "reason": tail_err or f"exit {proc.returncode}"}
    return {**base, "ok": True, **result}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ckpt", nargs="?", default=None, help="path to the fine-tuned checkpoint")
    ap.add_argument("--model", default=None, help="framework/version key from models.json")
    ap.add_argument("--version", default=None,
                    help="exact variant the checkpoint was fine-tuned from (a bare family "
                         "name in --model resolves that family's default version)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--eval", default=None, metavar="FILE",
                    help="held-out frames (extxyz with reference energy/forces): print E/F MAE; "
                         "without a checkpoint, of the pretrained model (zero-shot)")
    ap.add_argument("--list-loaders", action="store_true",
                    help="print the families this script can reload and exit")
    args = ap.parse_args()

    if args.list_loaders:
        payload = {"loaders": loader_families(), "source": "ft_verify._LOADER_TEMPLATE"}
        if args.json:
            print(json.dumps(payload))
        else:
            print(" ".join(payload["loaders"]))
        return 0

    if args.eval:
        if not args.model:
            ap.error("--eval needs --model (and a checkpoint, unless it is zero-shot)")
        result = evaluate(args.model, args.ckpt, args.eval, args.device, args.version)
        print(json.dumps(result))
        return 0 if result["ok"] else 1

    if not args.ckpt or not args.model:
        ap.error("ckpt and --model are required unless --list-loaders is given")

    try:
        verdict = verify(args.model, args.ckpt, args.device, args.version)
    except reg.RegistryError as exc:
        print(f"[ft_verify] {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(verdict))
    else:
        state = "PASS" if verdict["pass"] else "FAIL"
        print(f"{state} model={verdict['model']}/{verdict['version']} device={verdict['device']} "
              f"gpu_used={verdict.get('gpu_used')} energy={verdict.get('energy_ev')} "
              f"reason={verdict.get('reason') or '-'}")
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
