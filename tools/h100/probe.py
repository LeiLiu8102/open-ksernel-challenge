"""Reusable probe plumbing. GPU packages are imported only by GPU operations.

Use under run.sh --lock. See PROBES.md for the experiment and gate semantics.
Existing bench.Timer remains the timing implementation and is not modified.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import uuid

from probe_events import emit


class InvalidProbe(RuntimeError):
    """This execution cannot provide trustworthy performance evidence."""


def json_values(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: json_values(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_values(v) for v in value]
    return value


def paired_samples(timer, candidate, control):
    """Reuse Timer's graphs/flush/overhead; retain alternating raw pairs."""
    graphs = (timer._graph(candidate), timer._graph(control))
    values = ([], [])
    for i in range(timer.reps):
        for index in ((0, 1) if i % 2 == 0 else (1, 0)):
            values[index].append(timer._replays(graphs[index], 1)[0] - timer.overhead)
    ours, base = values
    if not ours or not all(math.isfinite(x) for x in ours + base):
        raise InvalidProbe("empty or non-finite timing samples")
    deltas = [a - b for a, b in zip(ours, base)]
    # Preserve non-positive net samples rather than silently clamping ratios.
    ratios_valid = all(x > 0 for x in ours + base)
    return {
        "candidate_us": statistics.median(ours),
        "control_us": statistics.median(base),
        "delta_us": statistics.median(deltas),
        "speedup": statistics.median([b / a for a, b in zip(ours, base)]) if ratios_valid else None,
        "ratio_valid": ratios_valid,
        "candidate_samples_us": ours,
        "control_samples_us": base,
        "delta_samples_us": deltas,
        "reps": timer.reps,
        "overhead_us": timer.overhead,
    }


class Probe:
    def __init__(self, experiment, script, *, output=None):
        self.run_id = os.environ.get("OKC_RUN_ID") or "probe-" + uuid.uuid4().hex
        self.output = Path(output or f"h100_out/runs/{self.run_id}/result.json")
        self.result = {
            "schema": 1,
            "run_id": self.run_id,
            "experiment": experiment,
            "script_sha256": hashlib.sha256(Path(script).read_bytes()).hexdigest(),
            "checks": [], "resources": {}, "timings": {}, "events": [],
            "outcome": "incomplete",
        }

    def save(self):
        self.output.parent.mkdir(parents=True, exist_ok=True)
        temp = self.output.with_suffix(".tmp")
        temp.write_text(json.dumps(json_values(self.result), indent=2, sort_keys=True, allow_nan=False) + "\n")
        temp.replace(self.output)

    def event(self, stage, **details):
        self.result["events"].append(emit(stage, run_id=self.run_id, **details))
        self.save()

    @contextlib.contextmanager
    def phase(self, stage):
        self.event(stage)
        yield

    def __enter__(self):
        self.event("preparing")
        return self

    def __exit__(self, kind, error, traceback):
        if error is not None:
            self.result["outcome"] = "invalid_probe" if isinstance(error, InvalidProbe) else "execution_error"
            self.result["error"] = {"type": kind.__name__, "message": str(error)}
        elif self.result["outcome"] == "incomplete":
            self.result["outcome"] = "diagnostic_complete"
        self.event("probe_finished", outcome=self.result["outcome"])
        return False

    def check(self, name, passed, *, kind="validity", observed=None, reason=""):
        if kind not in {"validity", "diagnostic", "promotion"}:
            raise ValueError("check kind must be validity, diagnostic or promotion")
        self.result["checks"].append({
            "name": name, "passed": bool(passed), "kind": kind,
            "observed": observed, "reason": reason,
        })
        if not passed and kind == "validity":
            self.result["outcome"] = "invalid_probe"
        self.save()
        if not passed and kind == "validity":
            raise InvalidProbe(f"{name}: {reason}")
        return bool(passed)

    def conclude(self, outcome, reason):
        if outcome not in {"diagnostic_complete", "implementation_failed", "promising", "promotion_ready"}:
            raise ValueError("unsupported outcome")
        if any(not c["passed"] for c in self.result["checks"] if c["kind"] == "validity"):
            raise InvalidProbe("cannot conclude from failed validity checks")
        if outcome == "promotion_ready":
            gates = [c for c in self.result["checks"] if c["kind"] == "promotion"]
            if not gates or not all(c["passed"] for c in gates):
                raise ValueError("promotion_ready requires passing promotion checks")
        self.result.update(outcome=outcome, conclusion=reason)
        self.save()

    def compile(self, source, **kwargs):
        with self.phase("compiling"):
            import cupy as cp
            module = cp.RawModule(code=source, **kwargs)
            module.compile()  # force NVRTC now, rather than at the first timed launch
            return module

    @staticmethod
    def launch(kernel, grid, block, args, *, shared_mem=0):
        import cupy as cp
        import torch
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
        kernel(grid, block, args, shared_mem=shared_mem, stream=stream)

    def resources(self, name, kernel, *, threads, dynamic_shared=0):
        import cupy as cp
        import torch
        pointer = next((getattr(obj, "ptr", None) for obj in (kernel, getattr(kernel, "kernel", None))
                        if getattr(obj, "ptr", None) is not None), None)
        if pointer is None:
            raise InvalidProbe("no CUfunction pointer for occupancy query")
        if dynamic_shared > kernel.max_dynamic_shared_size_bytes:
            kernel.max_dynamic_shared_size_bytes = dynamic_shared
        occupancy = cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
            int(pointer), threads, dynamic_shared)
        record = {
            "registers": kernel.num_regs, "local_bytes": kernel.local_size_bytes,
            "static_shared_bytes": kernel.shared_size_bytes,
            "dynamic_shared_bytes": dynamic_shared,
            "ctas_per_sm": occupancy,
            "block_capacity": occupancy * torch.cuda.get_device_properties(0).multi_processor_count,
        }
        self.result["resources"][name] = record
        self.save()
        return record  # cluster-aware occupancy remains a problem-specific check

    def paired(self, name, candidate, control, *, reps, timer=None):
        if any(not c["passed"] for c in self.result["checks"] if c["kind"] == "validity"):
            raise InvalidProbe("failed validity checks prohibit timing, even if the earlier exception was caught")
        if reps < 1:
            raise ValueError("reps must be positive")
        with self.phase("benchmarking"):
            if timer is None:
                from bench import Timer
                timer = Timer(reps)
            elif timer.reps != reps:
                raise ValueError("timer reps differ from requested reps")
            result = paired_samples(timer, candidate, control)
            self.result["timings"][name] = result
            self.save()
            return result


if __name__ == "__main__":
    sys.exit("Import Probe from a problem script; examples are in tools/h100/PROBES.md")
