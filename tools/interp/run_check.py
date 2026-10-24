"""Correctness check of an okc submission on CPU, with Triton kernels run by the interpreter.

Usage (from the repo root, inside the okc-interp image; see run.sh):
    python tools/interp/run_check.py <problem_dir> [--file submission.py] --case 'm=1,layer=qkv_gate' [--case ...]

Each --case is passed to reference.generate_input as keyword arguments (numbers parsed as ints/floats).
The submission's prepare() and kernel_fn() run on CPU tensors; the reference's check_implementation
judges the output. This catches indexing, masking, layout and reduction-logic bugs. It cannot catch
GPU-only problems (races and memory ordering, shared-memory limits, compiler errors) and says nothing
about speed.
"""

import argparse
import importlib.util
import inspect
import os
import sys
import time
import types

os.environ.setdefault("TRITON_INTERPRET", "1")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


class _AutoStub(types.ModuleType):
    """A module whose missing attributes are stubs that raise when called (or used as modules)."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        full = f"{self.__name__}.{name}"

        def missing(*args, **kwargs):
            raise NotImplementedError(f"{full} is a GPU-only stub in the interpreter harness")

        missing.__name__ = name
        return missing


class _StubFinder:
    """Serve GPU-only packages (sglang, sgl_kernel, flashinfer, ...) as auto-stubs."""

    PREFIXES = ("sglang", "sgl_kernel", "flashinfer", "deep_gemm", "flash_attn", "vllm", "quack", "tilelang")

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self.PREFIXES:
            return importlib.util.spec_from_loader(name, self)
        return None

    def create_module(self, spec):
        module = _AutoStub(spec.name)
        module.__path__ = []
        return module

    def exec_module(self, module):
        if module.__name__ == "sgl_kernel.flash_attn":
            # FA3's tile schedule is optional metadata; kernels that don't use FA3 ignore it.
            module.get_scheduler_metadata = lambda *a, **k: None
        if module.__name__ == "sglang.srt.layers.quantization.unquant":
            module._bf16_gemm_dispatch_impl = lambda x, w, bias=None: F.linear(x, w, bias)


def _patch_interpreter_bf16_dot():
    """Triton 3.8's interpreter stores bf16 as raw uint16 bits and np.matmul's them as integers in
    tl.dot (it only widens 8-bit floats). Widen bf16 operands to fp32 first, as tensor cores do."""
    import numpy as np
    import triton.language as tl
    from triton.runtime import interpreter

    original = interpreter.InterpreterBuilder.create_dot

    def create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        def widen(t):
            if t.dtype.scalar == tl.bfloat16:
                data = interpreter._convert_float(t.data, tl.bfloat16, tl.float32, None).view(np.float32)
                return interpreter.TensorHandle(data, tl.float32)
            return t
        return original(self, widen(a), widen(b), d, input_precision, max_num_imprecise_acc)

    interpreter.InterpreterBuilder.create_dot = create_dot


def _patch_interpreter_fp8_rounding():
    """Triton 3.8's interpreter casts to FP8 by truncating the mantissa (rounding_mode None);
    the GPU rounds to nearest even. Round FP32/FP16/BF16 -> FP8 casts with torch instead."""
    import numpy as np
    import triton.language as tl
    from triton.runtime import interpreter

    original = interpreter.InterpreterBuilder.create_fp_to_fp
    targets = {"fp8e4nv": torch.float8_e4m3fn, "fp8e5": torch.float8_e5m2}

    def create_fp_to_fp(self, src, dst_type, rounding_mode):
        dst, srcd = dst_type.scalar, src.dtype.scalar
        if str(dst) in targets and srcd in (tl.float32, tl.float16, tl.bfloat16) and \
                rounding_mode in (None, _rtne()):
            x = src.data
            if srcd == tl.bfloat16:
                t = torch.from_numpy(np.ascontiguousarray(x).view(np.int16)).view(torch.bfloat16)
            else:
                t = torch.from_numpy(np.ascontiguousarray(x))
            out = t.to(targets[str(dst)]).view(torch.uint8).numpy()
            return interpreter.TensorHandle(out.view(interpreter._get_np_dtype(dst_type)).reshape(x.shape), dst)
        return original(self, src, dst_type, rounding_mode)

    def _rtne():
        try:
            return interpreter._ir.ROUNDING_MODE.RTNE
        except AttributeError:
            return None

    interpreter.InterpreterBuilder.create_fp_to_fp = create_fp_to_fp


def _patch_cuda():
    """Let CUDA-only calls in prepare()/kernel_fn run harmlessly on CPU."""
    torch.cuda.synchronize = lambda *a, **k: None
    torch.cuda.is_available = lambda: False


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _parse_case(text):
    case = {}
    for item in text.split(","):
        key, value = item.split("=", 1)
        for cast in (int, float):
            try:
                value = cast(value)
                break
            except ValueError:
                pass
        case[key.strip()] = value
    return case


def _call(fn, *args, **kwargs):
    """Call fn, passing device='cpu' if it accepts a device argument."""
    if "device" in inspect.signature(fn).parameters:
        kwargs["device"] = "cpu"
    return fn(*args, **kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("problem_dir")
    parser.add_argument("--file", default="submission.py")
    parser.add_argument("--case", action="append", default=[], help="generate_input kwargs, e.g. 'm=1,layer=o'")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    sys.meta_path.insert(0, _StubFinder())
    _patch_cuda()
    _patch_interpreter_bf16_dot()
    _patch_interpreter_fp8_rounding()
    problem = os.path.abspath(args.problem_dir)
    sys.path.insert(0, problem)  # reference.py imports checks.py from beside it
    reference = _load(os.path.join(problem, "reference.py"), "reference")
    submission = _load(os.path.join(problem, args.file), "submission")

    t0 = time.time()
    state = None
    if hasattr(reference, "generate_weights"):
        seed = getattr(reference, "WEIGHTS_SEED", args.seed)
        weights = _call(reference.generate_weights, seed)
        state = submission.prepare(weights) if hasattr(submission, "prepare") else None
    else:
        weights = None
    print(f"prepare: {time.time() - t0:.1f}s", flush=True)

    failures = 0
    for i, text in enumerate(args.case):
        case = _parse_case(text)
        data = _call(reference.generate_input, seed=args.seed + i, **case)
        t1 = time.time()
        out = submission.kernel_fn(data, state) if state is not None or weights is not None else submission.kernel_fn(data)
        if hasattr(reference, "collect"):  # problems that check raw bytes (output + cache entries)
            out = reference.collect(data, out)
        if weights is not None:
            ok, msg = reference.check_implementation(data, out, weights)
        else:
            ok, msg = reference.check_implementation(data, out)
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'} {text} ({time.time() - t1:.1f}s): {msg}", flush=True)
    print(f"{len(args.case) - failures}/{len(args.case)} passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
