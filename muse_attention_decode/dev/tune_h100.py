"""Dev tool (not a submission): time kernel plans on the rented H100 with judge-like inputs.

    tools/h100/run.sh flock /tmp/okc_gpu.lock python muse_attention_decode/tune_h100.py [--file x.py] \
        [--shapes dec1s,ver32f,...] [--grid default|wide] [--choices "v2:(...)" ...]

Cold-L2 CUDA-graph replays (overhead subtracted), median of reps. Prints one line per choice.
"""

import argparse
import importlib.util
import itertools
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


SHAPES = {}
for L, lname in ((1, "dec"), (8, "ver")):
    for B in (1, 16, 32):
        for layer in ("sliding", "full"):
            SHAPES[f"{lname}{B}{layer[0]}"] = dict(
                batch=B, ctx=80000, heads="tp8", layer=layer, page=1, q_len=L,
                spread="fixed" if B == 1 else "agentic", dist="soft" if layer == "sliding" else "coherent")


class Timer:
    def __init__(self):
        l2 = torch.cuda.get_device_properties(0).L2_cache_size
        self.flush = torch.ones(max(4 * l2, 256 << 20) // 4, dtype=torch.int32, device="cuda")
        self.out = torch.empty((), dtype=torch.int64, device="cuda")
        tiny = torch.zeros(1, device="cuda")
        one = self.graph(lambda: tiny.add_(1))
        two = self.graph(lambda: (tiny.add_(1), tiny.add_(1)))
        self.overhead = 2 * statistics.median(self.replays(one, 50)) - statistics.median(self.replays(two, 50))

    def graph(self, fn):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
            fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        return g

    def replays(self, g, reps):
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
        for a, b in ev:
            torch.sum(self.flush, 0, out=self.out)
            a.record()
            g.replay()
            b.record()
        torch.cuda.synchronize()
        return [1000 * a.elapsed_time(b) for a, b in ev]

    def time(self, fn, reps=30):
        g = self.graph(fn)
        t = statistics.median(self.replays(g, reps)) - self.overhead
        del g
        return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="submission.py")
    ap.add_argument("--shapes", default=",".join(SHAPES))
    ap.add_argument("--choices", nargs="*", default=None, help="kind:plan tuples, e.g. 'v2:(8,64,8,2,False,0)'")
    ap.add_argument("--grid", default="default")
    ap.add_argument("--check", action="store_true", help="validate the best choice with check_implementation")
    ap.add_argument("--baseline", action="store_true")
    args = ap.parse_args()
    ref = _load(os.path.join(HERE, "reference.py"), "reference")
    sub = _load(os.path.join(HERE, args.file), "submission")
    base = _load(os.path.join(HERE, "baseline.py"), "baseline") if args.baseline else None
    timer = Timer()
    t0 = time.time()
    for name in args.shapes.split(","):
        case = SHAPES[name]
        data = ref.generate_input(**case, seed=11)
        cfg = data["config"]
        res = []
        if base is not None:
            res.append((timer.time(lambda: base.kernel_fn(data)), ("sglang", None)))

        def run(chs):
            for ch in chs:
                if any(c == ch for _, c in res):
                    continue
                try:
                    res.append((timer.time(lambda: sub._run(data, ch)), ch))
                except Exception as e:  # noqa
                    print(f"{name} {ch} EXC {type(e).__name__}: {str(e)[:160]}", flush=True)
            res.sort(key=lambda r: r[0])

        if args.choices:
            run([(c.split(":")[0], eval(c.split(":", 1)[1])) for c in args.choices])
        else:
            L, sliding, B = cfg["q_len"], bool(cfg["window"]), cfg["batch"]
            nw = 4 if L == 1 else 8
            ph1 = []
            for hpc in (1, 2):
                groups = B * 2 // hpc
                targets = (32, 64, 128, 256) if sliding else (128, 256, 384, 512)
                cap = 64 if sliding else 256
                for sp in sorted({max(1, min(cap, t // groups)) for t in targets}):
                    for bn in ((32, 64, 128) if sliding else (64, 128)):
                        if sliding and sp * bn > 4096:
                            continue
                        ph1.append(("v3", (hpc, sp, bn, nw, 3, False, 0)))
            run(ph1)
            best = next(c for _, c in res if c[0] == "v3")[1]
            hpc, sp, bn, w, st, f8, nm = best
            run([("v3", (hpc, sp, bn, 12 - w, st, f8, nm)), ("v3", (hpc, sp, bn, w, 2, f8, nm)),
                 ("v3", (hpc, sp, bn, w, 4, f8, nm)), ("v3", (hpc, sp, bn, w, st, True, nm))])
            best = next(c for _, c in res if c[0] == "v3")[1]
            hpc, sp, bn, w, st, f8, nm = best
            tr = hpc * L * 8
            n_auto = sub._merge_split(tr, sp, 0)[0]
            if sp > 1:
                run([("v3", (hpc, sp, bn, w, st, f8, max(1, n_auto // 4))),
                     ("v3", (hpc, sp, bn, w, st, f8, n_auto * 4))])
        line = " ".join(f"{t:.1f}:{c[1]}" for t, c in res[:6])
        if base is None:
            pass
        msg = ""
        if args.check and res:
            best = next(c for _, c in res if c[0] != "sglang")
            ok, msg = ref.check_implementation(data, ref.collect(data, sub._run(data, best)))
            msg = f" | check {'ok' if ok else 'FAIL'} {msg[:60]}"
        print(f"{name}: {line}{msg}", flush=True)
        del data
        torch.cuda.empty_cache()
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
