"""H95: attention fixed cost vs streaming rate per scored shape (H100). Production `at` kernels with their plans,
context truncated to S tokens (seq_lens clamped) so time(S) = fixed + KV(S) / rate; cold L2, CUDA graph.
    OKC_WS=decode-h95 tools/h100/run.sh --lock python muse_decode_layer/dev/h95_attn_fixed.py"""
import importlib.util
import statistics
import sys

import torch

sys.path.insert(0, "muse_decode_layer")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


ref = load("muse_decode_layer/reference.py", "reference")
sub = load("muse_decode_layer/submission.py", "submission")
flush = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")


def bench(fn, reps=30):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(reps):
        flush.zero_()
        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); e.record()
        torch.cuda.synchronize()
        ts.append(1000 * a.elapsed_time(e))
    return statistics.median(ts)


empty = bench(lambda: torch.cuda._sleep(0))
SHAPES = [("d1s", 1, 1, "sliding"), ("d1f", 1, 1, "full"), ("v1s", 1, 8, "sliding"), ("v1f", 1, 8, "full"),
          ("d16f", 16, 1, "full"), ("v16f", 16, 8, "full"), ("v32f", 32, 8, "full")]
for name, b, L, layer in SHAPES:
    case = dict(batch=b, ctx=80000, layer=layer, page=1, dist="soft", q_len=L, spread="agentic" if b > 1 else "fixed")
    data = ref.generate_input(**case, seed=7)
    cfg = data["config"]
    qkv = (torch.randn((b, L, 2304), device="cuda") * 2).to(torch.bfloat16)
    choice = sub.AT_PLANS.get(sub._at_plan_key(cfg))
    full_len = data["seq_lens"].clone()
    cells = []
    for S in (16, 512, 2048, 8192, 32768, None):
        d = dict(data, qkv=qkv)
        d["seq_lens"] = full_len if S is None else torch.clamp(full_len, max=S)
        if S is not None and cfg["window"] and S > 2048:
            continue
        span = d["seq_lens"].clamp(max=cfg["window"]) if cfg["window"] else d["seq_lens"]
        kv = float(span.sum()) * 256
        us = bench(lambda d=d: sub._at_run(d, choice)) - empty
        cells.append(f"S{'full' if S is None else S}: {us:.1f}us KV {kv / 1e6:.1f}MB")
    print(f"{name} plan {choice} | " + " | ".join(cells), flush=True)
    if choice and choice[0] == "v3" and "--splits" in sys.argv:
        cells = []
        for sp in (1, 4, 16, 64, 128, 256):
            pl = ("v3", (choice[1][0], sp) + tuple(choice[1][2:]))
            for S in (16, None):
                d = dict(data, qkv=qkv)
                d["seq_lens"] = full_len if S is None else torch.clamp(full_len, max=S)
                us = bench(lambda d=d, pl=pl: sub._at_run(d, pl)) - empty
                cells.append(f"sp{sp} S{'full' if S is None else S} {us:.1f}")
        print(f"{name} splits | " + " | ".join(cells), flush=True)
    del data
    torch.cuda.empty_cache()
