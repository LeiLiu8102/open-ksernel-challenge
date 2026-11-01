"""H74c follow-up: paired in-layer A/B of the T=1 MoE plan (mf113 vs mf114 + geo (8, 2)) on decode-1 / verify-1 shapes,
local_start chosen so the token has exactly 2 local experts, two router seeds, cold L2, CUDA graph, alternating.
    OKC_WS=decode-d19 tools/h100/run.sh --lock python muse_decode_layer/dev/h74_ab.py"""
import importlib.util
import statistics
import sys

import torch

sys.path.insert(0, "muse_decode_layer")
spec = importlib.util.spec_from_file_location("submission", "muse_decode_layer/submission.py")
sub = importlib.util.module_from_spec(spec)
sys.modules["submission"] = sub
spec.loader.exec_module(sub)
ref = importlib.util.spec_from_file_location("reference", "muse_decode_layer/reference.py")
refm = importlib.util.module_from_spec(ref)
sys.modules["reference"] = refm
ref.loader.exec_module(refm)
dev = "cuda"
weights = refm.generate_weights(getattr(refm, "WEIGHTS_SEED", 5151))
state = sub.prepare(weights)
OLD = {"m": ("mf", 1, 1, 3)}
NEW = dict(sub.HARD["mw_plans"][1])
flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)


def graph_of(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def t(g):
    flush.zero_()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); g.replay(); b.record()
    torch.cuda.synchronize()
    return 1000 * a.elapsed_time(b)


for seed in (1, 2):
    for batch, q_len, sliding in ((1, 1, True), (1, 1, False)):
        gen = torch.Generator(device=dev).manual_seed(seed)
        data = sub._gen_layer_data(batch, q_len, sliding, gen, dev)
        ids = sub.kernel_fn(data, state)[2].flatten().tolist()
        e = sorted(ids)
        start = next((s0 for s0 in range(0, 225) if sum(s0 <= v < s0 + 32 for v in e) == 2), 0)
        data["local_start"] = torch.tensor([start], dtype=torch.int32, device=dev)
        gs = {}
        for lab, plan in (("old", OLD), ("new", NEW)):
            state["cuda_plans"][1] = plan
            gs[lab] = graph_of(lambda: sub.kernel_fn(data, state))
        res = {"old": [], "new": []}
        for _ in range(40):
            for lab in ("old", "new"):
                res[lab].append(t(gs[lab]))
        d = [n - o for n, o in zip(res["new"], res["old"])]
        print(f"seed {seed} B{batch} L{q_len} {'sl' if sliding else 'full'} local_start {start}: "
              f"old {statistics.median(res['old']):.1f} new {statistics.median(res['new']):.1f} "
              f"paired median {statistics.median(d):+.2f} us", flush=True)
state["cuda_plans"][1] = NEW
