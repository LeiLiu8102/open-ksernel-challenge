"""H110: upper bound of glue folding at T<=32 (H100): layer time with the pre-expert norm, the attention boundary,
the ffn boundary (each replaced by a kernel-free passthrough: wrong numerics, timing only) removed, alone and together.
    OKC_WS=decode-h110 tools/h100/run.sh --lock python muse_decode_layer/dev/h110_glue_ablate.py"""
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
state = sub.prepare(ref.generate_weights(ref.WEIGHTS_SEED))
flush = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
orig = {"norm": sub._pre_expert_norm, "attn": state["attn_boundary"], "ffn": sub._ffn_boundary}


def attn_pass(stream, attn_output, branch_dtype=None, router_dtype=None):
    return attn_output, stream, (stream if router_dtype is not None else None)


def ffn_pass(stream, ffn_out, tokens, st):
    return (ffn_out if ffn_out.shape[1] == 8192 else stream.to(torch.bfloat16)), stream


def setv(v):
    sub._pre_expert_norm = (lambda x, st: x) if "norm" in v else orig["norm"]
    state["attn_boundary"] = attn_pass if "attn" in v else orig["attn"]
    sub._ffn_boundary = ffn_pass if "ffn" in v else orig["ffn"]


def graph_of(data):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        sub.kernel_fn(data, state); sub.kernel_fn(data, state)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        sub.kernel_fn(data, state)
    return g


V = [(), ("norm",), ("attn",), ("ffn",), ("norm", "attn", "ffn")]
for name, b, L, layer in (("d1s", 1, 1, "sliding"), ("v1s", 1, 8, "sliding"), ("d16s", 16, 1, "sliding"),
                          ("d32s", 32, 1, "sliding")):
    data = ref.generate_input(batch=b, ctx=80000, layer=layer, page=1, dist="soft", q_len=L,
                              spread="agentic" if b > 1 else "fixed", seed=11)
    gs = []
    for v in V:
        setv(v)
        gs.append(graph_of(data))
    setv(())
    ts = [[] for _ in V]
    for _ in range(20):
        for i, g in enumerate(gs):
            flush.zero_()
            a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); e.record()
            torch.cuda.synchronize()
            ts[i].append(1000 * a.elapsed_time(e))
    m0 = statistics.median(ts[0])
    print(f"{name}: prod {m0:.1f} | " + " | ".join(
        f"-{'+'.join(v)} {statistics.median(ts[i]) - m0:+.1f}us" for i, v in enumerate(V) if v), flush=True)
    del data, gs
