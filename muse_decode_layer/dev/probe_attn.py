"""Attention-path probe on the H100 for scored decode shapes: FA3 path, fused (muse_attention_decode),
bd at several (splits, BN, warps, stages). Inputs from reference.generate_input. CUDA graph, cold L2.
    tools/h100/run.sh flock /tmp/okc_gpu.lock python muse_decode_layer/dev/probe_attn.py [shape ...]"""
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
flush = torch.ones(64 << 20, dtype=torch.int32, device="cuda")
fo = torch.empty((), dtype=torch.int64, device="cuda")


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
        torch.sum(flush, 0, out=fo)
        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); e.record()
        torch.cuda.synchronize()
        ts.append(1000 * a.elapsed_time(e))
    return statistics.median(ts)


empty = bench(lambda: flush[:1].add_(0))
dev = "cuda"
inv_freq = 1.0 / (sub.ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=dev) / 64))
freqs = torch.outer(torch.arange(1 << 21, dtype=torch.float, device=dev), inv_freq)
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate  # noqa: E402
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm  # noqa: E402
from sglang.srt.layers.muse_spark_layers import MuseSpark1xRMSNorm  # noqa: E402
state = {"cos_sin": torch.cat((freqs.cos(), freqs.sin()), -1).contiguous(), "inv_freq": inv_freq,
         "bd_counters": torch.zeros(4096, dtype=torch.int32, device=dev),
         "attn_counters": torch.zeros(1 << 16, dtype=torch.int32, device=dev), "use_qk_triton": True,
         "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=1e-5, has_weight=False), True, 64),
         "qk_norm": FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=1e-5)}
del freqs
shapes = sys.argv[1:] or ["d16f", "d32f"]
plans = {"d1f": [(64, 64, 4, 4, True), (128, 64, 4, 4, True), (256, 64, 4, 4, True), (128, 128, 4, 3, True)],
         "d16f": [(24, 64, 4, 3), (24, 64, 4, 3, True), (48, 64, 4, 3, True), (64, 64, 4, 4, True), (96, 64, 4, 4, True),
                  (64, 128, 4, 3, True), (64, 64, 8, 4, True)],
         "d32f": [(12, 64, 4, 3), (24, 64, 4, 3, True), (32, 64, 4, 4, True), (48, 64, 4, 4, True), (64, 64, 4, 4, True),
                  (32, 128, 4, 3, True)],
         "d16s": [(4, 64, 4, 3), (8, 64, 4, 3, True), (16, 64, 4, 3, True)],
         "d32s": [(2, 64, 4, 3), (4, 64, 4, 3, True), (8, 64, 4, 3, True)],
         "d1s": [(8, 64, 4, 3), (16, 64, 4, 3, True), (32, 64, 4, 3, True)]}
for name in shapes:
    b = {"1": 1, "16": 16, "32": 32}[name[1:-1]]
    L = 8 if name[0] == "v" else 1
    case = dict(batch=b, ctx=80000, layer="sliding" if name[-1] == "s" else "full", page=1, dist="soft",
                q_len=L, spread="agentic" if b > 1 else "fixed")
    if L == 8:
        data = ref.generate_input(**case, seed=7)
        qkv = (torch.randn((b * 8, 2304), device=dev) * 2).to(torch.bfloat16)
        kvb = b * (80000 if name[-1] == "f" else 2048) * 256
        line = [f"{name}: KV {kvb / 1e6:.0f} MB"]
        r0 = sub._attention_fa3(qkv, data, state)
        for ns in (0, 2, 4, 8, 16, 32, 64):
            o = sub._attention_fa3(qkv, data, state, ns)
            err = float((o.float() - r0.float()).norm() / r0.float().norm())
            us = bench(lambda: sub._attention_fa3(qkv, data, state, ns)) - empty
            line.append(f"fa3 ns{ns} {us:.1f} ({kvb / us / 1e6:.2f} TB/s, d {err:.0e})")
        key = (b, 8, name[-1] == "s")
        line.append(f"fused{sub.ATTN_PLANS[key]} {bench(lambda: sub._attn_fused(qkv, data, state)) - empty:.1f}")
        print(" | ".join(line), flush=True)
        del data
        torch.cuda.empty_cache()
        continue
    data = ref.generate_input(**case, seed=7)
    qkv = (torch.randn((b, 2304), device=dev) * 2).to(torch.bfloat16)
    kvb = b * (80000 if name[-1] == "f" else 2048) * 256
    line = [f"{name}: KV {kvb / 1e6:.0f} MB; fa3 {bench(lambda: sub._attention_fa3(qkv, data, state)) - empty:.1f}"]
    key = (b, 1, name[-1] == "s")
    if key in sub.ATTN_PLANS:
        line.append(f"fused{sub.ATTN_PLANS[key]} {bench(lambda: sub._attn_fused(qkv, data, state)) - empty:.1f}")
    for plan in plans[name]:
        us = bench(lambda: sub._attn_bd(qkv, data, state, plan)) - empty
        line.append(f"bd{plan} {us:.1f} ({kvb / us / 1e6:.2f} TB/s)")
    print(" | ".join(line), flush=True)
    del data
    torch.cuda.empty_cache()
