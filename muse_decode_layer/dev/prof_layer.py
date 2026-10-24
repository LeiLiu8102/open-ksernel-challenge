"""Per-kernel profile of kernel_fn on the H100 (CUDA-graph replays, cold L2).
    tools/h100/run.sh flock /tmp/okc_gpu.lock python muse_decode_layer/dev/prof_layer.py [file] [shape ...]
shape: d1s d1f d16s d16f d32s d32f v1s v1f v16s v16f v32s v32f"""
import collections
import importlib.util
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
file = sys.argv[1] if len(sys.argv) > 1 else "muse_decode_layer/submission.py"
sub = load(file, "submission")
shapes = sys.argv[2:] or ["d1s", "d32s", "v32s", "v32f"]
weights = ref.generate_weights(ref.WEIGHTS_SEED)
state = sub.prepare(weights)
flush = torch.ones(64 << 20, dtype=torch.int32, device="cuda")
for name in shapes:
    b = {"1": 1, "16": 16, "32": 32}[name[1:-1]]
    case = dict(batch=b, ctx=80000, layer="sliding" if name[-1] == "s" else "full", page=1, dist="soft",
                q_len=8 if name[0] == "v" else 1, spread="agentic" if b > 1 else "fixed")
    case.update(ref.case_fields({**case, "seed": 7}, weights))
    data = ref.generate_input(**case, seed=7)
    fn = lambda: sub.kernel_fn(data, state)  # noqa: E731
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    reps = 10
    times = []
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            flush.sum()
            st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            st.record(); g.replay(); en.record()
            torch.cuda.synchronize()
            times.append(st.elapsed_time(en) * 1000)
    agg = collections.defaultdict(lambda: [0.0, 0])
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA and "reduce_kernel<512" not in e.name or (
                e.device_type == torch.autograd.DeviceType.CUDA and e.name):
            pass
    for e in prof.key_averages():
        if e.device_time_total > 0 and e.key not in ("",):
            agg[e.key][0] += e.device_time_total / reps
            agg[e.key][1] += e.count / reps
    rows = sorted(agg.items(), key=lambda kv: -kv[1][0])
    total = sum(v[0] for k, v in rows if "reduce_kernel" not in k or True)
    print(f"== {name} {case} replay median {sorted(times)[reps // 2]:.1f} us")
    for k, (t, c) in rows[:28]:
        print(f"  {t:7.1f} us  x{c:4.1f}  {k[:110]}")
    del data, g
    torch.cuda.empty_cache()
