"""H161/H162: the whole layer with the boundary-1 fold vs production: paired cold-L2 CUDA-graph timing and output agreement
(hidden / stream / routing). OKC_WS=decode-b-bnd tools/h100/run.sh --lock python muse_decode_layer/dev/bnd_layer.py d1s d1f ..."""
import importlib.util, os, statistics, sys
import torch

sys.path.insert(0, "muse_decode_layer")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


ref = load("muse_decode_layer/reference.py", "reference")
sub = load(os.environ.get("BND_BASE", "muse_decode_layer/submission.py"), "submission")
sub.TUNE_DENSE = sub.TUNE_MOE_PLANS = sub.TUNE_ATTN_PLANS = False
weights = ref.generate_weights(ref.WEIGHTS_SEED)
state = sub.prepare(weights)
exec(open("muse_decode_layer/dev/bnd_lib.py").read(), sub.__dict__)
sub.BND_U16 = 1
sub.BND_FORCE = True
state["bnd"] = sub.bnd_consts(weights)
dev = torch.device("cuda")
flush = torch.ones(64 << 20, dtype=torch.int32, device=dev)
fo = torch.empty((), dtype=torch.int64, device=dev)
if os.environ.get("BND_TOKENS"):
    sub.BND_TOKENS = {int(x) for x in os.environ["BND_TOKENS"].split(",")}
if os.environ.get("BND_RN"):
    sub.BND_ROUTER_RN = int(os.environ["BND_RN"])


def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def replay(g):
    torch.sum(flush, 0, out=fo)
    a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); g.replay(); e.record(); torch.cuda.synchronize()
    return 1000 * a.elapsed_time(e)


empty = statistics.median(replay(graph(lambda: flush[:1].add_(0))) for _ in range(30))
for name in sys.argv[1:] or ["d1s", "d1f"]:
    b = {"1": 1, "16": 16, "32": 32}[name[1:-1]]
    case = dict(batch=b, ctx=80000, layer="sliding" if name[-1] == "s" else "full", page=1, dist="soft",
                q_len=8 if name[0] == "v" else 1, spread="agentic" if b > 1 else "fixed")
    case.update(ref.case_fields({**case, "seed": 11}, weights))
    data = ref.generate_input(**case, seed=11)
    T = data["config"]["tokens"]
    # agreement
    outs = {}
    for k, fn in (("prod", sub.kernel_fn), ("fold", sub.kernel_fn_bnd)):
        o1 = fn(data, state); torch.cuda.synchronize()
        outs[k] = [t.clone() for t in o1]
    hp, sp, ip = outs["prod"]; hf, sf, i_f = outs["fold"]
    ids_same = bool((ip.sort(-1).values == i_f.sort(-1).values).all())
    rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm())
    print(f"{name} T{T}: hidden rel {rel(hf, hp):.2e} stream rel {rel(sf, sp):.2e} ids same {ids_same}", flush=True)
    graphs = {"prod": graph(lambda: sub.kernel_fn(data, state)), "fold": graph(lambda: sub.kernel_fn_bnd(data, state))}
    times = {k: [] for k in graphs}
    for i in range(30):
        for k in (list(graphs) if i % 2 == 0 else list(graphs)[::-1]):
            times[k].append(replay(graphs[k]) - empty)
    med = {k: statistics.median(t) for k, t in times.items()}
    print(f"{name} T{T}: prod {med['prod']:.1f} fold {med['fold']:.1f} us -> fold saves {med['prod'] - med['fold']:.1f} us "
          f"({100 * (med['prod'] - med['fold']) / med['prod']:.1f}%)", flush=True)
    del graphs, data
    torch.cuda.empty_cache()
