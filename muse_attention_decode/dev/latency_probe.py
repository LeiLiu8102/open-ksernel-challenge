"""Dev probe (H100): the latency floor of a sliding-window decode step's dependent loads.

    tools/h100/run.sh flock /tmp/okc_gpu.lock python muse_attention_decode/latency_probe.py

Each kernel runs on P programs (as the sliding decode 1 kernel: 2 heads x splits) and does a
prefix of the chain: launch -> seq_lens -> page table (BN entries) -> K/V rows -> partial
store + counter atomic (+ the last program re-reading every partial). Timed like the judge:
cold L2, CUDA-graph replay, replay overhead subtracted.
"""

import statistics

import torch
import triton
import triton.language as tl


@triton.jit
def _chain(seq_ptr, pt_ptr, kc_ptr, ws_ptr, cnt_ptr, out_ptr, pt_stride, STEP: tl.constexpr, BN: tl.constexpr,
           MERGE: tl.constexpr):  # 0 none, 1 last-arriver loop, 2 last-arriver 2D, 3 spin x8
    s = tl.program_id(0)
    h = tl.program_id(1)
    nprog = tl.num_programs(0)
    d = tl.arange(0, 64)
    acc = tl.zeros([64], tl.float32)
    if STEP >= 1:
        seq = tl.load(seq_ptr)
        acc += seq.to(tl.float32)
        if STEP >= 2:
            t = seq - 2047 + s * BN + tl.arange(0, BN)
            row = tl.load(pt_ptr + t).to(tl.int64)
            if STEP >= 3:
                k = tl.load(kc_ptr + row[:, None] * 128 + h * 64 + d[None, :]).to(tl.float32)
                acc += tl.sum(k, 0)
            else:
                acc += tl.sum(row.to(tl.float32), 0)
    if MERGE == 2:  # last arriver, all partials in one 2D load
        tl.store(ws_ptr + (h * nprog + s) * 64 + d, acc, cache_modifier=".cg")
        tl.debug_barrier()
        done = tl.atomic_add(cnt_ptr + h, 1, sem="acq_rel", scope="gpu")
        if done == nprog - 1:
            sp = tl.arange(0, 64)
            tile = tl.load(ws_ptr + (h * nprog + sp)[:, None] * 64 + d[None, :], mask=(sp < nprog)[:, None],
                           other=0.0, cache_modifier=".cg")
            tl.store(out_ptr + h * 64 + d, tl.sum(tile, 0))
            tl.atomic_xchg(cnt_ptr + h, 0)
    elif MERGE == 3:  # the last 8 programs spin until all arrived, then each loads all partials
        tl.store(ws_ptr + (h * nprog + s) * 64 + d, acc, cache_modifier=".cg")
        tl.debug_barrier()
        tl.atomic_add(cnt_ptr + h, 1, sem="release", scope="gpu")
        if s >= nprog - 8:
            seen = tl.atomic_add(cnt_ptr + h, 0, sem="acquire", scope="gpu")
            while seen < nprog:
                seen = tl.atomic_add(cnt_ptr + h, 0, sem="acquire", scope="gpu")
            sp = tl.arange(0, 64)
            tile = tl.load(ws_ptr + (h * nprog + sp)[:, None] * 64 + d[None, :], mask=(sp < nprog)[:, None],
                           other=0.0, cache_modifier=".cg")
            tl.store(out_ptr + (h * 8 + s - (nprog - 8)) * 64 + d, tl.sum(tile, 0))
            tl.debug_barrier()
            fin = tl.atomic_add(cnt_ptr + 8 + h, 1, sem="acq_rel", scope="gpu")
            if fin == 7:
                tl.atomic_xchg(cnt_ptr + h, 0)
                tl.atomic_xchg(cnt_ptr + 8 + h, 0)
    elif MERGE == 1:
        tl.store(ws_ptr + (h * nprog + s) * 64 + d, acc, cache_modifier=".cg")
        tl.debug_barrier()
        done = tl.atomic_add(cnt_ptr + h, 1, sem="acq_rel", scope="gpu")
        if done == nprog - 1:
            tot = tl.zeros([64], tl.float32)
            for i in range(0, nprog):
                tot += tl.load(ws_ptr + (h * nprog + i) * 64 + d, cache_modifier=".cg")
            tl.store(out_ptr + h * 64 + d, tot)
            tl.atomic_xchg(cnt_ptr + h, 0)
    else:
        tl.store(out_ptr + (h * nprog + s) * 64 + d, acc)


class Timer:
    def __init__(self):
        l2 = torch.cuda.get_device_properties(0).L2_cache_size
        self.flush = torch.ones(max(4 * l2, 256 << 20) // 4, dtype=torch.int32, device="cuda")
        self.out = torch.empty((), dtype=torch.int64, device="cuda")
        tiny = torch.zeros(1, device="cuda")
        one = self.graph(lambda: tiny.add_(1))
        two = self.graph(lambda: (tiny.add_(1), tiny.add_(1)))
        self.overhead = 2 * statistics.median(self.replays(one, 50)) - statistics.median(self.replays(two, 50))
        print(f"overhead {self.overhead:.2f} us; one tiny kernel {statistics.median(self.replays(one, 50)) - self.overhead:.2f} us")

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

    def time(self, fn, reps=40):
        return statistics.median(self.replays(self.graph(fn), reps)) - self.overhead


def main():
    dev = "cuda"
    rows = 86016
    seq = torch.tensor([80000], dtype=torch.int32, device=dev)
    pt = torch.randperm(rows, device=dev).to(torch.int32).view(1, rows)
    kc = torch.randint(0, 100, (rows, 128), dtype=torch.uint8, device=dev)
    ws = torch.empty(2 * 256 * 64, dtype=torch.float32, device=dev)
    cnt = torch.zeros(16, dtype=torch.int32, device=dev)
    out = torch.empty(2 * 256 * 64, dtype=torch.float32, device=dev)
    timer = Timer()
    for splits, bn in ((32, 64), (64, 32), (16, 128)):
        line = []
        for step in (0, 1, 2, 3):
            for merge in (0, 1, 2, 3):
                fn = lambda: _chain[(splits, 2)](seq, pt, kc, ws, cnt, out, rows, STEP=step, BN=bn, MERGE=merge)
                line.append(f"s{step}m{merge} {timer.time(fn):.2f}")
        print(f"splits {splits} BN {bn}: " + " | ".join(line), flush=True)


if __name__ == "__main__":
    main()
